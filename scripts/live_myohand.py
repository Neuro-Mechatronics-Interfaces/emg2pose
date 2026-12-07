"""Drive MyoHand or MyoArm from a synthetic, UDP, or LSL pose stream."""
from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
import json
import math
import socket
import time

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from emg2hand.live_muscle_heat import MotionHeat
from emg2hand.live_pose_models import MODEL_NAMES, WRIST, PoseModel, palm_frame


SCHEMA = "myohand.pose.v1"
LANDMARK_ORDER = "wrist_thumb_index_middle_ring_little_21"
MAX_PACKET_BYTES = 8192
GROUP_COLORS = ([.92, .63, .37], [.36, .79, .83], [.42, .68, .96], [.68, .57, .92], [.85, .54, .71])


def unit_quaternion(value):
    q = np.asarray(value, dtype=float)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(q).all() or not .95 <= norm <= 1.05:
        raise ValueError("Expected a near-unit WXYZ quaternion")
    return Rotation.from_quat(q / norm, scalar_first=True)


def incoming_pose(message):
    if len(message) > MAX_PACKET_BYTES:
        raise ValueError("Oversize pose packet")
    pose = json.loads(message)
    if not isinstance(pose, dict) or pose.get("schema") != SCHEMA or pose.get("hand") != "right":
        raise ValueError("Expected a right-hand myohand.pose.v1 packet")
    seq = pose.get("seq")
    if type(seq) is not int or seq < 0:
        raise ValueError("Expected a nonnegative integer sequence")
    joints = pose.get("joints_rad")
    landmarks = pose.get("landmarks_m")
    wrist = pose.get("wrist_wxyz")
    if joints is not None and (not isinstance(joints, dict) or not joints or
                               any(type(v) not in (int, float) or not math.isfinite(v) for v in joints.values())):
        raise ValueError("Expected finite model joint angles by name")
    if landmarks is not None:
        if pose.get("landmark_order") != LANDMARK_ORDER or not isinstance(landmarks, list):
            raise ValueError("Expected the documented 21-landmark order")
        if not all(p is None or (isinstance(p, list) and len(p) == 3 and
                   all(type(v) in (int, float) and math.isfinite(v) for v in p)) for p in landmarks):
            raise ValueError("Expected finite XYZ triples or null landmarks")
        landmarks = np.asarray([[np.nan] * 3 if p is None else p for p in landmarks], dtype=float)
        if landmarks.shape != (21, 3):
            raise ValueError("Expected 21 XYZ landmarks in meters")
    if wrist is not None:
        wrist = unit_quaternion(wrist)
    if joints is None and landmarks is None and wrist is None:
        raise ValueError("Pose packet has no tracking input")
    if joints and wrist is not None and any(name in joints for name in WRIST):
        raise ValueError("Use either wrist quaternion or named wrist coordinates")
    return seq, joints, landmarks, wrist


class Tracking:
    def __init__(self, tracker_alignment, model_name="myohand"):
        self.pose_model = PoseModel(model_name)
        self.model, self.data = self.pose_model.model, self.pose_model.data
        self.target = self.pose_model.base.copy()
        self.indices = self.pose_model.indices
        self.wrist = self.pose_model.wrist
        self.alignment = tracker_alignment
        self.fit_data = mj.MjData(self.model)
        mj.mj_kinematics(self.model, self.fit_data)
        self.reference_wrist = self.wrist_rotation(self.fit_data)
        _, self.model_palm = palm_frame(self.world_points(self.fit_data))
        self.neutral = None
        self.tracker_to_model = None
        self.clipped = 0

    def reset_wrist(self):
        self.neutral = None
        self.tracker_to_model = None

    def world_points(self, data):
        return self.pose_model.world_points(data)

    def wrist_rotation(self, data):
        return Rotation.from_quat(data.xquat[self.pose_model.wrist_body], scalar_first=True)

    def solve_wrist(self, wrist, measured_palm):
        if self.neutral is None:
            self.tracker_to_model = self.alignment
            if self.tracker_to_model is None and measured_palm is not None:
                self.tracker_to_model = Rotation.from_matrix(self.model_palm @ measured_palm.T)
            if self.tracker_to_model is None:
                return "waiting for wrist alignment"
            self.neutral = wrist
        alignment = self.tracker_to_model
        orientation = alignment * (wrist * self.neutral.inv()) * alignment.inv() * self.reference_wrist

        self.fit_data.qpos[:] = self.target

        def error(q):
            self.fit_data.qpos[self.wrist] = q
            mj.mj_kinematics(self.model, self.fit_data)
            return (self.wrist_rotation(self.fit_data).inv() * orientation).as_rotvec()

        bounds = self.pose_model.lo[self.wrist], self.pose_model.hi[self.wrist]
        fit = least_squares(error, np.clip(self.target[self.wrist], bounds[0] + 1e-5, bounds[1] - 1e-5),
                            bounds=bounds, max_nfev=12, gtol=1e-5)
        if np.isfinite(fit.x).all():
            self.target[self.wrist] = fit.x
        return f"wrist residual {np.degrees(np.linalg.norm(fit.fun)):.1f} deg"

    def solve_landmarks(self, landmarks, palm_origin, basis, provided):
        local = (landmarks - palm_origin) @ basis
        accepted = 0
        for digit, indices in enumerate(self.pose_model.groups):
            if any(i in provided for i in indices):
                continue
            start = 1 + 4 * digit
            segments = np.diff(local[start:start + 4], axis=0)
            lengths = np.linalg.norm(segments, axis=1)
            valid = np.isfinite(lengths) & (lengths > .001)
            if valid.sum() < 3:
                continue
            desired = segments / lengths[:, None]

            def error(q):
                model_segments = np.diff(self.pose_model.digit(q, digit), axis=0)
                direction = model_segments / np.linalg.norm(model_segments, axis=1, keepdims=True)
                return (direction - desired).ravel()

            lo, hi = self.pose_model.lo[indices], self.pose_model.hi[indices]
            start_q = np.clip(self.target[indices], lo + .001, hi - .001)
            fit = least_squares(error, start_q, bounds=(lo, hi), max_nfev=10, gtol=1e-4)
            angles = 2 * np.arcsin(np.clip(np.linalg.norm(fit.fun.reshape(-1, 3), axis=1) / 2, 0, 1))
            if np.isfinite(fit.x).all() and np.sqrt(np.mean(angles**2)) < np.deg2rad(25):
                self.target[indices] = fit.x
                accepted += 1
        return accepted

    def update(self, joints, landmarks, wrist):
        indices = set()
        if joints:
            unknown = joints.keys() - self.indices.keys()
            if unknown:
                raise ValueError("Unknown model coordinates: " + ", ".join(sorted(unknown)))
            for name, value in joints.items():
                i = self.indices[name]
                indices.add(i)
                clipped = np.clip(value, self.pose_model.lo[i], self.pose_model.hi[i])
                self.clipped += int(clipped != value)
                self.target[i] = clipped
        self.pose_model.apply_couplings(self.target)
        origin = basis = None
        if landmarks is not None:
            try:
                origin, basis = palm_frame(landmarks)
            except ValueError:
                pass
        digits = self.solve_landmarks(landmarks, origin, basis, indices) if basis is not None else 0
        status = f"landmark digits {digits}/5 | " if landmarks is not None else ""
        if wrist is not None:
            status += self.solve_wrist(wrist, basis)
        return status.strip(" |") or "named joint tracking"

    def advance(self, steps=0):
        if not steps:
            self.data.qpos[:] = self.target
            self.data.qvel[:] = 0
            mj.mj_forward(self.model, self.data)
            return
        for _ in range(steps):
            mj.mj_step1(self.model, self.data)
            acceleration = np.clip(150 * (self.target - self.data.qpos) - 25 * self.data.qvel, -150, 150)
            mj.mj_mulM(self.model, self.data, self.data.qfrc_applied, acceleration)
            self.data.qfrc_applied[:] += self.data.qfrc_bias
            mj.mj_step2(self.model, self.data)
        mj.mj_forward(self.model, self.data)

    def setup_scene(self, camera, options, show_muscles=False):
        upper_arm = self.model.body("humerus_r").id
        bodies = {upper_arm: [.74, .78, .83]}
        digit_colors = {self.model.jnt_bodyid[group[0]]: color
                        for group, color in zip(self.pose_model.groups, GROUP_COLORS)}
        for i, parent in enumerate(self.model.body_parentid):
            if parent in bodies:
                bodies[i] = digit_colors.get(i, bodies[parent])
        for i, (body, group) in enumerate(zip(self.model.geom_bodyid, self.model.geom_group)):
            if body not in bodies or group != 0:
                self.model.geom_rgba[i, 3] = 0
            else:
                self.model.geom_rgba[i] = [*bodies[body], 1]
        options.geomgroup[1:] = 0
        options.sitegroup[:] = 0
        options.flags[mj.mjtVisFlag.mjVIS_ACTUATOR] = False
        options.flags[mj.mjtVisFlag.mjVIS_TENDON] = show_muscles
        wrist_anchor = self.fit_data.xanchor[self.wrist[-1]]
        if "elbow_flexion_r" in self.indices:
            camera.lookat[:] = .55 * wrist_anchor + .45 * self.fit_data.xpos[upper_arm]
            camera.distance = .98
        else:
            camera.lookat[:] = wrist_anchor + [-.01, .025, 0]
            camera.distance = .53
        camera.azimuth = 115
        camera.elevation = -22


def synthetic(tracking, sequence, t, as_landmarks):
    q = tracking.pose_model.base.copy()
    q[tracking.wrist] = [.62 * np.sin(1.1*t), .11 * np.sin(1.7*t), .25 * np.sin(1.4*t)]
    for i, indices in enumerate(tracking.pose_model.groups):
        curl = .5 - .5 * np.cos((1.45 + .11*i)*t)
        q[indices] = np.array([-.33, .37, .31, -.76] if i == 0 else [.97, .06, 1.19, .77]) * curl
    packet = dict(schema=SCHEMA, hand="right", seq=sequence)
    if as_landmarks:
        tracking.fit_data.qpos[:] = q
        mj.mj_kinematics(tracking.model, tracking.fit_data)
        packet.update(landmark_order=LANDMARK_ORDER, landmarks_m=tracking.world_points(tracking.fit_data).tolist(),
                      wrist_wxyz=tracking.wrist_rotation(tracking.fit_data).as_quat(scalar_first=True).tolist())
    else:
        packet["joints_rad"] = {name: float(q[i]) for name, i in tracking.pose_model.common.items()}
    return json.dumps(packet, separators=(",", ":"))


def read_udp(bind, port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((bind, port))
        sock.setblocking(False)
    except OSError:
        sock.close()
        raise
    return sock


def receive_udp(sock):
    for _ in range(128):
        try:
            yield sock.recv(65536)
        except (BlockingIOError, ConnectionResetError):
            break


def lsl_inlet(name):
    import pylsl
    streams = pylsl.resolve_byprop("name", name, minimum=1, timeout=5)
    compatible = [s for s in streams if s.channel_count() == 1 and s.channel_format() == pylsl.cf_string]
    if len(compatible) != 1:
        raise ValueError(f"Expected exactly one 1-channel LSL string stream named {name!r}")
    return pylsl.StreamInlet(compatible[0], max_buflen=1, recover=False)


def choose_model(default, muscles, heat):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("EMG2Hand desktop demo")
    root.resizable(False, False)
    options = ttk.Frame(root, padding=20)
    options.grid()
    labels = {"MyoHand — wrist and fingers": "myohand", "MyoArm — shoulder to fingertips": "myoarm"}
    selected = tk.StringVar(value=next(label for label, key in labels.items() if key == default))
    enabled = tk.BooleanVar(value=muscles)
    warmed = tk.BooleanVar(value=heat)
    result = None

    def launch(event=None):
        nonlocal result
        result = labels[selected.get()], enabled.get(), warmed.get()
        root.destroy()

    ttk.Label(options, text="Simulation model").grid(sticky="w")
    picker = ttk.Combobox(options, textvariable=selected, values=list(labels), state="readonly", width=34)
    picker.grid(pady=(5, 14), sticky="ew")
    ttk.Checkbutton(options, text="Show muscle and tendon paths", variable=enabled).grid(sticky="w")
    ttk.Checkbutton(options, text="Color paths by estimated muscle use", variable=warmed).grid(sticky="w")
    ttk.Button(options, text="Open viewer", command=launch).grid(pady=(15, 0), sticky="e")
    root.bind("<Return>", launch)
    picker.focus_set()
    root.mainloop()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default="synthetic", choices=("synthetic", "udp", "lsl", "send-udp", "send-lsl"))
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50123)
    parser.add_argument("--stream", default="MyoHandPose")
    parser.add_argument("--model", choices=MODEL_NAMES, default="myohand")
    parser.add_argument("--choose-model", action="store_true", help="Open the desktop model picker")
    parser.add_argument("--muscles", action="store_true", help="Draw the model's muscle paths")
    parser.add_argument("--muscle-heat", action="store_true", help="Color paths by a motion-related inverse-dynamics index")
    parser.add_argument("--tracker-to-model-wxyz", type=float, nargs=4)
    parser.add_argument("--landmarks", action="store_true", help="Use landmark packets in a synthetic source")
    parser.add_argument("--dynamic", action="store_true", help="Use virtual position tracking through MuJoCo dynamics")
    parser.add_argument("--seconds", type=float, default=0, help="Stop after this many seconds, or 0 to run until closed")
    parser.add_argument("--headless", action="store_true", help="Run without the native viewer")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error("Invalid UDP port or duration")
    if args.choose_model:
        if args.headless or args.source.startswith("send-"):
            parser.error("--choose-model requires a viewer")
        selection = choose_model(args.model, args.muscles, args.muscle_heat)
        if selection is None:
            return
        args.model, args.muscles, args.muscle_heat = selection
    alignment = unit_quaternion(args.tracker_to_model_wxyz) if args.tracker_to_model_wxyz else None
    tracking = Tracking(alignment, args.model)
    if args.dynamic:
        tracking.model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_ACTUATION
    if args.source.startswith("send-"):
        stream = sock = None
        if args.source == "send-lsl":
            import pylsl
            stream = pylsl.StreamOutlet(pylsl.StreamInfo(args.stream, "Pose", 1, 50, pylsl.cf_string, SCHEMA))
            print(f"Publishing {args.stream}; waiting for the LSL viewer", flush=True)
            stream.wait_for_consumers(5)
        else:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        with closing(sock) if sock else nullcontext():
            launched = time.perf_counter()
            seq = 0
            while not args.seconds or time.perf_counter() - launched < args.seconds:
                packet = synthetic(tracking, seq, max(0, seq/50 - .5), args.landmarks)
                if stream is None:
                    sock.sendto(packet.encode("utf-8"), (args.host, args.port))
                else:
                    stream.push_sample([packet])
                seq += 1
                time.sleep(max(0, launched + seq / 50 - time.perf_counter()))
        return
    udp = read_udp(args.bind, args.port) if args.source == "udp" else None
    lsl = lsl_inlet(args.stream) if args.source == "lsl" else None
    heat = MotionHeat(tracking.model) if args.muscle_heat else None
    if lsl:
        from pylsl.util import LostError
    recalibrate = False

    def on_key(key):
        nonlocal recalibrate
        if key == ord("N"):
            recalibrate = True

    if not args.headless:
        from mujoco.viewer import launch_passive
        viewer_context = launch_passive(tracking.model, tracking.data, key_callback=on_key,
                                        show_left_ui=False, show_right_ui=False)
    else:
        viewer_context = nullcontext()
    with (closing(udp) if udp else nullcontext()), viewer_context as viewer:
        if viewer:
            with viewer.lock():
                tracking.setup_scene(viewer.cam, viewer.opt, args.muscles or args.muscle_heat)
        model_label = {"myohand": "MyoHand", "myoarm": "MyoArm"}[args.model]
        print(f"{model_label} {args.source} | {'dynamic' if args.dynamic else 'kinematic'} | N: re-zero wrist",
              flush=True)
        start = next_status = previous = time.perf_counter()
        last_valid, last_seq, seq, applied, rejected = -np.inf, -1, 0, 0, 0
        status = "waiting for pose stream"
        while (not viewer or viewer.is_running()) and (not args.seconds or time.perf_counter() - start < args.seconds):
            now = time.perf_counter()
            if recalibrate:
                tracking.reset_wrist()
                recalibrate = False
            if udp:
                messages = receive_udp(udp)
            elif lsl:
                try:
                    messages = (s[0] for s in lsl.pull_chunk(timeout=0, max_samples=128)[0])
                except LostError:
                    print("LSL source disconnected; holding the last target", flush=True)
                    lsl.close_stream()
                    lsl = False
                    messages = ()
            elif args.source == "lsl":
                messages = ()
            else:
                messages = [synthetic(tracking, seq, now - start if seq else 0, args.landmarks)]
            newest = None
            if now - last_valid > .5:
                last_seq = -1
            for message in messages:
                try:
                    pose = incoming_pose(message)
                    if pose[0] > last_seq:
                        last_seq, newest = pose[0], pose
                except (ValueError, TypeError, OverflowError):
                    rejected += 1
            if newest is not None:
                try:
                    status = tracking.update(*newest[1:])
                    if heat is not None:
                        heat.observe(tracking.target, now)
                    last_valid = now
                    applied += 1
                except ValueError:
                    rejected += 1
            step_dt = tracking.model.opt.timestep
            steps = max(1, round(min(now - previous, .05) / step_dt)) if args.dynamic else 0
            with viewer.lock() if viewer else nullcontext():
                tracking.advance(steps)
                heat_status = heat.paint(now - previous, now - last_valid <= .25) if heat is not None else ""
            if viewer:
                if heat is not None:
                    viewer.set_texts((mj.mjtFontScale.mjFONTSCALE_100, mj.mjtGridPos.mjGRID_TOPLEFT,
                                      "Inverse-dynamics heat index", heat_status))
                viewer.sync()
            if now >= next_status:
                active = status if now - last_valid <= .5 else "no recent pose; holding target"
                if heat is not None:
                    active += f" | heat index {heat_status}"
                print(f"{active} | applied {applied} | invalid {rejected} | clipped {tracking.clipped}", flush=True)
                next_status = now + 1
            previous = now
            seq += 1
            time.sleep(max(0, 1/60 - (time.perf_counter() - now)))
        max_delta = np.max(np.abs(tracking.data.qpos - tracking.pose_model.base))
        print(f"Done | applied {applied} | invalid {rejected} | final pose change {max_delta:.3f} rad", flush=True)
    if lsl:
        lsl.close_stream()


if __name__ == "__main__":
    main()
