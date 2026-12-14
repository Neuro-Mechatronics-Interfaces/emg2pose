"""Drive MyoHand or MyoArm from a synthetic, UDP, or LSL pose stream."""
from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
import json
import math
from queue import Empty, SimpleQueue
import socket
import time

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from emg2hand.live_muscle_heat import MotionHeat
from emg2hand.live_pose_models import ARM, MODEL_NAMES, PALM_ANCHORS, WRIST, PoseModel, palm_frame, palm_motion
from emg2hand.muscle_hand import MuscleHand
from emg2hand.optical_arm import OpticalArm, torso_alignment


SCHEMA = "myohand.pose.v1"
LANDMARK_ORDER = "wrist_thumb_index_middle_ring_little_21"
BODY_LANDMARK_ORDER = "mediapipe_pose_33"
MAX_PACKET_BYTES = 8192
GROUP_COLORS = ([.92, .63, .37], [.36, .79, .83], [.42, .68, .96], [.68, .57, .92], [.85, .54, .71])
HAND_EDGES = ((0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17),
              *((index, index + 1) for start in (1, 5, 9, 13, 17) for index in range(start, start + 3)))
COMPARISON_COLOR = np.array([.25, .9, 1., 1.], dtype=np.float32)
COMPARISON_POINT_SIZE = np.array([.0025, 0., 0.])
COMPARISON_GEOM_ORIGIN = np.zeros(3)
COMPARISON_GEOM_BASIS = np.eye(3).ravel()


def unit_quaternion(value):
    q = np.asarray(value, dtype=float)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(q).all() or not .95 <= norm <= 1.05:
        raise ValueError("Expected a near-unit WXYZ quaternion")
    return Rotation.from_quat(q / norm, scalar_first=True)


def read_landmarks(points, size):
    if not isinstance(points, list) or len(points) != size:
        raise ValueError(f"Expected {size} XYZ landmarks in metres")
    if not all(p is None or (isinstance(p, list) and len(p) == 3 and
               all(type(v) in (int, float) and math.isfinite(v) for v in p)) for p in points):
        raise ValueError("Expected finite XYZ triples or null landmarks")
    return np.asarray([[np.nan] * 3 if p is None else p for p in points], dtype=float)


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
    body = pose.get("body_landmarks_m")
    wrist = pose.get("wrist_wxyz")
    subject_id = pose.get("subject_id")
    if subject_id is not None and (not isinstance(subject_id, str) or not 0 < len(subject_id) <= 64):
        raise ValueError("Expected an opaque subject ID of up to 64 characters")
    if joints is not None and (not isinstance(joints, dict) or not joints or
                               any(type(v) not in (int, float) or not math.isfinite(v) for v in joints.values())):
        raise ValueError("Expected finite model joint angles by name")
    if landmarks is not None:
        if pose.get("landmark_order") != LANDMARK_ORDER:
            raise ValueError("Expected the documented 21-landmark order")
        landmarks = read_landmarks(landmarks, 21)
    if body is not None:
        if pose.get("body_landmark_order") != BODY_LANDMARK_ORDER:
            raise ValueError("Expected the MediaPipe 33-point body landmark order")
        body = read_landmarks(body, 33)
    if wrist is not None:
        wrist = unit_quaternion(wrist)
    if joints is None and landmarks is None and wrist is None and body is None:
        raise ValueError("Pose packet has no tracking input")
    if joints and wrist is not None and any(name in joints for name in WRIST):
        raise ValueError("Use either wrist quaternion or named wrist coordinates")
    if subject_id is not None:
        return seq, joints, landmarks, wrist, body, subject_id
    return (seq, joints, landmarks, wrist) if body is None else (seq, joints, landmarks, wrist, body)


class Tracking:
    def __init__(self, tracker_alignment, model_name="myohand", *, palm_orientation=False, muscle_driven=False,
                 finger_segment_lengths_m=None):
        if muscle_driven and model_name != "myohand":
            raise ValueError("Muscle-driven tracking requires MyoHand")
        if muscle_driven and finger_segment_lengths_m is not None:
            raise ValueError("Calibrated finger geometry is available for kinematic tracking only")
        self.muscle_hand = MuscleHand() if muscle_driven else None
        self.pose_model = (self.muscle_hand.pose if self.muscle_hand else
                           PoseModel(model_name, finger_segment_lengths_m=finger_segment_lengths_m))
        self.model, self.data = self.pose_model.model, self.pose_model.data
        self.target = self.pose_model.base.copy()
        self.subject_id = None
        self.arm = OpticalArm(self.pose_model) if model_name == "myoarm" else None
        self.arm_stream = False
        self.indices = self.pose_model.indices
        self.wrist = self.pose_model.wrist
        self.alignment = tracker_alignment
        self.fit_data = mj.MjData(self.model)
        mj.mj_kinematics(self.model, self.fit_data)
        self.reference_wrist = self.wrist_rotation(self.fit_data)
        _, self.model_palm = palm_frame(self.world_points(self.fit_data))
        self.palm_orientation = palm_orientation
        self.wrist_source = None
        self.reset_wrist()
        self.landmark_initialized = np.zeros(len(self.pose_model.groups), dtype=bool)
        self.clipped = 0

    def reset_landmark_fit(self):
        """Keep the last pose as a seed and give the next optical fit time to converge."""
        self.landmark_initialized.fill(False)

    def reset_wrist(self):
        self.neutral = None
        self.tracker_to_model = None
        self.palm_reference = None
        self.palm_alignment = None
        self.palm_wrist_neutral = None
        self.wrist_estimate = None

    def world_points(self, data):
        return self.pose_model.world_points(data)

    def comparison_hand(self, landmarks):
        """Anchor the measured hand at the model wrist using the fixed neutral alignment."""
        if landmarks is None or not np.isfinite(landmarks[0]).all():
            return None
        alignment = self.palm_alignment or self.tracker_to_model or self.alignment
        if alignment is None:
            return None
        return alignment.apply(landmarks - landmarks[0]) + self.data.xanchor[self.wrist[-1]]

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
        return self.fit_wrist_orientation(orientation)

    def solve_palm(self, landmarks, measured_palm):
        """Fit the model wrist to rotation measured from the reconstructed hand."""
        current = landmarks[list(PALM_ANCHORS)]
        first = self.palm_reference is None
        reference = current.copy() if first else self.palm_reference
        motion = palm_motion(reference, current)
        if motion is None:
            return "wrist holding · need three noncollinear palm points in 3D"
        if first:
            # Use the simulator's current arm pose with its wrist at the neutral
            # coordinates. The measured orientation comes entirely from the palm.
            self.fit_data.qpos[:] = self.target
            self.fit_data.qpos[self.wrist] = self.pose_model.base[self.wrist]
            self.pose_model.apply_couplings(self.fit_data.qpos)
            mj.mj_kinematics(self.model, self.fit_data)
            model_points = self.world_points(self.fit_data)
            alignment = self.alignment
            if alignment is None:
                if measured_palm is not None:
                    _, model_palm = palm_frame(model_points)
                    alignment = Rotation.from_matrix(model_palm @ measured_palm.T)
                else:
                    alignment = palm_motion(reference.copy(), model_points[list(PALM_ANCHORS)])
            if alignment is None:
                return "waiting for wrist alignment"
            self.palm_reference = reference
            self.palm_alignment = alignment
            self.palm_wrist_neutral = alignment.inv() * self.wrist_rotation(self.fit_data)
        return self.fit_wrist_orientation(self.palm_alignment * motion * self.palm_wrist_neutral)

    def fit_wrist_orientation(self, orientation):
        self.fit_data.qpos[:] = self.target

        def error(q):
            self.fit_data.qpos[self.wrist] = q
            mj.mj_kinematics(self.model, self.fit_data)
            return (self.wrist_rotation(self.fit_data).inv() * orientation).as_rotvec()

        # Solve the observed orientation before applying joint limits. A bounded
        # orientation fit can borrow roll to compensate when flexion saturates.
        start = self.target[self.wrist] if self.wrist_estimate is None else self.wrist_estimate
        fit = least_squares(lambda delta: error(start + delta), np.zeros_like(start),
                            method="lm", max_nfev=36, gtol=1e-5)
        estimate = start + fit.x
        if not np.isfinite(estimate).all() or np.linalg.norm(fit.fun) > np.deg2rad(5.):
            return "wrist holding · orientation fit unavailable"
        estimate = (estimate + np.pi) % (2 * np.pi) - np.pi
        self.wrist_estimate = estimate
        rendered = np.clip(estimate, self.pose_model.lo[self.wrist], self.pose_model.hi[self.wrist])
        self.target[self.wrist] = rendered
        limited = np.abs(estimate - rendered) > np.deg2rad(.1)
        self.clipped += int(limited.sum())
        roll, deviation, flexion = np.degrees(estimate)
        residual = np.degrees(np.linalg.norm(error(rendered) if limited.any() else fit.fun))
        status = (f"wrist residual {residual:.1f} deg | wrist estimate (deg) "
                  f"flex {flexion:+.0f}, deviation {deviation:+.0f}, roll {roll:+.0f}")
        if limited.any():
            axes = ("roll", "deviation", "flex")
            status += " | model limit: " + ", ".join(axis for axis, hit in zip(axes, limited) if hit)
        return status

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
            count = int(valid.sum())
            if count < 2:
                self.landmark_initialized[digit] = False
                continue
            desired = segments[valid] / lengths[valid, None]
            rows = np.repeat(valid, 3)
            previous = self.target[indices].copy()
            prior = .03 if count < 3 else 0.

            def error(q):
                observed = (self.pose_model.digit_directions(q, digit)[valid] - desired).ravel()
                return np.r_[observed, prior * (q - previous)] if prior else observed

            def jacobian(q):
                observed = self.pose_model.digit_directions(q, digit, jacobian=True)[rows]
                return np.vstack((observed, prior * np.eye(len(indices)))) if prior else observed

            lo, hi = self.pose_model.lo[indices], self.pose_model.hi[indices]
            start_q = np.clip(previous, lo + .001, hi - .001)
            warm = self.landmark_initialized[digit]
            fit = least_squares(error, start_q, jac=jacobian, bounds=(lo, hi),
                                max_nfev=10 if warm else 48, gtol=1e-4)
            residual = fit.fun[:count * 3].reshape(-1, 3)
            angles = 2 * np.arcsin(np.clip(np.linalg.norm(residual, axis=1) / 2, 0, 1))
            if ((warm or fit.success) and np.isfinite(fit.x).all()
                    and np.sqrt(np.mean(angles**2)) < np.deg2rad(25)):
                self.target[indices] = fit.x
                self.landmark_initialized[digit] = True
                accepted += 1
        return accepted

    def update(self, joints, landmarks, wrist, body=None, subject_id=None):
        if body is not None and self.arm is None:
            if joints is None and landmarks is None and wrist is None:
                raise ValueError("Body-only landmarks require MyoArm")
            body = None
        unknown = joints.keys() - self.indices.keys() if joints else ()
        if unknown:
            raise ValueError("Unknown model coordinates: " + ", ".join(sorted(unknown)))
        if subject_id != self.subject_id:
            self.subject_id = subject_id
            self.target[:] = self.pose_model.base
            self.arm_stream = False
            self.wrist_source = None
            self.reset_wrist()
            self.reset_landmark_fit()
            if self.muscle_hand:
                self.muscle_hand.clear_target()
        indices = set()
        if joints:
            for name, value in joints.items():
                i = self.indices[name]
                indices.add(i)
                clipped = np.clip(value, self.pose_model.lo[i], self.pose_model.hi[i])
                self.clipped += int(clipped != value)
                self.target[i] = clipped
        status = []
        if body is not None:
            self.arm_stream = True
            torso = torso_alignment(body)
            if not (joints and joints.keys() & ARM):
                status.append(self.arm.update(self.target, body, torso))
        origin = basis = None
        if landmarks is not None:
            try:
                origin, basis = palm_frame(landmarks)
            except ValueError:
                pass
        if basis is None:
            self.reset_landmark_fit()
            digits = 0
        else:
            digits = self.solve_landmarks(landmarks, origin, basis, indices)
        if landmarks is not None:
            status.append(f"landmark digits {digits}/5")
            if basis is None:
                status.append("fingers holding · palm anchors unavailable")
        elif self.arm_stream:
            status.append("fingers holding · right-hand 3D unavailable")
        self.pose_model.apply_couplings(self.target)
        if wrist is not None:
            if self.wrist_source != "quaternion":
                self.reset_wrist()
                self.wrist_source = "quaternion"
            status.append(self.solve_wrist(wrist, basis))
        elif self.palm_orientation and not (joints and joints.keys() & WRIST):
            if landmarks is None:
                status.append("wrist holding · palm unavailable")
            else:
                if self.wrist_source != "palm":
                    self.reset_wrist()
                    self.wrist_source = "palm"
                status.append(self.solve_palm(landmarks, basis))
        self.pose_model.apply_couplings(self.target)
        if self.muscle_hand and (digits or indices.intersection(self.muscle_hand.joints)):
            self.muscle_hand.set_target(self.target[self.muscle_hand.joints])
        return " | ".join(status) or "named joint tracking"

    def advance(self, steps=0):
        if self.muscle_hand:
            for _ in range(steps):
                self.muscle_hand.step()
            mj.mj_forward(self.model, self.data)
            return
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
        if self.arm is not None:
            # Show the fixed shoulder bones without exposing their helper bodies.
            for name in ("scapula_r", "clavicle_r"):
                bodies[self.model.body(name).id] = bodies[upper_arm]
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
        if tracking.arm is not None:
            q[[tracking.indices[name] for name in ARM]] = [
                .35 + .25 * np.sin(.7*t), .15, .15 * np.sin(.9*t), .55 + .35 * np.sin(1.2*t),
            ]
        packet["joints_rad"] = {name: float(q[i]) for name, i in tracking.indices.items()}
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


def draw_comparison(scene, points):
    scene.ngeom = 0
    if points is None:
        return
    visible = np.isfinite(points).all(axis=1)
    for index in np.flatnonzero(visible):
        mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                        COMPARISON_POINT_SIZE, points[index], COMPARISON_GEOM_BASIS, COMPARISON_COLOR)
        scene.ngeom += 1
    for a, b in HAND_EDGES:
        if visible[a] and visible[b]:
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_LINE, COMPARISON_POINT_SIZE,
                            COMPARISON_GEOM_ORIGIN, COMPARISON_GEOM_BASIS, COMPARISON_COLOR)
            mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_LINE, 3., points[a], points[b])
            scene.ngeom += 1


class MyoArmViews:
    KEYS = tuple(map(ord, "1234"))
    MUSCLE_VIEWS = (
        ("Off", ()),
        ("Rotator cuff", ("SUPSP_", "INFSP_", "SUBSC_", "TMIN_")),
        ("Biceps and triceps", ("BIC", "TRI")),
        ("Finger flexors", ("FDS", "FDP", "FPL_")),
        ("Finger extensors", ("EDC", "EDM_", "EIP_", "EPL_", "EPB_")),
        ("All paths", ()),
    )

    def __init__(self, tracking, show_muscles):
        model = tracking.model
        torso_geoms = ((model.geom_bodyid == model.body("torso").id) & (model.geom_group == 0)
                       & (model.geom_type == mj.mjtGeom.mjGEOM_MESH))
        model.geom_group[torso_geoms] = 5
        model.geom_rgba[torso_geoms] = [.62, .72, .82, .28]
        self.wrist_body = tracking.pose_model.wrist_body
        self.joints = [tracking.indices[name] for name in (*ARM, *WRIST)]
        model.jnt_group[:] = 0
        model.jnt_group[self.joints] = 1
        model.tendon_group[:] = 0
        for i in range(model.ntendon):
            name = model.tendon(i).name
            for group, (_, prefixes) in enumerate(self.MUSCLE_VIEWS[1:-1], start=1):
                if name.startswith(prefixes):
                    model.tendon_group[i] = group
                    break
        self.torso = False
        self.arm_camera = None
        self.muscles = len(self.MUSCLE_VIEWS) - 1 if show_muscles else 0
        self.axes = False

    def toggle(self, key, camera, options):
        if key == ord("1"):
            self.torso = not self.torso
            options.geomgroup[5] = self.torso
        elif key == ord("2"):
            if self.arm_camera is None:
                self.arm_camera = (camera.type, camera.trackbodyid, camera.lookat.copy(),
                                   camera.distance, camera.azimuth, camera.elevation)
                camera.type = mj.mjtCamera.mjCAMERA_TRACKING
                camera.trackbodyid = self.wrist_body
                camera.distance = .32
            else:
                (camera.type, camera.trackbodyid, camera.lookat[:],
                 camera.distance, camera.azimuth, camera.elevation) = self.arm_camera
                self.arm_camera = None
        elif key == ord("3"):
            self.muscles = (self.muscles + 1) % len(self.MUSCLE_VIEWS)
            options.flags[mj.mjtVisFlag.mjVIS_TENDON] = self.muscles != 0
            options.tendongroup[:] = self.muscles == len(self.MUSCLE_VIEWS) - 1
            options.tendongroup[self.muscles] = 1
        elif key == ord("4"):
            self.axes = not self.axes
            options.jointgroup[:] = 0
            options.jointgroup[1] = 1
            options.flags[mj.mjtVisFlag.mjVIS_JOINT] = self.axes

    def shortcuts(self):
        camera = "Full arm" if self.arm_camera is not None else "Wrist close-up"
        return (("1", "Hide torso" if self.torso else "Show torso"), ("2", camera),
                ("3", f"Muscle paths: {self.MUSCLE_VIEWS[self.muscles][0]}"),
                ("4", "Hide joint axes and angles" if self.axes else "Show joint axes and angles"))

    def angles(self, data):
        if not self.axes:
            return ""
        elevation, plane, rotation, elbow, roll, deviation, flexion = np.rad2deg(data.qpos[self.joints])
        return ("Model joint angles (deg)\n"
                f"Shoulder: elevation {elevation:.0f} | plane {plane:.0f} | rotation {rotation:.0f}\n"
                f"Elbow: flexion {elbow:.0f}\n"
                f"Wrist: flexion {flexion:.0f} | deviation {deviation:.0f} | roll {roll:.0f}")


def viewer_overlays(show_controls, show_wrist_key, wrist_notice, heat_notice, comparison_notice,
                    anatomy_shortcuts=(), joint_angles="", muscle_notice=""):
    if show_controls:
        rows = [("Left drag", "Orbit"), ("Right drag", "Pan"), ("Scroll", "Zoom")]
        if show_wrist_key:
            rows.append(("N", "Hold neutral to re-zero"))
            rows.append(("C", "Compare measured hand"))
        rows.extend(anatomy_shortcuts)
        rows.append(("H", "Hide controls"))
    else:
        rows = [("H", "Show controls")]
    keys, actions = zip(*rows)
    texts = [(mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
              "\n".join(keys), "\n".join(actions))]
    if joint_angles or wrist_notice or muscle_notice:
        notice = "\n".join(filter(None, (wrist_notice, joint_angles, muscle_notice)))
        size = mj.mjtFontScale.mjFONTSCALE_100 if joint_angles else mj.mjtFontScale.mjFONTSCALE_150
        texts.append((size, mj.mjtGridPos.mjGRID_TOPRIGHT, notice, ""))
    if heat_notice is not None:
        texts.append((mj.mjtFontScale.mjFONTSCALE_100, mj.mjtGridPos.mjGRID_TOPLEFT,
                      "Inverse-dynamics heat index", heat_notice))
    if comparison_notice:
        texts.append((mj.mjtFontScale.mjFONTSCALE_100, mj.mjtGridPos.mjGRID_BOTTOMRIGHT, comparison_notice, ""))
    return texts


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
    parser.add_argument("--palm-orientation", action="store_true",
                        help="Use the tracked palm orientation when the packet has no wrist input")
    dynamics = parser.add_mutually_exclusive_group()
    dynamics.add_argument("--dynamic", action="store_true", help="Use virtual position tracking through MuJoCo dynamics")
    dynamics.add_argument("--muscle-driven", action="store_true", help="Track MyoHand finger flexion with native muscles")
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
    if args.muscle_driven and (args.model != "myohand" or args.source.startswith("send-")):
        parser.error("--muscle-driven requires a MyoHand viewer or headless receiver")
    alignment = unit_quaternion(args.tracker_to_model_wxyz) if args.tracker_to_model_wxyz else None
    tracking = Tracking(alignment, args.model, palm_orientation=args.palm_orientation,
                        muscle_driven=args.muscle_driven)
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
    show_controls = True
    show_comparison = False
    show_wrist_key = args.source in ("udp", "lsl") or args.landmarks
    anatomy_keys = SimpleQueue()

    def on_key(key):
        nonlocal recalibrate, show_controls, show_comparison
        if key == ord("N") and show_wrist_key:
            recalibrate = True
        elif key == ord("H"):
            show_controls = not show_controls
        elif key == ord("C") and show_wrist_key:
            show_comparison = not show_comparison
        elif tracking.arm is not None and key in MyoArmViews.KEYS:
            anatomy_keys.put(key)

    if not args.headless:
        from mujoco.viewer import launch_passive
        viewer_context = launch_passive(tracking.model, tracking.data, key_callback=on_key,
                                        show_left_ui=False, show_right_ui=False)
    else:
        viewer_context = nullcontext()
    with (closing(udp) if udp else nullcontext()), viewer_context as viewer:
        anatomy = None
        if viewer:
            with viewer.lock():
                tracking.setup_scene(viewer.cam, viewer.opt, args.muscles or args.muscle_heat)
                if tracking.arm is not None:
                    anatomy = MyoArmViews(tracking, args.muscles or args.muscle_heat)
        model_label = {"myohand": "MyoHand", "myoarm": "MyoArm"}[args.model]
        mode = "muscle-driven" if args.muscle_driven else "dynamic" if args.dynamic else "kinematic"
        print(f"{model_label} {args.source} | {mode}", flush=True)
        start = next_status = previous = time.perf_counter()
        last_valid, last_seq, seq, applied, rejected = -np.inf, -1, 0, 0, 0
        status_time, status_applied = start, 0
        displayed_heat = None
        last_overlay = None
        wrist_notice_until = -np.inf
        needs_pose = True
        next_idle_sync = start
        status = "waiting for pose stream"
        measured_hand = None
        comparison_drawn = False
        while (not viewer or viewer.is_running()) and (not args.seconds or time.perf_counter() - start < args.seconds):
            now = time.perf_counter()
            if recalibrate:
                tracking.reset_wrist()
                recalibrate = False
                wrist_notice_until = now + 4.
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
                    if now - last_valid > .5:
                        tracking.reset_landmark_fit()
                    status = tracking.update(*newest[1:])
                    if heat is not None:
                        heat.observe(tracking.target, now)
                    last_valid = now
                    applied += 1
                    needs_pose = True
                    measured_hand = newest[2]
                except ValueError:
                    rejected += 1
            step_dt = tracking.model.opt.timestep
            steps = max(1, round(min(now - previous, .05) / step_dt)) if args.dynamic or args.muscle_driven else 0
            pose_changed = needs_pose or bool(steps)
            if pose_changed or heat is not None:
                with viewer.lock() if viewer else nullcontext():
                    if pose_changed:
                        tracking.advance(steps)
                        needs_pose = False
                    heat_status = heat.paint(now - previous, now - last_valid <= .25) if heat is not None else ""
            if now >= next_status:
                active = status if now - last_valid <= .5 else "no recent pose; holding target"
                if tracking.muscle_hand:
                    active = f"{status} | muscle reference {tracking.muscle_hand.status}"
                if heat is not None:
                    active += f" | heat index {heat_status}"
                    displayed_heat = heat_status
                rate = (applied - status_applied) / (now - status_time) if now - status_time >= .5 else 0.
                print(f"{active} | pose {rate:.1f} Hz | applied {applied} | invalid {rejected} "
                      f"| clipped {tracking.clipped}", flush=True)
                status_time, status_applied = now, applied
                next_status = now + 1
            if viewer:
                comparison = tracking.comparison_hand(measured_hand) if show_comparison and now - last_valid <= .5 else None
                comparison_visible = comparison is not None
                comparison_changed = comparison_visible != comparison_drawn
                if comparison_changed or (comparison_visible and pose_changed):
                    with viewer.lock():
                        draw_comparison(viewer.user_scn, comparison)
                    comparison_drawn = comparison_visible
                comparison_notice = None
                if show_comparison:
                    comparison_notice = ("Measured hand (cyan)\nAligned at the wrist" if comparison_visible else
                                         "Waiting for aligned 3D hand")
                wrist_notice = ""
                if now < wrist_notice_until:
                    wrist_ready = tracking.palm_reference is not None or tracking.neutral is not None
                    wrist_notice = "Wrist zeroed" if wrist_ready else "Waiting for wrist pose"
                anatomy_changed = False
                if anatomy is not None:
                    while True:
                        try:
                            key = anatomy_keys.get_nowait()
                        except Empty:
                            break
                        with viewer.lock():
                            anatomy.toggle(key, viewer.cam, viewer.opt)
                        anatomy_changed = True
                overlay = (show_controls, show_wrist_key, wrist_notice, displayed_heat, comparison_notice,
                           anatomy.shortcuts() if anatomy else (), anatomy.angles(tracking.data) if anatomy else "",
                           f"Muscle-driven · {tracking.muscle_hand.status}" if tracking.muscle_hand else "")
                overlay_changed = overlay != last_overlay
                if overlay_changed:
                    viewer.set_texts(viewer_overlays(*overlay))
                    last_overlay = overlay
                if (pose_changed or heat is not None or overlay_changed or comparison_changed
                        or anatomy_changed or now >= next_idle_sync):
                    viewer.sync()
                    next_idle_sync = now + .1
            previous = now
            seq += 1
            time.sleep(max(0, 1/60 - (time.perf_counter() - now)))
        max_delta = np.max(np.abs(tracking.data.qpos - tracking.pose_model.base))
        print(f"Done | applied {applied} | invalid {rejected} | final pose change {max_delta:.3f} rad", flush=True)
    if lsl:
        lsl.close_stream()


if __name__ == "__main__":
    main()
