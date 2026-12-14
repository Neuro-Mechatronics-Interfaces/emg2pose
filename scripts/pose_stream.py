"""Local UDP landmark stream for the bilateral MyoSim upper-body rig."""

import json
import socket
from threading import Lock, Thread
from time import monotonic
from itertools import count

import mujoco as mj
import numpy as np

from emg2hand.optical_arm import OpticalArm, shoulder_alignment, torso_alignment, unit
from emg2hand.optical_detail import Hand, Head, standing_pose


def decode_body(data):
    packet = json.loads(data)
    if (not isinstance(packet, dict) or packet.get("schema") not in ("rig_pose.v1", "mavis.rig_pose.v1")
            or packet.get("coordinate_space") != "calibrated_world_meters"
            or packet.get("timestamp_clock") != "perf_counter"):
        raise ValueError("Expected a calibrated rig pose")
    stamp = packet["timestamp"]
    subject = packet.get("subject_id")
    if (type(stamp) not in (int, float) or not np.isfinite(float(stamp))
            or (subject is not None and (not isinstance(subject, str) or not 0 < len(subject) <= 64))):
        raise ValueError("Invalid rig pose metadata")
    hands = {}
    raw = packet.get("hand_landmarks_m")
    if isinstance(raw, dict):
        for label in ("right", "left"):
            if raw.get(label) is not None:
                try:
                    hands[label[0]] = decode_points(raw[label], 21)
                except ValueError:
                    continue
    points = packet.get("body_landmarks_m")
    body = np.full((33, 3), np.nan) if points is None and hands else decode_points(points, 33)
    return stamp, subject, body, hands


def decode_points(points, count):
    if not isinstance(points, list) or len(points) != count:
        raise ValueError("Expected MediaPipe landmarks")
    body = np.full((count, 3), np.nan)
    for i, point in enumerate(points):
        if point is None or (isinstance(point, list) and len(point) == 3 and None in point):
            continue
        if (not isinstance(point, list) or len(point) != 3
                or any(type(x) not in (int, float) or not abs(x) < 1e4 for x in point)):
            raise ValueError("Invalid world point")
        body[i] = point
    return body


class UpperBodyFit:
    """Fit in the torso frame, then rotate the entire render around the sacrum."""

    def __init__(self, model):
        self.model = model
        self.indices = {model.joint(i).name: i for i in range(model.njnt)}
        self.lo, self.hi = np.zeros((2, model.nq))
        self.lo[model.jnt_qposadr], self.hi[model.jnt_qposadr] = model.jnt_range.T
        # The two studio rigs have independent polynomial couplings. Evaluate
        # them in one pass inside the arm optimizer rather than looping per joint.
        active = (model.eq_active0 != 0) & (model.eq_type == mj.mjtEq.mjEQ_JOINT)
        dependent, driver = model.eq_obj1id[active], model.eq_obj2id[active]
        if np.intersect1d(dependent, driver).size:
            raise ValueError("Expected independent MyoSim scalar joint couplings")
        self.dst = model.jnt_qposadr[dependent]
        self.src = model.jnt_qposadr[driver.clip(min=0)]
        self.coefficients = model.eq_data[active, :5].T.copy()
        self.coefficients[1:, driver < 0] = 0
        self.arms = {side: OpticalArm(self, side) for side in ("r", "l")}
        self.hands = {side: Hand(model, side) for side in self.arms}
        self.rest = standing_pose(model)
        self.apply_couplings(self.rest)
        self.reset()

    def reset(self):
        self.neutral = None
        self.up = None
        self.use_hips = False
        self.rotation = np.eye(3)
        self.head = Head()
        self.target = self.rest.copy()
        self.status = "Waiting for both shoulders and either hips or ears"

    def apply_couplings(self, qpos):
        base = self.model.qpos0
        delta = qpos[self.src] - base[self.src]
        qpos[self.dst] = base[self.dst] + np.polynomial.polynomial.polyval(
            delta, self.coefficients, tensor=False)

    def leg(self, side, points, alignment):
        hip, knee, ankle = points
        thigh, shin = unit(knee - hip), unit(ankle - knee)
        if thigh is None or alignment is None:
            return "held"

        def set_angle(name, value):
            i = self.model.jnt_qposadr[self.indices[f"{name}_{side}"]]
            self.target[i] = np.clip(value, self.lo[i], self.hi[i])

        lateral, posterior, up = alignment @ thigh
        set_angle("hip_flexion", np.arctan2(-posterior, -up))
        set_angle("hip_adduction", np.arcsin(np.clip(lateral, -1., 1.)) * (1 if side == "r" else -1))
        if shin is None:
            return "hip only"
        set_angle("knee_angle", np.arccos(np.clip(thigh @ shin, -1., 1.)))
        return "hip + knee"

    def update(self, body, hands=None):
        hands = hands or {}
        body = body.copy()
        for side, wrist in (("r", 16), ("l", 15)):
            if side in hands and not np.isfinite(body[wrist]).all():
                body[wrist] = hands[side][0]
        shoulders = body[[11, 12]]
        hips = np.isfinite(body[[23, 24]]).all()
        if self.neutral is None:
            self.use_hips = hips
            self.up = None
            if not hips and np.isfinite(body[[7, 8]]).all():
                # Only use the ears at calibration. Nodding must not tilt the torso.
                self.up = body[[7, 8]].mean(axis=0) - shoulders.mean(axis=0)
        full = self.use_hips and hips
        alignment = None
        if full:
            alignment = torso_alignment(body)
        elif self.up is not None:
            alignment = shoulder_alignment(shoulders, self.up)
        if alignment is not None:
            if self.neutral is None:
                self.neutral = alignment
            if full:
                self.up = alignment.T @ np.array([0., 0., 1.])
            self.rotation = self.neutral @ alignment.T
        if self.neutral is None:
            self.status = ("Waiting for both shoulders" if not np.isfinite(shoulders).all()
                           else "Waiting for both hips or both ears")
            if hands:
                self.status = " · ".join([f"{s.upper()} {self.hands[s].update(self.target, p, None)}"
                                          for s, p in hands.items()] + [self.status])
            return
        source = "Torso tracking" if full else "Shoulders tracking · pitch held"
        parts = [source if alignment is not None else "Torso held"]
        parts.append("Head tracking" if self.head.update(body, alignment) else "Head held")
        for side, arm in self.arms.items():
            arm_state = arm.update(self.target, body, alignment)
            self.apply_couplings(self.target)
            hand_state = self.hands[side].update(self.target, hands.get(side), alignment)
            parts.append(f"{side.upper()} {arm_state}, {hand_state}")
        if "hip_flexion_r" in self.indices:
            right = self.leg("r", body[[24, 26, 28]], alignment)
            left = self.leg("l", body[[23, 25, 27]], alignment)
            parts.append(f"Legs R {right}, L {left}")
        self.status = " · ".join(parts)


_revisions = count(1)


class BodyStream:
    """Keep one recent sample while the renderer is busy or paused."""

    def __init__(self, port, model):
        self.fit = UpperBodyFit(model)
        self.lock = Lock()
        self.latest = None
        self.applied = None
        self.revision = next(_revisions)
        self.received = self.gaps = self.invalid = self.out_of_order = 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(("127.0.0.1", port))
        except OSError:
            self.sock.close()
            raise
        self.sock.settimeout(.2)
        Thread(target=self.receive, daemon=True).start()

    def receive(self):
        while True:
            try:
                sample = decode_body(self.sock.recv(65535))
            except TimeoutError:
                continue
            except (KeyError, ValueError, OverflowError, RecursionError):
                with self.lock:
                    self.invalid += 1
                continue
            except OSError:
                return
            now = monotonic()
            with self.lock:
                if self.latest and sample[0] <= self.latest[1][0] and now - self.latest[0] < 1:
                    self.out_of_order += 1
                    continue
                if self.latest and now - self.latest[0] > .6:
                    self.gaps += 1
                self.received += 1
                self.latest = now, sample

    def diagnostics(self):
        """Receiver timing only. Never return participant IDs or landmarks."""
        with self.lock:
            age = round(1000 * (monotonic() - self.latest[0])) if self.latest else None
            return dict(received=self.received, gaps=self.gaps, invalid=self.invalid,
                        outOfOrder=self.out_of_order, ageMs=age)

    def pose(self, reset=False):
        with self.lock:
            latest = self.latest
        if reset:
            self.fit.reset()
            self.applied = None
            self.revision = next(_revisions)
        if latest is None:
            return "Waiting for UDP landmarks"
        received, (_, subject, body, hands) = latest
        if monotonic() - received > .6:
            return "Stream paused · holding pose"
        if self.applied is not latest:
            if self.applied and subject != self.applied[1][1]:
                self.fit.reset()
            self.fit.update(body, hands)
            self.applied = latest
            self.revision = next(_revisions)
        return self.fit.status
