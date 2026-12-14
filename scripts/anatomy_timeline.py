"""Fit a whole recorded take without inventing motion through long tracking gaps."""

from collections import Counter

import mujoco as mj
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from anatomy_scene import capture_scene, encode_scene
from emg2hand.live_pose_models import palm_frame
from emg2hand.optical_arm import torso_alignment
from live_myohand import Tracking


def load_timeline(path):
    with np.load(path, allow_pickle=False) as source:
        times = source["time_s"].astype(float)
        body = source["body_landmarks_m"].astype(float)
        hand = source["hand_landmarks_m"].astype(float)
        imputed = source["hand_estimated"].astype(bool)
        label = str(source["label"].item())
    if (times.ndim != 1 or len(times) < 20 or not np.isfinite(times).all()
            or body.shape != (len(times), 33, 3) or hand.shape != (len(times), 21, 3)
            or imputed.shape != (len(times), 21)):
        raise ValueError("Invalid full arm timeline")
    intervals = np.diff(times)
    if (intervals <= 0).any() or not np.allclose(intervals, np.median(intervals), rtol=.05, atol=1e-5):
        raise ValueError("Arm timeline needs an evenly sampled capture clock")
    return times - times[0], body, hand, imputed, label


def filter_observed(landmarks, sos):
    filtered = landmarks.copy()
    for point in range(landmarks.shape[1]):
        frames = np.flatnonzero(np.isfinite(landmarks[:, point]).all(1))
        for span in np.split(frames, np.flatnonzero(np.diff(frames) != 1) + 1):
            if len(span) >= 12:
                filtered[span, point] = sosfiltfilt(sos, landmarks[span, point], axis=0)
    return filtered


def inspection_tracks(hand, imputed):
    """Preserve the optical distance before filtering, inverse kinematics or holding."""
    gap = np.linalg.norm(hand[:, 4] - hand[:, 8], axis=1) * 1000
    return dict(gapMm=[float(v) if np.isfinite(v) else None for v in gap],
                estimated=imputed[:, [4, 8]].any(axis=1).tolist())


def recorded_timeline(recording, camera, skin_path=None, sleeve=None, avatar_profile="male"):
    times, body, hand, imputed, label = recording
    inspection = inspection_tracks(hand, imputed)
    if sleeve is not None:
        inspection["frameIds"] = sleeve["sdk_frame_id"].tolist()
    rate = 1. / np.median(np.diff(times))
    cutoff = min(4., .32 * rate)
    sos = butter(2, cutoff, fs=rate, output="sos")
    body, hand = filter_observed(body, sos), filter_observed(hand, sos)
    torso_frames = [torso_alignment(frame) for frame in body]
    observed_torsos = [frame for frame in torso_frames if frame is not None]
    if not observed_torsos:
        raise ValueError("No observed torso references for arm playback")
    reference = Rotation.from_matrix(np.stack(observed_torsos)).mean().as_matrix()

    tracker = Tracking(None, "myoarm")
    model, data = tracker.model, tracker.data
    wrist_in_palm = Rotation.from_matrix(tracker.model_palm.T) * tracker.reference_wrist
    poses = []
    quality = []
    counts = Counter()
    prior_torso, prior_stamp = reference, -np.inf
    previous_has_palm = False
    for t, body_frame, hand_frame, estimated, fresh_torso in zip(times, body, hand, imputed, torso_frames, strict=True):
        if fresh_torso is not None:
            prior_torso, prior_stamp = fresh_torso, t
        alignment = prior_torso if t - prior_stamp <= .24 else reference
        # The optical hand uses a shared origin with the elbow solve when the
        # hand-track wrist is within a plausible distance of the body estimate.
        body_frame = body_frame.copy()
        hand_wrist, body_wrist = hand_frame[0], body_frame[16]
        if np.isfinite(hand_wrist).all() and (not np.isfinite(body_wrist).all()
                or np.linalg.norm(hand_wrist - body_wrist) < .085):
            body_frame[16] = hand_wrist
        local_body = body_frame @ alignment.T
        local_hand = hand_frame @ alignment.T
        # The optical solver uses this fixed torso basis as its target frame.
        # If no bilateral torso is visible, a recent or session-wide basis
        # stabilizes the model without pretending the torso was tracked.
        if np.isfinite(body_frame[12]).all():
            shoulder = local_body[12].copy()
            local_body[11] = shoulder + [.30, 0., 0.]
            local_body[23] = local_body[24] = shoulder + [.15, 0., -.48]
        else:
            local_body[12] = np.nan
        try:
            _, palm = palm_frame(local_hand)
        except ValueError:
            palm = None
        if palm is not None and not previous_has_palm:
            tracker.reset_landmark_fit()
            tracker.wrist_estimate = None
        status = tracker.update(None, local_hand if palm is not None else None, None, local_body)
        wrist_status = ""
        if palm is not None:
            wrist_status = tracker.fit_wrist_orientation(Rotation.from_matrix(palm) * wrist_in_palm)
        tracker.pose_model.apply_couplings(tracker.target)
        tracker.advance()
        shoulder_fit = "shoulder +" in status or "shoulder only" in status
        elbow_fit = "shoulder + elbow" in status or "elbow only" in status
        wrist_fit = "wrist estimate" in wrist_status
        digit_fit = "landmark digits " in status and "landmark digits 0/5" not in status
        all_digits = "landmark digits 5/5" in status
        for good, name in ((shoulder_fit, "shoulder"), (elbow_fit, "elbow"),
                           (wrist_fit, "wrist"), (all_digits, "all_digits"),
                           (fresh_torso is not None, "observed_torso")):
            counts[name] += int(good)
        bits = (int(shoulder_fit) | int(elbow_fit) << 1 | int(wrist_fit) << 2 | int(digit_fit) << 3
                | int(all_digits) << 4 | int(fresh_torso is not None) << 5
                | (int(estimated.any()) << 6))
        quality.append(bits)
        poses.append(data.qpos.copy())
        previous_has_palm = palm is not None

    print(f"{label} | {len(times)} frames | {times[-1]:.2f} seconds | fitted {dict(counts)}", flush=True)

    def apply_frame(index, _t):
        data.qpos[:] = poses[index]
        mj.mj_forward(model, data)

    scene = capture_scene(model, data, times, apply_frame, description=(
        f"{label}. {cutoff:g} Hz smoothing within observed intervals. Missing joints hold their last pose."),
        camera=camera, studio_layers=True, skin_path=skin_path, sleeve=sleeve,
        avatar_profile=avatar_profile, path_samples=12)
    scene["inspection"] = inspection
    scene["motionQuality"] = quality
    scene["motionCounts"] = dict(counts)
    return encode_scene(scene)
