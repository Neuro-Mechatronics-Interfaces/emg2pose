"""Estimate and apply per-digit geometry for kinematic MyoHand visualization."""

import mujoco as mj
import numpy as np


def estimate_segment_lengths(landmarks_m):
    """Estimate fixed segment lengths from separate open-hand calibration frames."""
    landmarks = np.asarray(landmarks_m, dtype=float)
    if landmarks.ndim != 3 or landmarks.shape[1:] != (21, 3):
        raise ValueError("Expected calibration landmarks shaped (frames, 21, 3) in metres")
    chains = landmarks[:, 1:].reshape(-1, 5, 4, 3)
    lengths = np.linalg.norm(np.diff(chains, axis=2), axis=-1)
    if np.any(np.isfinite(lengths).sum(axis=0) < 30):
        raise ValueError("Need at least 30 observed calibration samples per finger segment")
    lengths = np.nanmedian(np.where(np.isfinite(lengths), lengths, np.nan), axis=0)
    if np.any((lengths < .005) | (lengths > .080)):
        raise ValueError("Open-hand calibration lengths are outside the expected metre range")
    return lengths


def _scale_bone_mesh(model, data, body, start, axis, factor):
    used_meshes = model.geom_dataid[model.geom_type == mj.mjtGeom.mjGEOM_MESH]
    geoms = np.flatnonzero((model.geom_bodyid == body) & (model.geom_group == 0)
                          & (model.geom_type == mj.mjtGeom.mjGEOM_MESH))
    for geom in geoms:
        mesh = model.geom_dataid[geom]
        if np.count_nonzero(used_meshes == mesh) != 1:
            raise ValueError("A calibrated finger bone mesh must have one geometry instance")
        rotation = data.geom_xmat[geom].reshape(3, 3)
        origin = (start - data.geom_xpos[geom]) @ rotation
        local_axis = axis @ rotation
        first = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[first:first + model.mesh_vertnum[mesh]]
        vertices += ((vertices - origin) @ local_axis)[:, None] * (factor - 1) * local_axis
        first = model.mesh_normaladr[mesh]
        normals = model.mesh_normal[first:first + model.mesh_normalnum[mesh]]
        normals += (normals @ local_axis)[:, None] * (1 / factor - 1) * local_axis
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        np.divide(normals, lengths, out=normals, where=lengths > 0)


def rescale_finger_segments(model, data, anchors, tips, lengths_m):
    """Resize bones and their landmark chain for rendering with forward kinematics."""
    lengths = np.asarray(lengths_m, dtype=float)
    if lengths.shape != (5, 3) or not np.isfinite(lengths).all():
        raise ValueError("Expected finite lengths for three segments on each of five digits")

    mj.mj_kinematics(model, data)
    chains = np.stack([np.vstack((data.xanchor[joints], data.site_xpos[tip]))
                       for joints, tip in zip(anchors, tips, strict=True)])
    spans = np.diff(chains, axis=1)
    original = np.linalg.norm(spans, axis=-1)
    factors = lengths / original
    if np.any((factors < .5) | (factors > 1.8)):
        raise ValueError("Finger lengths exceed MyoHand's geometric calibration range")

    for digit, (joints, tip) in enumerate(zip(anchors, tips, strict=True)):
        bodies = model.jnt_bodyid[joints]
        if (not np.array_equal(model.body_parentid[bodies[1:]], bodies[:-1])
                or model.site_bodyid[tip] != bodies[-1]):
            raise ValueError("Unexpected MyoHand finger chain attachments")
        for i, body in enumerate(bodies):
            span = spans[digit, i]
            factor = factors[digit, i]
            _scale_bone_mesh(model, data, body, chains[digit, i], span / original[digit, i], factor)
            displacement = (factor - 1) * span @ data.xmat[body].reshape(3, 3)
            if i < 2:
                model.body_pos[bodies[i + 1]] += displacement
            else:
                model.site_pos[tip] += displacement

    mj.mj_kinematics(model, data)
    updated = np.stack([np.vstack((data.xanchor[joints], data.site_xpos[tip]))
                        for joints, tip in zip(anchors, tips, strict=True)])
    if not np.allclose(np.linalg.norm(np.diff(updated, axis=1), axis=-1), lengths, atol=1e-8):
        raise RuntimeError("Resized model did not reproduce the requested segment lengths")
