"""Adult male display proportions for Pose Studio's MyoSim full body."""

from copy import copy

import mujoco as mj
import numpy as np


def display_model(source):
    """Make a forward-kinematics-only copy. Never use it for fitting or dynamics."""
    model = copy(source)
    rest = mj.MjData(model)
    mj.mj_forward(model, rest)

    # Approximate ANSUR II male proportions at 1.75 m. Each length changes
    # about its proximal joint. Children inherit the parent's endpoint shift.
    factors = {"clavicle": 1.075, "scapula": 1., "humerus": 1.08,
               "ulna": 1.08, "lunate": 1.07, "talus": .90}
    scale = np.ones(model.nbody)
    for i in range(1, model.nbody):
        parent = model.body_parentid[i]
        model.body_pos[i] *= scale[parent]
        name = model.body(i).name.removesuffix("_l").removesuffix("_r")
        scale[i] = factors.get(name, scale[parent])

    model.jnt_pos[:] *= scale[model.jnt_bodyid, None]
    model.site_pos[:] *= scale[model.site_bodyid, None]
    model.geom_pos[:] *= scale[model.geom_bodyid, None]
    meshes = model.geom_type == mj.mjtGeom.mjGEOM_MESH
    model.geom_size[~meshes] *= scale[model.geom_bodyid[~meshes], None]
    mesh_scale = np.ones(model.nmesh)
    mesh_scale[model.geom_dataid[meshes]] = scale[model.geom_bodyid[meshes]]
    model.mesh_vert[:] *= np.repeat(mesh_scale, model.mesh_vertnum)[:, None]

    # Extend the cervical column from its fixed base to the new skull pivot.
    # Mesh vertices and the head offset have different local coordinate frames.
    rise = .044
    model.body("head").pos[:] += rise * rest.body("neck").xmat.reshape(3, 3)[2]
    geom = model.geom("hat_cervical")
    mesh = geom.dataid[0]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    up = rest.geom(geom.id).xmat.reshape(3, 3)[2]
    height = vertices @ up
    vertices += np.outer((height - height.min()) / np.ptp(height), rise * up)
    return model
