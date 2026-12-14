"""Preview native MyoSim anatomy and export a local browser replay."""

import argparse
from pathlib import Path

import mujoco as mj
import myo_sim
import numpy as np


MODELS = {"upper": "myotorso_arms", "full": "myofullbody"}

def apply_joint_couplings(model, qpos):
    """Apply native scalar joint equality polynomials about the rest pose."""
    for i in range(model.neq):
        if not model.eq_active0[i] or model.eq_type[i] != mj.mjtEq.mjEQ_JOINT:
            continue
        dependent, driver = model.eq_obj1id[i], model.eq_obj2id[i]
        destination = model.jnt_qposadr[dependent]
        source = model.jnt_qposadr[driver] if driver >= 0 else None
        delta = 0. if source is None else qpos[source] - model.qpos0[source]
        qpos[destination] = (model.qpos0[destination]
                             + np.polynomial.polynomial.polyval(delta, model.eq_data[i, :5]))


def demo_pose(model, data, t):
    """Draw a repeatable pose sequence on the native joint and tendon geometry."""
    data.qpos[:] = model.qpos0
    cycle = .5 - .5 * np.cos(2 * np.pi * t / 6)
    hand = .5 - .5 * np.cos(2 * np.pi * t / 3)
    targets = {"flex_extension": 7 * cycle, "lat_bending": 5 * cycle,
               "axial_rotation": 10 * cycle, "elv_angle_r": 28,
               "elv_angle_l": 20, "shoulder_elv_r": 14 + 55 * cycle,
               "shoulder_elv_l": 16 + 22 * (1 - cycle), "elbow_flexion_r": 22 + 74 * cycle,
               "elbow_flexion_l": 25 + 28 * (1 - cycle), "pro_sup_r": -35 + 76 * cycle,
               "flexion_r": -12 + 25 * hand}
    for digit in range(2, 6):
        for joint, degrees in ((f"mcp{digit}_flexion", 45), (f"pm{digit}_flexion", 55),
                               (f"md{digit}_flexion", 25)):
            name = f"{joint}_r"
            if mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name) < 0:
                name = joint
            targets[name] = degrees * hand
    targets.update(mp_flexion_r=-18 * hand, ip_flexion_r=-22 * hand)
    for name, degrees in targets.items():
        joint = model.joint(name).id
        data.qpos[model.jnt_qposadr[joint]] = np.clip(np.deg2rad(degrees), *model.jnt_range[joint])

    apply_joint_couplings(model, data.qpos)
    data.qvel[:] = 0.
    mj.mj_forward(model, data)


def advance_physics(model, data, target, error, elapsed, steps):
    """Track the demo with a virtual position controller through native physics."""
    demo_pose(model, target, elapsed)
    for _ in range(steps):
        mj.mj_step1(model, data)
        mj.mj_differentiatePos(model, error, 1., data.qpos, target.qpos)
        acceleration = np.clip(100 * error - 20 * data.qvel, -100., 100.)
        mj.mj_mulM(model, data, data.qfrc_applied, acceleration)
        data.qfrc_applied[:] += data.qfrc_bias
        mj.mj_step2(model, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="upper")
    parser.add_argument("--physics", action="store_true", help="Run the clip through MuJoCo dynamics with virtual pose control")
    parser.add_argument("--check", action="store_true", help="Verify the pose sequence without writing a replay")
    parser.add_argument("--output", type=Path, help="New directory for the standalone browser viewer")
    args = parser.parse_args()
    if not args.check and args.output is None:
        parser.error("Provide --output for a browser replay or --check for validation")
    model, data = myo_sim.load(MODELS[args.model])
    demo_pose(model, data, 0.)
    if args.check:
        target = mj.MjData(model)
        error = np.empty(model.nv)
        if args.physics:
            model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_ACTUATION
        for t in np.linspace(0, 6, 31):
            if args.physics:
                advance_physics(model, data, target, error, t, round(.2 / model.opt.timestep))
            else:
                demo_pose(model, data, t)
            if not np.isfinite(data.geom_xpos).all() or np.any(data.warning.number):
                raise RuntimeError("Invalid MyoSim model state during the preview")
        print(f"Verified {args.model} pose sequence: {model.nbody} bodies, {model.nmesh} meshes, "
              f"{model.nu} muscle actuators")
    else:
        from anatomy_scene import bake

        bake(model, data, args.output, args.model, args.physics, demo_pose, advance_physics)


if __name__ == "__main__":
    main()
