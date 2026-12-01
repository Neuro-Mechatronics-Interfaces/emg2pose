"""Compile registry models and record actual names and sizes; optional local runtime."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--models', nargs='+', default=['myohand_r','myoarm_r'])
    args = p.parse_args()
    if args.output.exists():
        p.error('Output exists; choose a new output path')
    import mujoco
    import myo_sim
    result = {'myo_sim_version': myo_sim.__version__, 'mujoco_version': mujoco.__version__, 'models': {}}
    for name in args.models:
        model, data = myo_sim.load(name)
        mujoco.mj_forward(model, data)
        def names(kind, count):
            return [mujoco.mj_id2name(model, kind, i) for i in range(count)]
        result['models'][name] = {'nq':int(model.nq),'nv':int(model.nv),'nu':int(model.nu),
            'joints':names(mujoco.mjtObj.mjOBJ_JOINT,model.njnt),
            'actuators':names(mujoco.mjtObj.mjOBJ_ACTUATOR,model.nu),
            'tendons':names(mujoco.mjtObj.mjOBJ_TENDON,model.ntendon)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)

if __name__ == '__main__':
    main()
