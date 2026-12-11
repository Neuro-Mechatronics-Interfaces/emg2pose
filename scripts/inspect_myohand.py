"""Inspect installed MyoSim model, named geometry and actuator mechanics; no fitting."""
import argparse,json
from pathlib import Path
import numpy as np

def inspect(name):
    import mujoco as mj, myo_sim
    m,d=myo_sim.load(name); mj.mj_forward(m,d)
    def named(kind,n):return [mj.mj_id2name(m,kind,i) for i in range(n)]
    joints=named(mj.mjtObj.mjOBJ_JOINT,m.njnt); bodies=named(mj.mjtObj.mjOBJ_BODY,m.nbody); sites=named(mj.mjtObj.mjOBJ_SITE,m.nsite); actuators=named(mj.mjtObj.mjOBJ_ACTUATOR,m.nu)
    return dict(model=name,mujoco_version=mj.__version__,myo_sim_version=myo_sim.__version__,nq=int(m.nq),nv=int(m.nv),nu=int(m.nu),neq=int(m.neq),qpos0=m.qpos0.tolist(),joints=[dict(name=joints[i],type=int(m.jnt_type[i]),qpos_address=int(m.jnt_qposadr[i]),limited=bool(m.jnt_limited[i]),range=m.jnt_range[i].tolist(),body=bodies[m.jnt_bodyid[i]]) for i in range(m.njnt)],bodies=[dict(name=bodies[i],world_xyz_m=d.xpos[i].tolist(),parent=bodies[m.body_parentid[i]]) for i in range(m.nbody)],sites=[dict(name=sites[i],body=bodies[m.site_bodyid[i]],local_xyz_m=m.site_pos[i].tolist(),world_xyz_m=d.site_xpos[i].tolist()) for i in range(m.nsite)],actuators=[dict(name=actuators[i],ctrl_range=m.actuator_ctrlrange[i].tolist(),transmission_type=int(m.actuator_trntype[i]),transmission_id=m.actuator_trnid[i].tolist(),length_at_default=float(d.actuator_length[i])) for i in range(m.nu)],note='Mechanical geometry only. Site locations are not automatically anatomical landmarks or electrical muscle bellies.')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--model',default='myohand_r');a.add_argument('--output',required=True,type=Path);args=a.parse_args();r=inspect(args.model);args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as f:json.dump(r,f,indent=2,allow_nan=False)
    print({k:r[k] for k in ('model','nq','nv','nu','neq')});print(args.output)
if __name__=='__main__':main()
