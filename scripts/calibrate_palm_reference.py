"""Export fixed-axis palm orientation proxy from an independently reviewed neutral interval.
No XDF reload. For calibrated models, exclude reference trial from evaluation or use independent calibration data.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from audit_reconstruct_landmarks_orientation import relative_orientation

def calibrate(t,r,valid,trial,gesture,ori,start,end,tilt=15):
    t=np.asarray(t); r=np.asarray(r,float).copy(); valid=np.asarray(valid,bool)
    r[~valid]=np.nan
    m=(t>=start)&(t<=end)
    if not m.any() or len(np.unique(trial[m]))!=1 or set(ori[m])!={'neutral'} or any('wrist' in str(g).lower() for g in gesture[m]): raise ValueError('reference must lie in one neutral non-wrist trial')
    if not valid[m].all() or np.max(np.diff(t[m]),initial=0)>1.5*np.median(np.diff(t)): raise ValueError('invalid or discontinuous reference')
    f=r[m];
    if not np.allclose(f.transpose(0,2,1)@f,np.eye(3),atol=1e-5) or not np.allclose(np.linalg.det(f),1,atol=1e-5): raise ValueError('invalid reference rotation matrices')
    roll,axis,proxy,audit=relative_orientation(t,r,r,start,end,tilt)
    audit['reference_trial']=str(trial[m][0]); audit['calibration_data']='aligned palm frames; not independent forearm measurement'; audit['calibration_trial_must_be_excluded_from_evaluation']=True
    return roll,axis,proxy,audit

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--results-root',default=os.getenv('RESULTS_ROOT'));a.add_argument('--subject',default='sub-001');a.add_argument('--session',default='ses-008');a.add_argument('--hand-slot',type=int,default=0,choices=(0,1));a.add_argument('--neutral-start',type=float,required=True);a.add_argument('--neutral-end',type=float,required=True);a.add_argument('--confirm-neutral',action='store_true');args=a.parse_args()
    if not args.results_root or not args.confirm_neutral: a.error('provide root and independently confirm neutral wrist/forearm interval')
    p=Path(args.results_root)/'processed'/f'{args.subject}_{args.session}_run-001_landmark_orientation_slot{args.hand_slot}.npz'; out=p.with_name(p.stem+'_calibrated.npz'); meta=out.with_suffix('.json')
    if out.exists() or meta.exists():a.error('output exists')
    with np.load(p,allow_pickle=False) as d:
        roll,tilt,proxy,audit=calibrate(d['time'],d['palm_rotation_matrix'],d['palm_orientation_valid'],d['trial_id'],d['gesture'],d['orientation'],args.neutral_start,args.neutral_end)
        np.savez_compressed(out,time=d['time'],trial_id=d['trial_id'],gesture=d['gesture'],orientation=d['orientation'],palm_roll_deg=roll,palm_axis_tilt_deg=tilt,forearm_roll_proxy_deg=proxy,forearm_roll_proxy_valid=np.isfinite(proxy))
    meta.write_text(json.dumps(audit,indent=2,allow_nan=False)); print(json.dumps(audit,indent=2));print(out)
if __name__=='__main__':main()
