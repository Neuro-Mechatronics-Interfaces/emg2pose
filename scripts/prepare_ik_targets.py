"""Export palm-local landmark targets for explicit model landmark annotation/IK.
No conversion to physical model units without explicit calibration. No inferred joint angles.
"""
import argparse,os,json
from pathlib import Path
import numpy as np

def local_targets(x,r,valid,palm):
    x=np.asarray(x,float);r=np.asarray(r,float);valid=np.asarray(valid,bool);palm=np.asarray(palm,bool)
    if x.ndim!=3 or x.shape[1:]!=(21,3) or r.shape!=(len(x),3,3) or valid.shape!=x.shape[:2] or palm.shape!=(len(x),):raise ValueError('shape mismatch')
    proper=np.isfinite(r).all(axis=(1,2)) & (np.max(abs(r.transpose(0,2,1)@r-np.eye(3)),axis=(1,2))<1e-5)&(abs(np.linalg.det(r)-1)<1e-5)
    v=valid&np.isfinite(x).all(axis=2)&(palm&proper&valid[:,0]&np.isfinite(x[:,0]).all(axis=1))[:,None]
    y=np.einsum('nki,nij->nkj',x-x[:,0:1],r);y[~v]=np.nan
    return y,v

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--results-root',default=os.getenv('RESULTS_ROOT'));a.add_argument('--subject',default='sub-001');a.add_argument('--session',default='ses-008');a.add_argument('--hand-slot',type=int,choices=(0,1),default=0);a.add_argument('--meters-per-unit',type=float,help='explicit independently verified unit scale');args=a.parse_args()
    if not args.results_root or (args.meters_per_unit is not None and (not np.isfinite(args.meters_per_unit) or args.meters_per_unit<=0)):a.error('invalid root or scale')
    p=Path(args.results_root)/'processed'/f'{args.subject}_{args.session}_run-001_landmark_orientation_slot{args.hand_slot}.npz';out=p.with_name(p.stem+'_ik_targets.npz');meta=out.with_suffix('.json')
    if out.exists() or meta.exists():a.error('output exists')
    with np.load(p,allow_pickle=False) as d:
        y,v=local_targets(d['landmarks'],d['palm_rotation_matrix'],d['landmark_valid'],d['palm_orientation_valid']); scale=args.meters_per_unit; y=y*(scale if scale is not None else 1)
        np.savez_compressed(out,time=d['time'],trial_id=d['trial_id'],gesture=d['gesture'],orientation=d['orientation'],landmarks_palm=y,landmark_valid=v,units=np.array('m' if scale is not None else 'unverified_source_units'))
    r=dict(source=str(p),windows=len(y),valid_counts=v.sum(axis=0).tolist(),windows_with_at_least_8_landmarks=int((v.sum(axis=1)>=8).sum()),units='m' if scale is not None else 'unverified_source_units',meters_per_unit=scale,note='Palm-relative targets remove world translation/orientation. No wrist/forearm motion inferred. Explicit model landmark annotations and independent scale required before IK.')
    meta.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2));print(out)
if __name__=='__main__':main()
