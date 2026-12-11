"""Read-only inspection of prepared landmark targets and neutral calibration candidates.

A stable palm does not prove a neutral wrist. Review candidates against the protocol
or recording before using them. No training, calibration or data changes here.
"""
import argparse
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def inspect(t, trial, gesture, orientation, valid, frames, palm_valid, seconds=1.0):
    t=np.asarray(t,float); valid=np.asarray(valid,bool); frames=np.asarray(frames,float)
    n=len(t)
    if t.shape!=(n,) or n<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('invalid timestamps')
    if valid.ndim!=2 or valid.shape[0]!=n or frames.shape!=(n,3,3) or any(np.shape(a)!=(n,) for a in (trial,gesture,orientation,palm_valid)):
        raise ValueError('shape mismatch')
    if not np.isfinite(seconds) or seconds<=0: raise ValueError('invalid interval length')
    p=np.asarray(palm_valid,bool)&np.isfinite(frames).all(axis=(1,2))
    if p.any():
        f=frames[p]; proper=(np.max(np.abs(f.transpose(0,2,1)@f-np.eye(3)),axis=(1,2))<1e-5)&(np.abs(np.linalg.det(f)-1)<1e-5)
        p[np.flatnonzero(p)]=proper
    full=valid.all(axis=1)
    groups=[]; by_orientation=[]; candidates=[]
    for o in np.unique(orientation):
        sel=orientation==o
        by_orientation.append((str(o),int(sel.sum()),float(full[sel].mean()),float(valid[sel].mean()),float(p[sel].mean())))
        for g in np.unique(gesture[sel]):
            m=sel&(gesture==g)
            groups.append((str(o),str(g),int(m.sum()),float(full[m].mean()),float(valid[m].mean()),float(p[m].mean())))
    # Use neutral-labeled non-wrist trials only. Restrict candidates to contiguous
    # 1-second windows, never crossing a trial boundary or invalid orientation.
    dt=float(np.median(np.diff(t))); max_step=1.5*dt
    for tid in np.unique(trial):
        ix=np.flatnonzero(trial==tid)
        if len(np.unique(orientation[ix]))!=1 or len(np.unique(gesture[ix]))!=1: raise ValueError('trial spans distinct conditions')
        if str(orientation[ix[0]]).casefold()!='neutral' or 'wrist' in str(gesture[ix[0]]).casefold(): continue
        ix=ix[p[ix]]
        if not len(ix): continue
        blocks=np.split(ix,np.flatnonzero((np.diff(ix)!=1)|(np.diff(t[ix])>max_step))+1)
        best=None
        for block in blocks:
            if len(block)<5: continue
            # Nonoverlapping candidates to limit search, no test-set tuning.
            start=0
            while start<len(block):
                end=int(np.searchsorted(t[block],t[block[start]]+seconds-1e-8))
                if end>=len(block): break
                sub=block[start:end+1]; start=end+1
                if len(sub)<5: continue
                r=Rotation.from_matrix(frames[sub]); ref=r.mean()
                residual=np.degrees((ref.inv()*r).magnitude()); p95=float(np.percentile(residual,95))
                if p95<=10:
                    row=(str(tid),str(gesture[sub[0]]),float(t[sub[0]]),float(t[sub[-1]]),p95,len(sub))
                    if best is None or row[4]<best[4]: best=row
        if best is not None: candidates.append(best)
    return by_orientation,groups,sorted(candidates,key=lambda row:row[4])


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--results-root',default=os.environ.get('RESULTS_ROOT')); a.add_argument('--subject',default='sub-001'); a.add_argument('--session',default='ses-008'); a.add_argument('--hand-slot',type=int,choices=(0,1),default=0)
    args=a.parse_args()
    if not args.results_root: a.error('provide RESULTS_ROOT or --results-root')
    f=Path(args.results_root)/'processed'/f'{args.subject}_{args.session}_run-001_landmark_orientation_slot{args.hand_slot}.npz'
    with np.load(f,allow_pickle=False) as d:
        q=d['bend_angles_deg']; valid=d['bend_valid'].astype(bool)&np.isfinite(q)
        ori,groups,candidates=inspect(d['time'],d['trial_id'],d['gesture'],d['orientation'],valid,d['palm_rotation_matrix'],d['palm_orientation_valid'])
        print('Orientation | windows | all bends valid % | individual target coverage % | palm valid %')
        for o,n,full,j,p in ori: print(f'{o:12} {n:6d} {100*full:7.2f} {100*j:7.2f} {100*p:7.2f}')
        print('\nLowest complete-angle coverage by condition (up to 12):')
        for o,g,n,full,j,p in sorted(groups,key=lambda row:row[3])[:12]: print(f'{o:12} {g:24} {n:5d} {100*full:7.2f} {100*j:7.2f} {100*p:7.2f}')
        print('\nNeutral candidate intervals (stability only; confirm neutral wrist and forearm independently):')
        print('Trial | gesture | start XDF s | end XDF s | rotation P95 deviation deg | windows')
        for tid,g,s,e,p95,n in candidates[:8]: print(f'{tid:8} {g:24} {s:.6f} {e:.6f} {p95:.3f} {n}')
        if not candidates: print('No suitable candidates; review protocol or raw tracking.')
        print('\nCandidates are ranked by palm stability, not anatomical accuracy. Do not choose a reference using held-out evaluation data.')

if __name__=='__main__': main()
