"""Read-only XDF landmark audit and separate candidate kinematic export.

Schema: historical mavis-track 863cc76ad5596d97302c4e6e5ac20bf5c0a62080,
handtrack/io/broadcast.py and processing/_smoothing.py. Confirm the actual
recording revision and laterality before interpreting anatomical targets.
No model fitting, imputation or replacement of prepared data. Palm orientation
is a geometric measurement; forearm rotation is only a fixed-reference proxy.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np

# Historical broadcaster order, not a general-purpose hand or electrode schema.
NAMES = ['thumb_mcp_bend', 'thumb_ip_bend'] + [
    f'{f}_{j}_bend' for f in ('index','middle','ring','pinky') for j in ('mcp','pip','dip')]
TRIPLES = [(1,2,3),(2,3,4)] + [tr for b in (5,9,13,17)
    for tr in ((0,b,b+1),(b,b+1,b+2),(b+1,b+2,b+3))]
BONES = [(0,1),(1,2),(2,3),(3,4)] + [e for b in (5,9,13,17)
    for e in ((0,b),(b,b+1),(b+1,b+2),(b+2,b+3))]
REF = '863cc76ad5596d97302c4e6e5ac20bf5c0a62080'


def timecheck(t):
    t=np.asarray(t,dtype=float)
    if t.ndim!=1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('timestamps must be finite and strictly increasing')
    return t


def point_mask(lm):
    # Historical tracker can use the all-zero origin as a missing-point sentinel.
    return np.isfinite(lm).all(axis=-1) & np.any(lm!=0,axis=-1)


def reconstruct(lm, eps=1e-8):
    lm=np.asarray(lm,dtype=float)
    if lm.ndim!=3 or lm.shape[1:]!=(21,3): raise ValueError('expected N x 21 x 3 landmarks')
    valid=point_mask(lm); q=np.full((len(lm),len(TRIPLES)),np.nan)
    for i,(a,b,c) in enumerate(TRIPLES):
        u=lm[:,a]-lm[:,b]; v=lm[:,c]-lm[:,b]
        nu=np.linalg.norm(u,axis=1); nv=np.linalg.norm(v,axis=1)
        ok=valid[:,a]&valid[:,b]&valid[:,c]&(nu>eps)&(nv>eps)&np.isfinite(nu)&np.isfinite(nv)
        dot=np.sum((u[ok]/nu[ok,None])*(v[ok]/nv[ok,None]),axis=1)
        q[ok,i]=180.-np.degrees(np.arccos(np.clip(dot,-1,1)))
    return q,valid


def align_masked(t,x,target,max_gap):
    """No extrapolation; require both immediate endpoints finite, except exact hits."""
    t=timecheck(t); target=timecheck(target); x=np.asarray(x,dtype=float)
    if x.ndim!=2 or len(x)!=len(t) or len(t)<2 or max_gap<=0: raise ValueError('invalid interpolation inputs')
    j=np.searchsorted(t,target); a=np.clip(j-1,0,len(t)-1); b=np.clip(j,0,len(t)-1)
    exact=t[b]==target
    inside=(target>=t[0])&(target<=t[-1]); gap=t[b]-t[a]
    bracket=inside & (exact | ((gap>0)&(gap<=max_gap)))
    w=np.divide(target-t[a],gap,out=np.zeros_like(target),where=gap>0)
    y=np.full((len(target),x.shape[1]),np.nan)
    rows=np.flatnonzero(bracket & ~exact)
    y[rows]=(1-w[rows,None])*x[a[rows]]+w[rows,None]*x[b[rows]]
    rows=np.flatnonzero(bracket & exact); y[rows]=x[b[rows]]
    y[~np.isfinite(y)]=np.nan
    return y,bracket



def palm_frames(lm, eps=1e-8, min_sine=.1):
    """Proper right-handed frame: x distal, y radial, z=x cross y.

    Uses wrist and index/middle/pinky MCP points only. z is a constructed
    normal, not a universally palmar-facing axis. No camera/world calibration
    or forearm orientation is inferred from handedness alone.
    """
    lm=np.asarray(lm,dtype=float)
    if lm.ndim!=3 or lm.shape[1:]!=(21,3): raise ValueError('expected N x 21 x 3 landmarks')
    valid=point_mask(lm)[:,[0,5,9,17]].all(axis=1)
    x=lm[:,9]-lm[:,0]; across=lm[:,5]-lm[:,17]
    nx=np.linalg.norm(x,axis=1); na=np.linalg.norm(across,axis=1)
    valid &= np.isfinite(nx)&np.isfinite(na)&(nx>eps)&(na>eps)
    frames=np.full((len(lm),3,3),np.nan)
    ix=np.flatnonzero(valid)
    u=x[ix]/nx[ix,None]; a=across[ix]/na[ix,None]
    y=a-(a*u).sum(axis=1)[:,None]*u
    ny=np.linalg.norm(y,axis=1); good=ny>=min_sine
    ix=ix[good]; u=u[good]; y=y[good]/ny[good,None]
    frames[ix]=np.stack([u,y,np.cross(u,y)],axis=-1)
    return frames,np.isfinite(frames).all(axis=(1,2))


def align_rotations(t,frames,target,max_gap):
    """SLERP only between immediately adjacent valid native frames."""
    from scipy.spatial.transform import Rotation
    t=timecheck(t); target=timecheck(target)
    if len(t)<2 or frames.shape!=(len(t),3,3) or max_gap<=0: raise ValueError('invalid rotation alignment')
    j=np.searchsorted(t,target); a=np.clip(j-1,0,len(t)-1); b=np.clip(j,0,len(t)-1)
    exact=t[b]==target; gap=t[b]-t[a]
    valid=np.isfinite(frames).all(axis=(1,2))
    good=(target>=t[0])&(target<=t[-1])&valid[b]&(exact|(valid[a]&(gap>0)&(gap<=max_gap)))
    out=np.full((len(target),3,3),np.nan)
    ix=np.flatnonzero(good&exact); out[ix]=frames[b[ix]]
    ix=np.flatnonzero(good&~exact)
    if len(ix):
        r0=Rotation.from_matrix(frames[a[ix]]); r1=Rotation.from_matrix(frames[b[ix]])
        frac=(target[ix]-t[a[ix]])/gap[ix]
        rv=(r0.inv()*r1).as_rotvec()*frac[:,None]
        out[ix]=(r0*Rotation.from_rotvec(rv)).as_matrix()
    return out,good


def relative_orientation(native_t,native_frames,aligned,neutral_start=None,neutral_end=None,max_tilt=15.):
    """Fixed-axis palm-roll proxy, NOT independent forearm pronation.

    Neutral reference must be a verified interval with forearm neutral and
    wrist unbent. Positive roll follows the right-hand rule about neutral
    distal axis; anatomical pronation/supination sign is not assigned.
    """
    from scipy.spatial.transform import Rotation
    n=len(aligned); roll=np.full(n,np.nan); tilt=np.full(n,np.nan); proxy=np.full(n,np.nan)
    valid=np.isfinite(aligned).all(axis=(1,2))
    meta={'status':'no neutral calibration; world-frame palm orientation only',
          'max_tilt_deg':float(max_tilt),'neutral_reference':None}
    if neutral_start is None and neutral_end is None: return roll,tilt,proxy,meta
    if neutral_start is None or neutral_end is None or not np.isfinite([neutral_start,neutral_end]).all() or neutral_end<=neutral_start:
        raise ValueError('provide both neutral bounds in XDF seconds, start < end')
    chosen=(native_t>=neutral_start)&(native_t<=neutral_end)&np.isfinite(native_frames).all(axis=(1,2))
    if chosen.sum()<5: raise ValueError('neutral interval has fewer than five valid native palm frames')
    ref=Rotation.from_matrix(native_frames[chosen]).mean(); R=ref.as_matrix()
    residual=(ref.inv()*Rotation.from_matrix(native_frames[chosen])).magnitude()*180/np.pi
    # Avoid a silent calibration on moving or inconsistent frames.
    if np.percentile(residual,95)>10: raise ValueError('neutral interval is not stable (95th percentile deviation >10 degrees)')
    x,y,z=R.T
    ix=np.flatnonzero(valid); f=aligned[ix]
    tilt[ix]=np.degrees(np.arccos(np.clip(f[:,:,0]@x,-1,1)))
    # Radial axis projected into plane normal to nominal forearm axis.
    a=f[:,:,1]@y; b=f[:,:,1]@z
    ok=np.hypot(a,b)>.1
    roll[ix[ok]]=np.degrees(np.arctan2(b[ok],a[ok]))
    use=np.isfinite(roll)&(tilt<=max_tilt); proxy[use]=roll[use]
    meta.update(status='calibrated fixed-axis palm-roll proxy; not independent forearm measurement',neutral_reference=R.tolist(),
        neutral_interval_s=[float(neutral_start),float(neutral_end)],neutral_valid_frames=int(chosen.sum()),neutral_p95_deviation_deg=float(np.percentile(residual,95)),
        proxy_valid_count=int(use.sum()),sign='right-hand rule about calibrated distal axis; anatomical sign unverified')
    return roll,tilt,proxy,meta


def summary(q):
    finite=np.isfinite(q); count=finite.sum(axis=0)
    return {'rows':len(q),'valid_counts':count.tolist(),
        'any_valid':int(finite.any(axis=1).sum()),'all_valid':int(finite.all(axis=1).sum()),
        'any_above_180':int((q>180).any(axis=1).sum()),
        'any_below_0':int((q<0).any(axis=1).sum()),
        'at_least_10_above_150':int(((q>150).sum(axis=1)>=10).sum()),
        'above_150_by_column':(q>150).sum(axis=0).tolist(),
        'percentiles_1_50_95_99': [np.percentile(q[finite[:,i],i],[1,50,95,99]).tolist() if count[i] else None for i in range(q.shape[1])]}


def bone_audit(lm,valid):
    result=[]
    for a,b in BONES:
        length=np.linalg.norm(lm[:,a]-lm[:,b],axis=1)
        ok=valid[:,a]&valid[:,b]&np.isfinite(length)&(length>1e-8)
        vals=length[ok]; med=float(np.median(vals)) if len(vals) else None
        result.append({'landmarks':[a,b],'valid_count':len(vals),
            'length_p1_p50_p99_stream_units':np.percentile(vals,[1,50,99]).tolist() if len(vals) else None,
            'fraction_outside_0.5_to_1.5_times_recording_median':float(np.mean((vals<.5*med)|(vals>1.5*med))) if len(vals) else None})
    return result


def analyze(t,lm,target,old,max_gap=.1):
    raw,pvalid=reconstruct(lm)
    # Mask entire XYZ triples before interpolation; never bridge an explicitly invalid frame.
    flat=np.where(pvalid[...,None],lm,np.nan).reshape(len(lm),63)
    xyz,bracket=align_masked(t,flat,target,max_gap)
    # Reconstruct on each native frame first; interpolate its bend angles to EMG endpoints.
    q,_=align_masked(t,raw,target,max_gap)
    xyz=xyz.reshape(-1,21,3)
    # Floating arithmetic may produce a few ulps outside the principal angle interval.
    ok=np.isfinite(q); q[ok]=np.clip(q[ok],0,180)
    old_bad=np.any((old>180)|(old<0),axis=1)
    report={'raw_landmark_frames':len(lm),'native_valid_point_counts':pvalid.sum(axis=0).tolist(),
        'target_time_bracket_valid_count':int(bracket.sum()),'raw_recomputed':summary(raw),
        'recorded_angles':summary(old),'recomputed_angles':summary(q),
        'original_out_of_range_rows':int(old_bad.sum()),
        'original_out_of_range_rows_with_all_recomputed_angles':int((old_bad & ok.all(axis=1)).sum()),
        'bone_length_diagnostics':bone_audit(lm,pvalid)}
    return xyz,q,ok,report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',default=os.environ.get('DATA_ROOT')); ap.add_argument('--results-root',default=os.environ.get('RESULTS_ROOT'))
    ap.add_argument('--subject',default='sub-001'); ap.add_argument('--session',default='ses-008'); ap.add_argument('--hand-slot',type=int,choices=(0,1),required=True)
    ap.add_argument('--max-gap',type=float,default=.1)
    ap.add_argument('--laterality',choices=('right','left','unknown'),default='right',help='protocol assumption unless independently confirmed')
    ap.add_argument('--neutral-start',type=float); ap.add_argument('--neutral-end',type=float)
    ap.add_argument('--max-reference-tilt',type=float,default=15.,help='diagnostic proxy gate in degrees; not a validated anatomical threshold')
    args=ap.parse_args()
    if (args.neutral_start is None)!=(args.neutral_end is None): ap.error('supply both neutral bounds or neither')
    if not np.isfinite(args.max_reference_tilt) or not 0<args.max_reference_tilt<=90: ap.error('reference tilt must be in (0,90]')
    if not args.data_root or not args.results_root: ap.error('provide DATA_ROOT and RESULTS_ROOT or explicit arguments')
    if not np.isfinite(args.max_gap) or args.max_gap<=0: ap.error('max-gap must be finite and positive')
    root=Path(args.data_root).resolve(strict=True); out=Path(args.results_root).resolve()
    if out==root or root in out.parents: ap.error('results must be outside raw Data root')
    stem=f'{args.subject}_{args.session}_run-001'; folder=root/args.subject/args.session
    hits=list(folder.glob(f'{args.subject}_{args.session}_task-emg2hand_run-001_*.xdf'))
    if len(hits)!=1: ap.error(f'expected one matching XDF, found {len(hits)}')
    prepared=out/'processed'/f'{stem}_prepared.npz'; meta=prepared.with_suffix('.json')
    output=out/'processed'/f'{stem}_landmark_orientation_slot{args.hand_slot}.npz'; audit=output.with_suffix('.json')
    if output.exists() or audit.exists(): ap.error('candidate output already exists; preserve it or move it before rerunning')
    m=json.loads(meta.read_text(encoding='utf-8')); recorded_path=Path(m['source']).resolve()
    if recorded_path!=hits[0].resolve(): ap.error('prepared source path does not match selected XDF')
    with np.load(prepared,allow_pickle=False) as d:
        target=timecheck(d['time']); all_old=d['angles']; trial=d['trial_id']; gesture=d['gesture']; orientation=d['orientation']
        if all_old.shape!=(len(target),28): ap.error('historical 28-angle schema mismatch')
        old=all_old[:,args.hand_slot*14:(args.hand_slot+1)*14]
    if not np.isfinite(old).any(): ap.error('selected hand slot has no recorded angles')
    from emg2hand.io import load_xdf_streams,align,file_sha256
    prepared_sha256 = file_sha256(prepared)
    source_sha256 = file_sha256(hits[0])
    if m.get('source_sha256', source_sha256) != source_sha256:
        ap.error('prepared recording contents no longer match the selected XDF')
    print('Loading landmark and original angle streams (no EMG samples)...',flush=True)
    streams=load_xdf_streams(hits[0],['StereoHandTracker_Landmarks','StereoHandTracker_Angles'])
    t,lm,info=streams['StereoHandTracker_Landmarks']; qt,qa,_=streams['StereoHandTracker_Angles']
    if lm.shape!=(len(t),126) or qa.shape!=(len(qt),28): ap.error('historical stream dimensions mismatch')
    # Cross-check timestamps and source identity against original preparation.
    aligned,gate=align(qt,np.where(np.isfinite(qa),qa,np.nan),target,.1); a=aligned[:,args.hand_slot*14:(args.hand_slot+1)*14]
    same_mask=np.array_equal(np.isfinite(old),np.isfinite(a))
    if not gate.all() or not same_mask or not np.allclose(old,a,atol=1e-5,rtol=1e-6,equal_nan=True):
        ap.error('original angle alignment differs from prepared file; investigate clock correction before export')
    lm=np.asarray(lm[:,args.hand_slot*63:(args.hand_slot+1)*63],dtype=float).reshape(-1,21,3)
    print('Auditing native landmarks and reconstructing bend angles...',flush=True)
    xyz,q,valid,report=analyze(t,lm,target,old,args.max_gap)
    if not valid.any(): ap.error('no geometrically valid reconstructed targets')
    frames,native_frame_valid=palm_frames(lm)
    palm_R,palm_valid=align_rotations(t,frames,target,args.max_gap)
    roll,tilt,proxy,orientation_audit=relative_orientation(t,frames,palm_R,args.neutral_start,args.neutral_end,args.max_reference_tilt)
    report['palm_orientation']={'native_valid_frames':int(native_frame_valid.sum()),'aligned_valid_windows':int(palm_valid.sum()),
        'frame_convention':'columns: wrist-to-middle-MCP distal axis, orthogonalized pinky-to-index radial axis, cross product normal; expressed in recorded landmark coordinates',
        **orientation_audit}
    report['protocol_prior']={'laterality':args.laterality,'status':'assumed, not independently measured','seated':True,'elbow_flexion_deg_nominal':90,'forearm_direction':'forward approximately horizontal','sleeve_neutral_anchor':'central strip over brachioradialis','neutral_wrist_at_placement':True}
    report.update(schema_revision=REF,hand_slot=args.hand_slot,laterality=args.laterality,angle_names=NAMES,
        source=str(hits[0].resolve()),source_sha256=source_sha256,
        prepared=str(prepared),prepared_sha256=prepared_sha256,
        prepared_time_sha256=hashlib.sha256(target.astype('<f8').tobytes()).hexdigest(),
        neutral_interval_s=[args.neutral_start,args.neutral_end],
        landmark_time_range=[float(t[0]),float(t[-1])],landmark_nominal_rate=float(info['nominal_srate'][0]),
        landmark_median_interval_s=float(np.median(np.diff(t))),max_gap_s=args.max_gap,original_angle_alignment_verified=True,
        policy='Candidate unsigned bend estimates only. Zero-origin points, nonfinite points, degenerate vectors and timestamp gaps masked. 150-degree flags and median bone length ratios are descriptive, not training filters. No anatomical accuracy claim. Laterality is a protocol assumption. Palm roll is not measured forearm twist.')
    report['by_condition']=[]
    for o in np.unique(orientation):
        for g in np.unique(gesture[orientation==o]):
            sel=(orientation==o)&(gesture==g)
            report['by_condition'].append({'orientation':str(o),'gesture':str(g),'windows':int(sel.sum()),'all_recomputed_valid':int(valid[sel].all(axis=1).sum()),'old_any_above_180':int((old[sel]>180).any(axis=1).sum()),'new_any_above_150':int((q[sel]>150).any(axis=1).sum()),'palm_valid':int(palm_valid[sel].sum()),'proxy_valid':int(np.isfinite(proxy[sel]).sum()),'proxy_circular_mean_deg':float(np.degrees(np.arctan2(np.mean(np.sin(np.deg2rad(proxy[sel][np.isfinite(proxy[sel])]))),np.mean(np.cos(np.deg2rad(proxy[sel][np.isfinite(proxy[sel])])))))) if np.isfinite(proxy[sel]).any() else None})
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,time=target,trial_id=trial,gesture=gesture,orientation=orientation,landmarks=xyz,landmark_valid=np.isfinite(xyz).all(axis=-1),bend_angles_deg=q,bend_valid=valid,bend_above_150=q>150,angle_names=np.array(NAMES),palm_rotation_matrix=palm_R,palm_orientation_valid=palm_valid,palm_roll_deg=roll,palm_axis_tilt_deg=tilt,forearm_roll_proxy_deg=proxy,forearm_roll_proxy_valid=np.isfinite(proxy))
    audit.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('raw_landmark_frames','target_time_bracket_valid_count','original_out_of_range_rows','original_out_of_range_rows_with_all_recomputed_angles')},indent=2))
    print('Recomputed valid counts:',valid.sum(axis=0).tolist())
    print('All 14 valid:',int(valid.all(axis=1).sum()),'of',len(target))
    print('Recomputed rows with 10+ bends >150:',report['recomputed_angles']['at_least_10_above_150'])
    print('Palm orientation valid:',int(palm_valid.sum()),'of',len(target))
    print('Orientation calibration:',json.dumps(orientation_audit))
    print('Audit:',audit,'\nCandidates:',output)

if __name__=='__main__': main()
