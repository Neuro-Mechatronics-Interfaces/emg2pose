"""Exploratory direction IK and model-only muscle recruitment; no human force validation."""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial.transform import Rotation
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
import biomechanics_phase as bio
from prepare_ik_targets import local_targets

SESSIONS=('ses-006','ses-007','ses-008')
MODES=('raw','neutral_corrected')
DIGIT_NAMES=('thumb','index','middle','ring','pinky')
CAL_TRIAL='111'
ANGLE_LIMIT=20. # RMS segment angular discrepancy, exploratory
PILOT_STRIDE=8
FULL_STRIDE=4


def directions(points,valid):
    p=np.asarray(points,float);v=np.asarray(valid,bool)&np.isfinite(p).all(-1)
    d=np.diff(p,axis=-2);length=np.linalg.norm(d,axis=-1)
    ok=v[...,1:]&v[...,:-1]&np.isfinite(length)&(length>1e-10)
    u=np.full_like(d,np.nan);np.divide(d,length[...,None],out=u,where=ok[...,None]);return u,ok,length


def rotation_between(a,b):
    """Minimal proper rotation taking unit vector a to b; reject antipodal ambiguity."""
    a=np.asarray(a,float);b=np.asarray(b,float);a=a/np.linalg.norm(a);b=b/np.linalg.norm(b)
    cross=np.cross(a,b);s=np.linalg.norm(cross);c=float(np.clip(a@b,-1,1))
    if c<-.999:raise ValueError('ambiguous antipodal calibration')
    return Rotation.from_rotvec(cross/s*np.arctan2(s,c)).as_matrix() if s>1e-12 else np.eye(3)


def geometry_audit(y,v,ref,cal):
    """Only calibration trial estimates correction; no physical geometry scaling inferred."""
    offsets=np.tile(np.eye(3),(5,3,1,1));ok=np.zeros((5,3),bool);report=[]
    palm=np.linalg.norm(y[cal,9]-y[cal,0],axis=1);palm=palm[np.isfinite(palm)&(palm>1e-10)];palm_median=float(np.median(palm)) if len(palm) else None;ref_palm=float(np.linalg.norm(ref[9]-ref[0]))
    for g in range(5):
        sl=slice(1+4*g,5+4*g);u,m,l=directions(y[:,sl],v[:,sl]);r,_,rl=directions(ref[sl],np.ones(4,bool))
        for j in range(3):
            sel=cal&m[:,j];values=l[m[:,j],j];entry=dict(digit=DIGIT_NAMES[g],segment=j,reference_m=float(rl[j]),observed_source_median=float(np.median(values)) if len(values) else None,calibration_count=int(sel.sum()))
            if sel.sum()>=10:
                mean=np.mean(u[sel,j],axis=0);norm=np.linalg.norm(mean)
                if norm>1e-8:
                    mean/=norm;dev=np.rad2deg(np.arccos(np.clip(u[sel,j]@mean,-1,1)));theta=float(np.rad2deg(np.arccos(np.clip(mean@r[j],-1,1))))
                    entry.update(calibration_median_source_length=float(np.median(l[sel,j])),calibration_direction_offset_deg=theta,calibration_direction_p95_deg=float(np.percentile(dev,95)),observed_to_model_segment_ratio_at_palm_scale=float(np.median(l[sel,j])*ref_palm/palm_median/rl[j]) if palm_median is not None else None)
                    # Reject unstable or very large corrections. Do not choose reflections from test fits.
                    if theta<=60 and np.percentile(dev,95)<=20:
                        offsets[g,j]=rotation_between(mean,r[j]);ok[g,j]=True
            entry['correction_available']=bool(ok[g,j]);report.append(entry)
    return offsets,ok,report


def fit_directions(forward,u,valid,lo,hi,initial,prior=None,threshold=ANGLE_LIMIT):
    u=np.asarray(u,float);valid=np.asarray(valid,bool)&np.isfinite(u).all(-1)
    # Two directions can carry four constraints, but may leave a joint unobservable.
    if valid.sum()<2:return None
    def data(x):
        d,m,_=directions(forward(x),np.ones(4,bool))
        if not m[valid].all():raise ValueError('degenerate model segment')
        return (d[valid]-u[valid]).ravel()
    def residual(x):return np.r_[data(x),.01*(x-prior)] if prior is not None else data(x)
    margin=.01*(hi-lo);x0=np.clip(initial,lo+margin,hi-margin)
    fit=least_squares(residual,x0,bounds=(lo,hi),max_nfev=70,ftol=1e-8,gtol=1e-8,xtol=1e-8)
    # Rank of observation Jacobian, not regularization; test full digit observability.
    j=bio.length_jacobian(data,fit.x,lo,hi);sv=np.linalg.svd(j,compute_uv=False);rank=int((sv>max(1e-7,sv[0]*1e-4)).sum())
    d,_,_=directions(forward(fit.x),np.ones(4,bool));angles=np.rad2deg(np.arccos(np.clip(np.sum(d[valid]*u[valid],axis=1),-1,1)));rmse=float(np.sqrt(np.mean(angles**2)))
    return dict(x=fit.x,rmse_deg=rmse,rank=rank,accepted=bool(fit.success and rank==len(lo) and rmse<=threshold),hits=int(np.sum((fit.x-lo<1e-4)|(hi-fit.x<1e-4))))


def synthetic(h):
    rng=np.random.default_rng(49);errors=[];success=[]
    for _ in range(5):
        for g,ids in enumerate(h.groups):
            q=h.lo[ids]+rng.uniform(.15,.75,4)*(h.hi[ids]-h.lo[ids]);p=h.digit(q,g)
            # Deliberately change all segment lengths and base translation, preserve directions.
            target=np.vstack((np.ones(3)*.2,.2+np.cumsum(np.diff(p,axis=0)*np.array([.6,1.4,.8])[:,None],axis=0)))
            u,v,_=directions(target,np.ones(4,bool));r=fit_directions(lambda x:h.digit(x,g),u,v,h.lo[ids],h.hi[ids],h.base[ids],threshold=.01)
            errors.append(float(np.max(abs(r['x']-q))*180/np.pi));success.append(r['accepted'])
    return dict(passed=bool(all(success) and max(errors)<.1),max_coordinate_error_deg=max(errors),digit_tests=len(errors),note='Noiseless same-model directions with altered segment lengths; not human anatomical validation.')


def load_targets(source):
    with np.load(source,allow_pickle=False) as a:
        y,v=local_targets(a['landmarks'],a['palm_rotation_matrix'],a['landmark_valid'],a['palm_orientation_valid']);t=a['time'].copy();tr=a['trial_id'].astype(str);g=a['gesture'].astype(str);o=a['orientation'].astype(str)
    if np.any(np.diff(t)<=0):raise ValueError('nonmonotonic timestamps')
    return y,v,t,tr,g,o


def fit_rows(h,y,v,t,tr,idx,offsets,correction_ok,mode):
    n=len(idx);q=np.full((n,23),np.nan);p=np.full((n,21,3),np.nan);err=np.full((n,5),np.nan);rank=np.zeros((n,5),int);hits=np.zeros_like(rank);accepted=np.zeros((n,5),bool);eligible=np.zeros_like(accepted);last=[None]*5;lt=[None]*5;prev=None
    for i,k in enumerate(idx):
        if tr[k]!=prev:last=[None]*5;lt=[None]*5;prev=tr[k]
        for g,ids in enumerate(h.groups):
            sl=slice(1+4*g,5+4*g);u,m,_=directions(y[k,sl],v[k,sl]);eligible[i,g]=m.sum()>=2
            if mode=='neutral_corrected':
                m=m&correction_ok[g];u=np.einsum('nij,nj->ni',offsets[g],u)
            prior=last[g] if lt[g] is not None and 0<t[k]-lt[g]<=.25 else None
            r=fit_directions(lambda x:h.digit(x,g),u,m,h.lo[ids],h.hi[ids],h.base[ids] if prior is None else prior,prior)
            if r is None:continue
            err[i,g]=r['rmse_deg'];rank[i,g]=r['rank'];hits[i,g]=r['hits']
            if r['accepted']:
                q[i,ids]=r['x'];p[i,sl]=h.digit(r['x'],g);p[i,0]=h.ref[0];accepted[i,g]=True;last[g]=r['x'];lt[g]=t[k]
        if accepted[i].all():q[i,:3]=h.base[:3]
    return dict(qpos_candidate_rad=q,fitted_model_m=p,digit_accepted=accepted,digit_rmse_deg=err,digit_rank=rank,bound_hits=hits,eligible=eligible)


def fit_summary(a):
    n=len(a['eligible']);eligible=a['eligible'].sum(0);accepted=a['digit_accepted'].sum(0);full=int(a['digit_accepted'].all(1).sum());all_eligible=int(a['eligible'].all(1).sum());rate=np.divide(accepted,eligible,out=np.zeros(5,float),where=eligible>0)
    return dict(frames=n,eligible=eligible.tolist(),accepted=accepted.tolist(),acceptance_given_eligible=rate.tolist(),fully_accepted=full,all_digits_eligible=all_eligible,full_acceptance_given_all_eligible=full/max(1,all_eligible),median_angular_residual_deg=[float(np.nanmedian(x)) if np.isfinite(x).any() else None for x in a['digit_rmse_deg'].T],gate=bool(n>=30 and min(eligible)>=20 and all_eligible>=20 and min(rate)>=.6 and full/all_eligible>=.3))


def recruitment(A,baseline,target,reg=1e-4):
    """Bounded activation inverse with explicit residual; never unique physiological labels."""
    A=np.asarray(A,float);b=np.asarray(target,float)-np.asarray(baseline,float)
    if not np.isfinite(A).all() or not np.isfinite(b).all():raise ValueError('nonfinite torque model')
    scale=max(np.linalg.norm(A,axis=1).max(),1e-9)
    r=lsq_linear(np.vstack([A/scale,np.sqrt(reg)*np.eye(A.shape[1])]),np.r_[b/scale,np.zeros(A.shape[1])],bounds=(0,1),tol=1e-10,max_iter=200)
    res=A@r.x-b
    return r.x,dict(solver_success=bool(r.success),rank=int(np.linalg.matrix_rank(A)),residual_norm_Nm=float(np.linalg.norm(res)),target_increment_norm_Nm=float(np.linalg.norm(b)),relative_residual=float(np.linalg.norm(res)/max(np.linalg.norm(b),1e-8)))


def static_model(h,q,qd):
    m,d,mj=h.m,h.d,h.mj;adr=np.asarray(m.actuator_actadr)
    if not np.all((m.actuator_dyntype==mj.mjtDyn.mjDYN_MUSCLE)&(adr>=0)&(m.actuator_actnum==1)):raise ValueError('unsupported muscle actuation')
    def length(x):d.qpos[:]=x;mj.mj_fwdPosition(m,d);return d.actuator_length.copy()
    J=bio.length_jacobian(length,q,h.lo,h.hi)
    mj.mj_resetData(m,d);d.qpos[:]=q;d.qvel[:]=qd;d.act[adr]=0;d.ctrl[:]=0;mj.mj_forward(m,d);f0=d.actuator_force.copy();tau0=d.qfrc_actuator.copy();d.act[adr]=1;d.ctrl[:]=1;mj.mj_forward(m,d);f1=d.actuator_force.copy();A=J.T*(f1-f0)[None,:]
    if np.max(abs(J.T@f0-tau0))>1e-3 or np.max(abs(tau0+A.sum(1)-d.qfrc_actuator))>1e-3:raise ValueError('actuator torque mapping check failed')
    return A,tau0


def muscle_check(h,out):
    rng=np.random.default_rng(42);q=h.base.copy();q[3:]=h.lo[3:]+.25*(h.hi[3:]-h.lo[3:]);A,b=static_model(h,q,np.zeros(23));a_true=rng.uniform(0,.4,39);target=b+A@a_true;a,report=recruitment(A,b,target,reg=1e-7)
    h.d.act[h.m.actuator_actadr]=a;h.d.ctrl[:]=a;h.mj.mj_forward(h.m,h.d);report['simulator_residual_Nm']=float(np.linalg.norm(h.d.qfrc_actuator-target));report['activation_difference_l2']=float(np.linalg.norm(a-a_true));report['note']='Synthetic static torque recovery, not unique activation recovery or human EMG.'
    np.savez_compressed(out/'synthetic_recruitment.npz',qpos=q,A_Nm=A,baseline_Nm=b,target_Nm=target,activation_true=a_true,activation_estimate=a);bio.write_json(out/'synthetic_recruitment.json',report);return report


def contiguous_runs(idx,t,tr,good):
    ids=np.flatnonzero(good);runs=[]
    for block in np.split(ids,np.flatnonzero((np.diff(ids)!=1)|(np.diff(idx[ids])!=1)|(tr[ids[1:]]!=tr[ids[:-1]])|(np.diff(t[ids])>.03)|(np.diff(t[ids])<.015))+1):
        if len(block)>=11:runs.append(block)
    return runs


def smooth_trajectory(q,dt,method='savgol'):
    """Offline alternatives on a contiguous block; common five-frame edge exclusion.
    Gaussian radius 3 plus two central-difference stencils has support <= 5.
    Positive weights preserve coordinate bounds (up to floating point tolerance).
    """
    q=np.asarray(q,float)
    if len(q)<11 or not np.isfinite(q).all() or not np.isfinite(dt) or dt<=0:raise ValueError('invalid contiguous trajectory')
    if method=='savgol':
        return (savgol_filter(q,11,3,axis=0),savgol_filter(q,11,3,deriv=1,delta=dt,axis=0),savgol_filter(q,11,3,deriv=2,delta=dt,axis=0))
    if method=='bounded_gaussian':
        qs=gaussian_filter1d(q,1.5,axis=0,mode='nearest',truncate=2.)
        qd=np.gradient(qs,dt,axis=0,edge_order=2)
        return qs,qd,np.gradient(qd,dt,axis=0,edge_order=2)
    raise ValueError('unknown smoothing method')


def inverse_recruitment(h,fit,idx,t,tr,out,*,smoothing='savgol'):
    """Full frames only, native 50-Hz contiguous runs; support reaction at fixed wrist."""
    q=fit['qpos_candidate_rad'];good=fit['digit_accepted'].all(1)&np.isfinite(q).all(1);n=len(q)
    tau=np.full((n,23),np.nan);activation=np.full((n,39),np.nan);residual=np.full(n,np.nan);support=np.full((n,3),np.nan);relative=np.full(n,np.nan);feasible=np.zeros(n,bool);q_s=np.full_like(q,np.nan);qd_s=np.full_like(q,np.nan);qdd_s=np.full_like(q,np.nan);eligible=np.zeros(n,bool);reasons={'constraint':0,'out_of_bounds':0,'mapping':0,'solver':0};m,d,mj=h.m,h.d,h.mj
    runs=contiguous_runs(idx,t,tr,good);constraint_types={};contact_pairs={}
    for b in runs:
        dt=float(np.median(np.diff(t[b])))
        if np.max(abs(np.diff(t[b])-dt))>.001:continue
        # Offline symmetric filter; no real-time or physical torque claim.
        qs,qd,qdd=smooth_trajectory(q[b],dt,smoothing)
        for j,i in enumerate(b[5:-5],5):
            if np.any(qs[j]<h.lo-1e-8) or np.any(qs[j]>h.hi+1e-8):reasons['out_of_bounds']+=1;continue
            mj.mj_resetData(m,d);d.qpos[:]=qs[j];d.qvel[:]=qd[j];d.qacc[:]=qdd[j];mj.mj_inverse(m,d)
            if d.nefc or d.ncon:
                reasons['constraint']+=1
                for kind in np.unique(d.efc_type[:d.nefc]):
                    key=str(int(kind));constraint_types[key]=constraint_types.get(key,0)+1
                pairs=set()
                for ci in range(d.ncon):
                    c=d.contact[ci]
                    # Use numerical geometry IDs, valid even for unnamed model geoms.
                    pairs.add(':'.join(map(str,sorted((int(c.geom1),int(c.geom2))))))
                for key in pairs:contact_pairs[key]=contact_pairs.get(key,0)+1
                continue
            target=d.qfrc_inverse.copy()
            try:A,base=static_model(h,qs[j],qd[j]);a,r=recruitment(A[3:],base[3:],target[3:])
            except ValueError:reasons['mapping']+=1;continue
            if not r['solver_success']:reasons['solver']+=1;continue
            h.d.act[m.actuator_actadr]=a;h.d.ctrl[:]=a;mj.mj_forward(m,d);pred=d.qfrc_actuator.copy()
            if np.max(abs(pred-(base+A@a)))>1e-3:reasons['mapping']+=1;continue
            eligible[i]=True;tau[i]=target;activation[i]=a;residual[i]=np.linalg.norm(pred[3:]-target[3:]);relative[i]=r['relative_residual'];feasible[i]=bool(residual[i]<=.05 and relative[i]<=.10);support[i]=target[:3]-pred[:3];q_s[i]=qs[j];qd_s[i]=qd[j];qdd_s[i]=qdd[j]
    np.savez_compressed(out/'inverse_recruitment.npz',source_index=idx,time=t,trial_id=tr,qpos_smoothed=q_s,qvel=qd_s,qacc=qdd_s,torque_required_Nm=tau,activation_candidate=activation,finger_torque_residual_Nm=residual,wrist_support_reaction_Nm=support,solved=eligible,relative_finger_residual=relative,feasible_candidate=feasible)
    return dict(contiguous_runs=len(runs),solved_frames=int(eligible.sum()),feasible_candidate_frames=int(feasible.sum()),median_finger_residual_Nm=float(np.nanmedian(residual)) if eligible.any() else None,rejections=reasons,smoothing=smoothing,constraint_type_frame_counts=constraint_types,contact_geom_pair_frame_counts=contact_pairs,note='Offline model-relative inverse dynamics; fixed wrist supported by hypothetical external reaction. No contact/constraint frames, no gap bridging, no EMG-derived activation. Feasible candidate requires <=0.05 Nm absolute and <=10% relative finger torque residual; exploratory tolerances.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project-root',required=True,type=Path);p.add_argument('--subject',choices=['sub-001'],default='sub-001');p.add_argument('--sessions',nargs='+',choices=SESSIONS,required=True);p.add_argument('--run-id',required=True);args=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_+\-]{1,160}',args.run_id) or len(set(args.sessions))!=len(args.sessions):p.error('invalid run')
    root=args.project_root.resolve(strict=True);out=root/'Results'/'retarget_phase'/args.run_id
    if not out.resolve().is_relative_to(root):p.error('unsafe output')
    out.mkdir(parents=True,exist_ok=False);h=bio.Hand(kinematics_only=True);syn=synthetic(h);bio.write_json(out/'synthetic_direction_ik.json',syn)
    if not syn['passed']:raise RuntimeError('synthetic direction IK failed')
    bio.write_json(out/'mapping_candidate.json',h.metadata());muscle=muscle_check(h,out);results={}
    for session in args.sessions:
        d=out/session;d.mkdir();source=root/'Results'/'processed'/f'{args.subject}_{session}_run-001_landmark_orientation_slot0.npz';y,v,t,tr,g,o=load_targets(source);cal=(tr==CAL_TRIAL)&(g=='hand_open')&(o=='neutral');offsets,cok,geo=geometry_audit(y,v,h.ref,cal);bio.write_json(d/'geometry_audit.json',dict(calibration_trial=CAL_TRIAL,calibration_frames=int(cal.sum()),segments=geo,note='Source lengths unverified; direction correction is a fixed empirical optical-to-model rotation, not physical scaling.'))
        idx=np.concatenate([np.flatnonzero((tr==str(k))&(o=='neutral'))[::PILOT_STRIDE] for k in bio.TRIALS]);r={};fits={}
        for mode in MODES:
            fit=fit_rows(h,y,v,t,tr,idx,offsets,cok,mode);fits[mode]=fit;r[mode]=fit_summary(fit);np.savez_compressed(d/f'pilot_{mode}.npz',source_index=idx,time=t[idx],trial_id=tr[idx],gesture=g[idx],orientation=o[idx],observed_source=y[idx],observed_valid=v[idx],joint_names=np.array(h.joints),**fit)
        # Pre-specified primary raw directions. Correction is exploratory sensitivity, never a test-selected winner.
        primary='raw';r['primary_mode']=primary;r['full_data_status']='blocked by raw pilot coverage gate'
        # Visualize raw observed shape normalized to a fixed model-scale palm length for display only.
        lens=np.linalg.norm(y[cal,9]-y[cal,0],axis=1);lens=lens[np.isfinite(lens)&(lens>1e-10)];s=h.norm/np.median(lens) if len(lens) else np.nan
        if np.isfinite(s):
            for mode in MODES:
                for k in bio.TRIALS:
                    sel=tr[idx]==str(k)
                    if sel.any():bio.animation(d/f'pilot_{mode}_trial_{k}.html',y[idx[sel]]*s,fits[mode]['fitted_model_m'][sel],t[idx[sel]],str(g[idx[sel]][0])+' / '+mode)
        # Both modes expand independently under the same fixed pilot gate.
        r['expanded_modes']={}
        for mode in MODES:
            if not r[mode]['gate']:
                r['expanded_modes'][mode]={'status':'blocked by pilot coverage gate'};continue
            dest=d/mode;dest.mkdir();allidx=np.flatnonzero((tr!=CAL_TRIAL)&(tr!='-1'))[::FULL_STRIDE];fit=fit_rows(h,y,v,t,tr,allidx,offsets,cok,mode);np.savez_compressed(dest/'full_direction_ik.npz',source_index=allidx,time=t[allidx],trial_id=tr[allidx],gesture=g[allidx],orientation=o[allidx],joint_names=np.array(h.joints),**fit)
            report={'status':'candidate at nominal 12.5Hz','full_data':fit_summary(fit)}
            # Native rate pilot only, avoiding differentiation of sparse trajectories.
            native=np.concatenate([np.flatnonzero((tr==str(k))&(o=='neutral')) for k in bio.TRIALS]);f=fit_rows(h,y,v,t,tr,native,offsets,cok,mode);np.savez_compressed(dest/'native_pilot.npz',source_index=native,time=t[native],trial_id=tr[native],**f);report['inverse_recruitment']=inverse_recruitment(h,f,native,t[native],tr[native],dest);r['expanded_modes'][mode]=report
        r['full_data_status']=r['expanded_modes'][primary]['status']
        r['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest();bio.write_json(d/'summary.json',r);results[session]=r;print(session,json.dumps(r),flush=True)
    bio.write_json(out/'summary.json',dict(synthetic=syn,synthetic_recruitment=muscle,sessions=results,note='Exploratory candidate. Separate fixed gates control expansion of both modes; raw is primary; no measured metric scale, no anatomical validation, no EMG-driven simulation.'))

if __name__=='__main__':main()
