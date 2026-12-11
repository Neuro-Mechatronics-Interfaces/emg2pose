"""Exploratory MyoHand kinematic/ mechanical pilot; never an EMG-driven simulation.
Model-relative geometry only, no verified anatomical correspondence or metric human scale.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from prepare_ik_targets import local_targets
from fit_model_landmarks import palm_local

# Explicit candidate mapping to compiled MyoHand joint anchors and fingertip sites.
DIGITS = [
    (['cmc_flexion_r','mp_flexion_r','ip_flexion_r'], 'THtip_r', ['cmc_flexion_r','cmc_abduction_r','mp_flexion_r','ip_flexion_r']),
    *[([f'mcp{i}_flexion_r',f'pm{i}_flexion_r',f'md{i}_flexion_r'],tip,[f'mcp{i}_flexion_r',f'mcp{i}_abduction_r',f'pm{i}_flexion_r',f'md{i}_flexion_r']) for i,tip in zip(range(2,6),['IFtip_r','MFtip_r','RFtip_r','LFtip_r'])]
]
ANCHORS=(0,5,9,17)
PAIRS=[(i,j) for k,i in enumerate(ANCHORS) for j in ANCHORS[k+1:]]
TRIALS=(69,72,96,108,112,114)  # fixed neutral pilot, distinct from scale trial 111


def write_json(path,d):
    with path.open('x',encoding='utf-8') as f: json.dump(d,f,indent=2,allow_nan=False)


def scale_from_palm(y,v,reference):
    """Single positive scale from fixed palm distances; no fit to evaluation frames."""
    y=np.asarray(y,float);v=np.asarray(v,bool)
    if y.ndim!=3 or y.shape[1:]!=(21,3) or v.shape!=y.shape[:2]:raise ValueError('invalid palm data')
    ok=v[:,ANCHORS].all(1)&np.isfinite(y[:,ANCHORS]).all((1,2))
    if ok.sum()<10:raise ValueError('fewer than ten valid calibration palm frames')
    ref=np.array([np.linalg.norm(reference[i]-reference[j]) for i,j in PAIRS]); lengths=np.stack([np.linalg.norm(y[ok,i]-y[ok,j],axis=1) for i,j in PAIRS],axis=1)
    med=np.median(lengths,axis=0)
    if np.any(med<=1e-12) or np.any(ref<=1e-8):raise ValueError('degenerate calibration geometry')
    ratios=ref/med;s=float(np.median(ratios));spread=float(np.max(abs(ratios/s-1)));jitter=float(np.max(np.median(abs(lengths/med-1),axis=0)))
    report=dict(scale_model_m_per_source_unit=s,frames=int(ok.sum()),pairs=PAIRS,pair_scales=ratios.tolist(),max_relative_scale_disagreement=spread,max_median_relative_length_deviation=jitter,accepted=bool(spread<=.35 and jitter<=.15),note='Model-relative similarity scale, not an independently measured metric conversion; model morphology remains unchanged. Thresholds are exploratory.')
    return s,report


def fit_digit(forward,y,valid,lo,hi,initial,normalizer,*,prior=None,reg=0.,threshold=.15):
    """Fit one 4-DoF digit; reject unobservable fits using data Jacobian only."""
    y=np.asarray(y,float);valid=np.asarray(valid,bool)&np.isfinite(y).all(1)
    if valid.sum()<2:return None
    def data_res(x):return ((forward(x)[valid]-y[valid])/normalizer).ravel()
    def residual(x):return np.r_[data_res(x),np.sqrt(reg)*(x-prior)] if prior is not None and reg>0 else data_res(x)
    margin=.01*(hi-lo)
    fit=least_squares(residual,np.clip(initial,lo+margin,hi-margin),bounds=(lo,hi),max_nfev=90,ftol=1e-9,xtol=1e-9,gtol=1e-9)
    # Explicit numerical data Jacobian, excluding temporal regularization.
    cols=[]
    for j in range(len(lo)):
        a=fit.x.copy();b=a.copy();a[j]=min(hi[j],a[j]+1e-5);b[j]=max(lo[j],b[j]-1e-5);cols.append((data_res(a)-data_res(b))/(a[j]-b[j]))
    sv=np.linalg.svd(np.column_stack(cols),compute_uv=False);rank=int((sv>max(1e-7,sv[0]*1e-4)).sum());rmse=float(np.sqrt(np.mean(np.sum((forward(fit.x)[valid]-y[valid])**2,axis=1))))
    return dict(x=fit.x,rmse=rmse,rank=rank,accepted=bool(fit.success and rank==len(lo) and rmse/normalizer<=threshold),bound_hits=int(np.sum((fit.x-lo<1e-4)|(hi-fit.x<1e-4))))


class Hand:
    def __init__(self, *, kinematics_only=False):
        import mujoco as mj, myo_sim
        self.mj=mj;self.m,self.d=myo_sim.load('myohand_r');m=self.m;self.version=myo_sim.__version__
        if self.version!='0.2.5' or (m.nq,m.nv,m.nu,m.neq)!=(23,23,39,0):raise ValueError('unexpected MyoHand model; review candidate mapping')
        def idx(kind,name):
            i=mj.mj_name2id(m,kind,name)
            if i<0:raise ValueError('missing model name '+name)
            return i
        self.jid=lambda n:idx(mj.mjtObj.mjOBJ_JOINT,n);self.sid=lambda n:idx(mj.mjtObj.mjOBJ_SITE,n)
        self.joints=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,j) for j in range(m.njnt)];self.actuators=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_ACTUATOR,j) for j in range(m.nu)]
        if not np.all(m.jnt_type==mj.mjtJoint.mjJNT_HINGE) or not np.all(m.jnt_limited) or not np.array_equal(m.jnt_qposadr,np.arange(m.nq)) or not np.array_equal(m.jnt_dofadr,np.arange(m.nv)):raise ValueError('expected ordered limited hinge coordinates')
        self.lo,self.hi=m.jnt_range.T.copy();self.base=m.qpos0.copy();self.groups=[np.array([self.jid(n) for n in g]) for _,_,g in DIGITS]
        if sorted(np.concatenate(self.groups).tolist())!=list(range(3,23)):raise ValueError('unexpected finger coordinate mapping')
        self.mapping=[('joint_anchor','flexion_r')]+[(kind,name) for joints,tip,_ in DIGITS for kind,name in [('joint_anchor',j) for j in joints]+[('site',tip)]]
        self.ids=[self.jid(n) if k=='joint_anchor' else self.sid(n) for k,n in self.mapping]
        # Only the tested runtime is enabled. Keep IK state separate from dynamics.
        self.kinematics_only=bool(kinematics_only and mj.__version__=="3.17.0")
        self.kin_data=mj.MjData(m) if self.kinematics_only else None
        self.ref=self.points(self.base);self.norm=float(np.linalg.norm(self.ref[9]))
        if self.norm<=1e-6:raise ValueError('invalid reference palm length')
    def points(self,q):
        if self.kinematics_only:
            d=self.kin_data;d.qpos[:]=q;self.mj.mj_kinematics(self.m,d)
        else:
            d=self.d;d.qpos[:]=q;self.mj.mj_fwdPosition(self.m,d)
        x=np.array([d.xanchor[i] if k=='joint_anchor' else d.site_xpos[i] for (k,n),i in zip(self.mapping,self.ids)])
        return palm_local(x)
    def digit(self,q,g):
        base=self.base.copy();base[self.groups[g]]=q;return self.points(base)[1+4*g:5+4*g]
    def metadata(self):
        return dict(model='myohand_r',myo_sim_version=self.version,mujoco_version=self.mj.__version__,joint_names=self.joints,actuator_names=self.actuators,landmarks=[dict(index=i,kind=k,name=n) for i,(k,n) in enumerate(self.mapping)],reference_palm_length_model_m=self.norm,reference_qpos=self.base.tolist(),candidate_only=True,landmark_backend='mj_kinematics' if self.kinematics_only else 'mj_fwdPosition',note='Joint anchors are skeletal proxies for optical surface landmarks. Wrist anchor approximated by flexion joint; fingertips use named sites. Forearm/wrist held at model reference for IK.')


def synthetic_recovery(h):
    rng=np.random.default_rng(42);out=[]
    for _ in range(5):
        q=h.base.copy();q[3:]=h.lo[3:]+rng.uniform(.15,.75,20)*(h.hi[3:]-h.lo[3:]);target=h.points(q)
        for g,ids in enumerate(h.groups):
            sl=slice(1+4*g,5+4*g);r=fit_digit(lambda x:h.digit(x,g),target[sl],np.ones(4,bool),h.lo[ids],h.hi[ids],h.base[ids],h.norm,threshold=1e-5)
            error=float(np.max(abs(r['x']-q[ids]))*180/np.pi);out.append(dict(digit=g,accepted=r['accepted'],max_coordinate_error_deg=error,rmse_model_m=r['rmse'],rank=r['rank']))
    return dict(passed=all(r['accepted'] and r['max_coordinate_error_deg']<.1 for r in out),fits=out,note='Same-model noiseless recoverability, not validation on humans.')


def length_jacobian(length,q,lo,hi,eps=1e-5):
    cols=[]
    for j in range(len(q)):
        a=q.copy();b=q.copy();a[j]=min(hi[j],q[j]+eps);b[j]=max(lo[j],q[j]-eps)
        cols.append((length(a)-length(b))/(a[j]-b[j]))
    return np.column_stack(cols)


def mechanics(h,out):
    m,d,mj=h.m,h.d,h.mj
    def length(q):d.qpos[:]=q;mj.mj_fwdPosition(m,d);return d.actuator_length.copy()
    poses=[h.base.copy()];labels=['reference']
    for fraction in (.25,.5):
        q=h.base.copy();q[3:]=h.lo[3:]+fraction*(h.hi[3:]-h.lo[3:]);poses.append(q);labels.append(f'finger_range_{fraction}')
    for angle in (-45,45):
        q=h.base.copy();q[0]=np.deg2rad(angle);poses.append(q);labels.append(f'forearm_{angle}deg_model')
    for angle in (-30,30):
        q=h.base.copy();q[2]=np.deg2rad(angle);poses.append(q);labels.append(f'wrist_{angle}deg_model')
    lengths=[];arms=[];checks=[];forces=[];torques=[];activation_forces=[]
    # Static force sampling at known activation states for native muscle actuators only.
    muscle=np.asarray(m.actuator_dyntype)==mj.mjtDyn.mjDYN_MUSCLE
    adr=np.asarray(m.actuator_actadr);actnum=np.asarray(m.actuator_actnum)
    static_supported=bool(np.all(muscle & (adr>=0) & (actnum==1)))
    levels=(0.,.25,1.)
    for q in poses:
        lengths.append(length(q));j=length_jacobian(length,q,h.lo,h.hi);j2=length_jacobian(length,q,h.lo,h.hi,eps=2e-5);arms.append(-j.T)
        mj.mj_resetData(m,d);d.qpos[:]=q;d.ctrl[:]=0;mj.mj_forward(m,d);f=d.actuator_force.copy();tau=d.qfrc_actuator.copy();forces.append(f);torques.append(tau)
        if static_supported:
            fs=[]
            for a in levels:
                d.act[adr]=a;d.ctrl[:]=a;mj.mj_forward(m,d);fs.append(d.actuator_force.copy())
            activation_forces.append(fs)
        checks.append(dict(max_derivative_disagreement=float(np.max(abs(j-j2))),max_generalized_force_residual=float(np.max(abs(j.T@f-tau)))))
    np.savez_compressed(out/'mechanics.npz',qpos=np.array(poses),pose_names=np.array(labels),joint_names=np.array(h.joints),actuator_names=np.array(h.actuators),actuator_length_m=np.array(lengths),negative_length_jacobian_m_per_rad=np.array(arms),zero_ctrl_actuator_force_N=np.array(forces),zero_ctrl_generalized_actuator_force_Nm=np.array(torques),static_activation_levels=np.array(levels),static_activation_forces_N=np.array(activation_forces))
    write_json(out/'mechanics.json',dict(poses=labels,checks=checks,static_activation_sampling_supported=static_supported,note='Negative actuator length gradient is a candidate tension moment arm; MuJoCo signed actuator force uses positive length Jacobian. At bounds differences are one-sided. Static activation samples at fixed q and zero velocity characterize modeled actuator force over sampled lengths only, not isolated intrinsic force-length curves. No human force validation.'))


def actuation(h,out):
    m,d,mj=h.m,h.d,h.mj;names=['zero_control','FDS2_r','EDC2_r','FPL_r','EPL_r'];base=h.base.copy();base[3:]=h.lo[3:]+.25*(h.hi[3:]-h.lo[3:]);steps=int(np.ceil(.20/m.opt.timestep));traces=[];reports=[]
    if steps<1 or steps>50000:raise ValueError('unexpected model timestep')
    for name in names:
        mj.mj_resetData(m,d);d.qpos[:]=base;d.ctrl[:]=0
        if name!='zero_control':
            i=h.actuators.index(name)
            if not m.actuator_ctrllimited[i] or not m.actuator_ctrlrange[i,0]<=.25<=m.actuator_ctrlrange[i,1]:raise ValueError('unexpected control range')
            d.ctrl[i]=.25
        mj.mj_forward(m,d);q=[d.qpos.copy()];t=[float(d.time)];forces=[d.actuator_force.copy()]
        for _ in range(steps):
            mj.mj_step(m,d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or d.time<=t[-1]:break
            q.append(d.qpos.copy());t.append(float(d.time));forces.append(d.actuator_force.copy())
        warning_count=int(sum(int(w.number) for w in d.warning));q=np.array(q);traces.append((t,q,forces));reports.append(dict(control=name,steps_completed=len(q)-1,warning_count=warning_count,max_joint_limit_violation_deg=float(np.rad2deg(np.max(np.maximum(np.maximum(h.lo-q,q-h.hi),0)))),completed=bool(len(q)==steps+1 and warning_count==0)))
    for i,(t,q,f) in enumerate(traces):np.savez_compressed(out/f'actuation_{names[i]}.npz',time=np.array(t),qpos=q,actuator_force=np.array(f),joint_names=np.array(h.joints),actuator_names=np.array(h.actuators))
    write_json(out/'actuation.json',dict(timestep_s=float(m.opt.timestep),control=.25,conditions=reports,note='Open-loop simulation from identical interior reference, zero-control comparison, no human EMG or wrist lock during dynamics. Step force is the solver value at the preceding integration state, not a time-aligned post-step measurement. Soft joint limits/contact may allow excursions; warnings and violations recorded.'))


def human_pilot(h,source,out):
    with np.load(source,allow_pickle=False) as a:
        y,v=local_targets(a['landmarks'],a['palm_rotation_matrix'],a['landmark_valid'],a['palm_orientation_valid']);t=a['time'];tr=a['trial_id'].astype(str);g=a['gesture'].astype(str);o=a['orientation'].astype(str)
    cal=(tr=='111')&(g=='hand_open')&(o=='neutral');s,report=scale_from_palm(y[cal],v[cal],h.ref);report['calibration_trial']='111';write_json(out/'scale_candidate.json',report)
    if not report['accepted']:return dict(status='scale rejected',scale=report)
    idx=np.concatenate([np.flatnonzero((tr==str(k))&(o=='neutral'))[::8] for k in TRIALS]);
    if not len(idx):raise ValueError('no neutral pilot trial rows')
    target=y[idx]*s;valid=v[idx];q=np.full((len(idx),23),np.nan);pred=np.full_like(target,np.nan);accepted=np.zeros((len(idx),5),bool);err=np.full((len(idx),5),np.nan);rank=np.zeros((len(idx),5),int);hits=np.zeros((len(idx),5),int)
    last=[None]*5;last_t=[None]*5;last_trial=None
    for i,k in enumerate(idx):
        if tr[k]!=last_trial:last=[None]*5;last_t=[None]*5;last_trial=tr[k]
        for digit,ids in enumerate(h.groups):
            sl=slice(1+4*digit,5+4*digit);prior=last[digit] if last_t[digit] is not None and 0<t[k]-last_t[digit]<=.25 else None
            r=fit_digit(lambda x:h.digit(x,digit),target[i,sl],valid[i,sl],h.lo[ids],h.hi[ids],h.base[ids] if prior is None else prior,h.norm,prior=prior,reg=1e-4)
            if r is None:continue
            err[i,digit]=r['rmse'];rank[i,digit]=r['rank'];hits[i,digit]=r['bound_hits']
            if r['accepted']:
                accepted[i,digit]=True;q[i,ids]=r['x'];pred[i,sl]=h.digit(r['x'],digit);last[digit]=r['x'];last_t[digit]=t[k];pred[i,0]=h.ref[0]
        if accepted[i].all():q[i,:3]=h.base[:3]
    np.savez_compressed(out/'human_ik_candidate.npz',time=t[idx],trial_id=tr[idx],gesture=g[idx],orientation=o[idx],source_index=idx,observed_model_scale=target,observed_valid=valid,fitted_model_m=pred,qpos_candidate_rad=q,digit_accepted=accepted,digit_rmse_model_m=err,digit_rank=rank,bound_hits=hits,joint_names=np.array(h.joints),scale=np.array(s))
    for trial in TRIALS:
        sel=tr[idx]==str(trial)
        if sel.any():animation(out/f'trial_{trial}.html',target[sel],pred[sel],t[idx][sel],g[idx][sel][0])
    return dict(status='candidate exported',frames=len(idx),digit_accepted_counts=accepted.sum(0).tolist(),fully_accepted_frames=int(accepted.all(1).sum()),by_trial=[dict(trial=int(k),frames=int((tr[idx]==str(k)).sum()),accepted_per_digit=accepted[tr[idx]==str(k)].sum(0).tolist()) for k in TRIALS],note='Only accepted per-digit coordinates exported, three wrist/forearm coordinates fixed only for fully accepted frames. Fitted data are model-relative, not metric human ground truth. Failed or missing digits not imputed; not EMG predictions.')


def animation(path,observed,fitted,t,gesture):
    import plotly.graph_objects as go
    def trace(x,name):
        p=[]
        for start in (1,5,9,13,17):p.extend([x[0],*x[start:start+4],np.full(3,np.nan)])
        p=np.array(p);return go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines+markers',name=name,connectgaps=False)
    frames=[go.Frame(name=str(i),data=[trace(a,'Observed (model scale)'),trace(b,'Fitted candidate')]) for i,(a,b) in enumerate(zip(observed,fitted))]
    fig=go.Figure(data=frames[0].data,frames=frames);allp=np.concatenate((observed,fitted)).reshape(-1,3);finite=allp[np.isfinite(allp).all(1)];center=np.median(finite,axis=0) if len(finite) else np.zeros(3);half=max(.05,float(np.max(abs(finite-center))) if len(finite) else .05)*1.05
    scene={axis+'axis':dict(range=[center[j]-half,center[j]+half],title=axis+' (model m)') for j,axis in enumerate('xyz')};scene['aspectmode']='cube'
    fig.update_layout(title=f'{gesture}: exploratory palm-local IK (not validated)',scene=scene,updatemenus=[dict(type='buttons',buttons=[dict(label='Play',method='animate',args=[None,{'frame':{'duration':160,'redraw':True},'fromcurrent':True}]),dict(label='Pause',method='animate',args=[[None],{'mode':'immediate','frame':{'duration':0}}])])],sliders=[dict(steps=[dict(label=f'{tt-t[0]:.2f}s',method='animate',args=[[str(i)],{'mode':'immediate','frame':{'duration':0,'redraw':True}}]) for i,tt in enumerate(t)])])
    fig.write_html(str(path),include_plotlyjs=True,auto_open=False)


def mapping_view(path,h):
    import plotly.graph_objects as go
    x=h.ref
    fig=go.Figure()
    for start in (1,5,9,13,17):
        pts=x[[0,*range(start,start+4)]];fig.add_scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode='lines',showlegend=False)
    fig.add_scatter3d(x=x[:,0],y=x[:,1],z=x[:,2],mode='markers+text',text=[str(i) for i in range(21)],hovertext=[f'{i}: {k} {n}' for i,(k,n) in enumerate(h.mapping)],hoverinfo='text',textposition='top center',name='Candidate landmarks')
    fig.update_layout(title='MyoHand reference: candidate landmarks, not verified optical locations',scene=dict(aspectmode='data',xaxis_title='Distal (m)',yaxis_title='Radial (m)',zaxis_title='Cross product (m)'))
    fig.write_html(str(path),include_plotlyjs=True,auto_open=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project-root',required=True,type=Path);p.add_argument('--subject',choices=['sub-001'],default='sub-001');p.add_argument('--session',choices=['ses-007'],default='ses-007');p.add_argument('--run-id',required=True);a=p.parse_args()
    import re
    if not re.fullmatch(r'[a-zA-Z0-9_+\-]{1,160}',a.run_id):p.error('unsafe run ID')
    root=a.project_root.resolve(strict=True);out=root/'Results'/'biomechanics_phase'/a.run_id
    if not out.resolve().is_relative_to(root):p.error('unsafe output directory')
    out.mkdir(parents=True,exist_ok=False);source=root/'Results'/'processed'/f'{a.subject}_{a.session}_run-001_landmark_orientation_slot0.npz';h=Hand();write_json(out/'mapping_candidate.json',h.metadata());np.savez_compressed(out/'reference_landmarks.npz',xyz_model_m=h.ref)
    mapping_view(out/'mapping_view.html',h)
    syn=synthetic_recovery(h);write_json(out/'synthetic_ik.json',syn);mechanics(h,out);actuation(h,out)
    result=dict(synthetic_ik_passed=syn['passed'],source=str(source),human_ik=dict(status='blocked by synthetic IK'))
    if syn['passed']:
        result['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
        try:result['human_ik']=human_pilot(h,source,out)
        except ValueError as e:result['human_ik']=dict(status='rejected',reason=str(e))
    write_json(out/'summary.json',result);print(json.dumps(result,indent=2),flush=True)
    if not syn['passed']:raise RuntimeError('synthetic IK failed; human fitting not attempted')

if __name__=='__main__':main()
