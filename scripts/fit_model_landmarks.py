"""Experimental bounded landmark IK, only with independently annotated model points.
No automatic correspondence; no tendon-path-to-belly inference. Runtime requires MyoSim/MuJoCo.
Fits palm-relative finger pose, not wrist or forearm orientation. Results are candidate model coordinates.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

def palm_local(x):
    x=np.asarray(x,float);u=x[9]-x[0];v=x[5]-x[17];n=np.linalg.norm(u)
    if not np.isfinite(n) or n<1e-8:raise ValueError('degenerate model palm')
    u=u/n;v=v-u*(u@v);n=np.linalg.norm(v)
    if not np.isfinite(n) or n<1e-8:raise ValueError('degenerate model radial direction')
    v=v/n;r=np.stack((u,v,np.cross(u,v)),axis=1);return (x-x[0])@r

def fit_frame(forward,target,valid,x0,lo,hi,*,tolerance,eq_tolerance,eq_weight=10.,max_nfev=100):
    valid=np.asarray(valid,bool)&np.isfinite(target).all(axis=1)
    if valid.sum()<8: return None
    def residual(x):
        pts,eq=forward(x);err=(pts[valid]-target[valid]).ravel();return np.r_[err,eq_weight*eq]
    fit=least_squares(residual,x0,bounds=(lo,hi),max_nfev=max_nfev,diff_step=1e-4)
    pts,eq=forward(fit.x);rmse=float(np.sqrt(np.mean(np.sum((pts[valid]-target[valid])**2,axis=1))));eqmax=float(np.max(abs(eq),initial=0));sing=np.linalg.svd(fit.jac[:valid.sum()*3],compute_uv=False);rank=int(np.sum(sing>max(1e-8,sing[0]*1e-4))) if len(sing) else 0
    return dict(x=fit.x,rmse=rmse,eqmax=eqmax,rank=rank,success=bool(fit.success and rmse<=tolerance and eqmax<=eq_tolerance and rank==len(x0)))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--targets',required=True,type=Path);a.add_argument('--mapping',required=True,type=Path);a.add_argument('--output',required=True,type=Path);a.add_argument('--trial',required=True);a.add_argument('--stride',type=int,default=2);args=a.parse_args()
    if args.stride<1 or args.output.suffix!='.npz' or args.output.exists() or args.output.with_suffix('.json').exists():a.error('invalid stride or output exists')
    cfg=json.loads(args.mapping.read_text());
    if cfg.get('verified') is not True or not cfg.get('provenance') or cfg.get('laterality') not in ('right','left'):a.error('verified model annotations and laterality required')
    import mujoco as mj,myo_sim
    m,d=myo_sim.load(cfg['model']);
    if cfg.get('myo_sim_version')!=myo_sim.__version__:a.error('model version mismatch')
    base=np.asarray(cfg['fixed_reference_qpos'],float)
    if base.shape!=(m.nq,) or not np.isfinite(base).all():a.error('explicit full reference qpos required')
    annotations=cfg['landmarks'];ids=[int(p['index']) for p in annotations]
    if set(ids)!=set(range(21)) or len(ids)!=21:a.error('all 21 model landmark annotations required')
    body=np.zeros(21,int);local=np.zeros((21,3))
    for p in annotations:
        i=int(p['index']);bid=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,p['body']);xyz=np.asarray(p['local_xyz_m'],float)
        if bid<0 or xyz.shape!=(3,) or not np.isfinite(xyz).all():a.error('bad landmark annotation')
        body[i]=bid;local[i]=xyz
    joints=cfg['fit_joints'];adr=[];bounds=[]
    if not joints or len(set(joints))!=len(joints):a.error('explicit unique fitted joints required')
    for name in joints:
        j=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,name)
        if j<0 or m.jnt_type[j]!=mj.mjtJoint.mjJNT_HINGE or not m.jnt_limited[j]:a.error('only bounded hinge joints supported')
        adr.append(int(m.jnt_qposadr[j]));bounds.append(m.jnt_range[j].copy())
    adr=np.array(adr);lo,hi=np.array(bounds).T
    if np.any(base[adr]<lo)|np.any(base[adr]>hi):a.error('reference qpos outside bounds')
    for j in range(m.njnt):
        i=m.jnt_qposadr[j];typ=m.jnt_type[j]
        if typ in (mj.mjtJoint.mjJNT_FREE,mj.mjtJoint.mjJNT_BALL):
            k=i+(3 if typ==mj.mjtJoint.mjJNT_FREE else 0)
            if not np.isclose(np.linalg.norm(base[k:k+4]),1,atol=1e-6):a.error('non-unit fixed reference quaternion')
        elif m.jnt_limited[j] and not m.jnt_range[j,0]<=base[i]<=m.jnt_range[j,1]:a.error('fixed reference outside joint limits')
    def forward(x):
        d.qpos[:]=base;d.qpos[adr]=x;mj.mj_fwdPosition(m,d);xyz=d.xpos[body]+np.einsum('nij,nj->ni',d.xmat[body].reshape(-1,3,3),local);eq=d.efc_pos[:d.nefc][d.efc_type[:d.nefc]==mj.mjtConstraint.mjCNSTR_EQUALITY].copy();return palm_local(xyz),eq
    tol=float(cfg['max_landmark_rmse_m']);eqtol=float(cfg['max_equality_residual']);
    if not np.isfinite([tol,eqtol]).all() or min(tol,eqtol)<=0:a.error('explicit positive tolerances required')
    with np.load(args.targets,allow_pickle=False) as data:
        if str(data['units'])!='m':a.error('targets must have independently verified metric scale')
        ix=np.flatnonzero(data['trial_id'].astype(str)==args.trial)[::args.stride];t=data['time'][ix];y=data['landmarks_palm'][ix];v=data['landmark_valid'][ix]
    if not len(ix):a.error('unknown trial')
    q=np.full((len(ix),m.nq),np.nan);err=np.full(len(ix),np.nan);eq=np.full(len(ix),np.nan);rank=np.zeros(len(ix),int);accepted=np.zeros(len(ix),bool)
    for i in range(len(ix)):
        r=fit_frame(forward,y[i],v[i],base[adr],lo,hi,tolerance=tol,eq_tolerance=eqtol)
        if r is None:continue
        err[i]=r['rmse'];eq[i]=r['eqmax'];rank[i]=r['rank'];accepted[i]=r['success']
        if accepted[i]:q[i]=base;q[i,adr]=r['x']
    np.savez_compressed(args.output,time=t,qpos=q,valid=accepted,landmark_rmse_m=err,equality_residual_max=eq,local_jacobian_rank=rank,fit_joint_names=np.array(joints))
    report=dict(model=cfg['model'],myo_sim_version=myo_sim.__version__,mujoco_version=mj.__version__,mapping=str(args.mapping),targets=str(args.targets),trial=args.trial,frames=len(ix),accepted=int(accepted.sum()),note='Candidate bounded kinematic fit only. Equality residual penalty and rejection are not an exact constrained solver. Local rank is not global identifiability; wrist and forearm fixed. No independent accuracy validation.')
    args.output.with_suffix('.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':main()
