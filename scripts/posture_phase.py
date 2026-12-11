"""E09-E11 exploratory pooled neural decoding, causal IMU features and candidate wrist geometry.
No ground-truth palm data as decoder input. No confirmed anatomical calibration inferred.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
from benchmark_human_extended import load_session
from benchmark_temporal_mlp import run as mlp_run
from research_phase import IMUS, quat_normalize, write_json, sha, quant, paired_metrics
from emg2hand.io import load_xdf_streams, check_time, align


def causal_quat(t,q,target,max_age=.1):
    """Latest sample at or before target; never bridge invalid/latest samples."""
    t=check_time(t);target=check_time(target);q,valid,_=quat_normalize(q)
    j=np.searchsorted(t,target,side='right')-1;k=np.clip(j,0,len(t)-1)
    age=target-t[k];ok=(j>=0)&(age<=max_age)&valid[k]
    out=np.full((len(target),4),np.nan);out[ok]=q[k[ok]]
    return out,ok,np.where(ok,age,np.nan)


def quat_features(q,valid):
    """Ten unique entries of qq^T plus availability. No component-order assumption."""
    q=np.asarray(q,float);valid=np.asarray(valid,bool)&np.isfinite(q).all(axis=1)
    clean=np.where(valid[:,None],q,0.);i,j=np.triu_indices(4)
    return np.column_stack((clean[:,i]*clean[:,j],valid.astype(float)))


def mean_q(q):
    # Projective quaternion mean, sign arbitrary, not a component-order assumption.
    _,v=np.linalg.eigh(q.T@q);return v[:,-1]


def fit_roll(q,valid,trial,gesture,orientation):
    """Fit a great-circle proxy from one hand_open trial per nominal posture.
    All selected calibration trials are explicitly identified; not zero-shot.
    """
    qs={};cal={};spread={}
    for o in ('pronated','neutral','supinated'):
        ids=np.unique(trial[(gesture=='hand_open')&(orientation==o)])
        if not len(ids):raise ValueError('no hand_open calibration trial '+o)
        # deterministic first chronological trial; no target-based selection
        tid=min(ids,key=lambda k:np.flatnonzero(trial==k)[0]);m=(trial==tid)&valid
        if m.sum()<20:raise ValueError('insufficient IMU calibration samples '+o)
        a=q[m];ref=mean_q(a);qs[o]=ref;cal[o]=str(tid)
        spread[o]=float(np.percentile(2*np.degrees(np.arccos(np.clip(abs(a@ref),0,1))),95))
    if max(spread.values())>15:raise ValueError('unstable calibration trial')
    zero=qs['neutral'];anchors=np.stack([qs['pronated'],qs['supinated']]);anchors*=np.where(anchors@zero<0,-1.,1.)[:,None]
    tangent=anchors-(anchors@zero)[:,None]*zero
    _,_,vt=np.linalg.svd(tangent,full_matrices=False);axis=vt[0]
    if tangent[1]@axis<0:axis=-axis
    roll,res=project_roll(q,valid,zero,axis)
    med={o:float(np.nanmedian(roll[trial==tid])) for o,tid in cal.items()}
    residual={o:float(np.nanpercentile(res[trial==tid],95)) for o,tid in cal.items()}
    if not (med['pronated'] < -15 and med['supinated'] > 15 and abs(med['neutral'])<10 and max(residual.values())<=15):raise ValueError('calibration anchors fail signed separation or off-plane check')
    return zero,axis,dict(calibration_trials=cal,anchor_spread_p95_deg=spread,anchor_roll_median_deg=med,anchor_offplane_p95_deg=residual)


def project_roll(q,valid,zero,axis):
    roll=np.full(len(q),np.nan);res=roll.copy();a=q[valid]@zero;b=q[valid]@axis;n=np.hypot(a,b)
    rr=(2*np.degrees(np.arctan2(b,a))+180)%360-180
    roll[valid]=np.where(n>1e-8,rr,np.nan);res[valid]=2*np.degrees(np.arccos(np.clip(n,0,1)))
    return roll,res


def wrist_proxy(roll,roll_valid,palm,palm_valid,trial,cal):
    """Approximate camera-frame forearm from neutral palm and axial roll.
    Only valid under stationary forearm axis and straight calibration wrist.
    Returns relative rotation matrices, NOT clinically validated joint angles.
    """
    refmask=(trial==cal['neutral'])&palm_valid&roll_valid
    if refmask.sum()<20:raise ValueError('insufficient neutral palm samples')
    r0=Rotation.from_matrix(palm[refmask]).mean();spread=np.percentile((r0.inv()*Rotation.from_matrix(palm[refmask])).magnitude()*180/np.pi,95)
    if spread>15:raise ValueError('unstable neutral palm reference')
    # use camera relative roll of anchor palms to establish sign, not decoder features
    med={};tilt={}
    for o in ('pronated','supinated'):
        m=(trial==cal[o])&palm_valid&roll_valid
        if m.sum()<20:raise ValueError('insufficient palm anchor samples')
        a=(r0.inv()*Rotation.from_matrix(palm[m])).as_matrix()
        med[o]=float(np.median(np.degrees(np.arctan2(a[:,2,1],a[:,1,1]))))
        tilt[o]=float(np.percentile(np.degrees(np.arccos(np.clip(a[:,0,0],-1,1))),95))
    if abs(med['pronated'])<15 or abs(med['supinated'])<15 or med['pronated']*med['supinated']>=0 or max(tilt.values())>20:raise ValueError('camera anchors inconsistent with fixed-axis model')
    sign=1 if med['supinated']>0 else -1
    discrepancy={o:float(abs(med[o]-sign*np.median(roll[(trial==cal[o])&palm_valid&roll_valid]))) for o in med}
    if max(discrepancy.values())>25:raise ValueError('IMU/palm anchor roll magnitudes disagree by more than 25 degrees')
    m=roll_valid&palm_valid;relative=np.full_like(palm,np.nan);angles=np.full((len(palm),2),np.nan)
    if not m.any():raise ValueError('no valid synchronized wrist samples')
    f=r0*Rotation.from_euler('x',(sign*roll[m])[:,None],degrees=True)
    rel=(f.inv()*Rotation.from_matrix(palm[m])).as_matrix();relative[m]=rel
    # Distal-axis geometric tilt: not Euler joint coordinates or validated anatomical signs.
    x,y,z=rel[:,0,0],rel[:,1,0],rel[:,2,0]
    angles[m]=np.degrees(np.column_stack((np.arctan2(-z,np.hypot(x,y)),np.arctan2(y,x))))
    return relative,angles,m,dict(camera_roll_sign=sign,neutral_palm_spread_p95_deg=float(spread),camera_anchor_roll_median_deg=med,camera_anchor_axis_tilt_p95_deg=tilt,camera_imu_anchor_discrepancy_deg=discrepancy)


def run_models(d,variants,epochs,device):
    names=[];pred={};folds=None
    with threadpool_limits(limits=2):
        for name,h in variants:
            r,p=mlp_run(dict(d,h=h),epochs=epochs,device=device)
            if folds is not None and folds!=r['folds']:raise ValueError('fold mismatch')
            folds=r['folds'];names.extend([name+'_ridge',name+'_mlp'])
            for k,v in p.items():pred.setdefault(k,[]).append(v)
    pred={k:np.concatenate(v,axis=-1) for k,v in pred.items()}
    return dict(settings=r['settings'],folds=folds,models=names,summary={k:paired_metrics(d,p,names) for k,p in pred.items()}),pred


def save_benchmark(out,d,r,p):
    write_json(out.with_suffix('.json'),r)
    np.savez_compressed(out.with_suffix('.npz'),time=d['t'],trial_id=d['trial'],session=d['session'],gesture=d['gesture'],orientation=d['orientation'],source_index=d['idx'],target_deg=d['y'],target_valid=d['v'],angle_names=d['names'],models=np.array(r['models']),**{k+'_predictions_deg':v for k,v in p.items()})


def pooled_variants(d):
    h=d['h'];yield 'log',np.log1p(h)
    n=len(h);c=d['x'].shape[1];z=h.reshape(n,-1,c)
    # Per-window channel pattern + total amplitude preserves force-sensitive magnitude.
    norm=np.linalg.norm(z,axis=2,keepdims=True);unit=np.divide(z,norm,out=np.zeros_like(z),where=norm>1e-12)
    yield 'pattern_amplitude',np.column_stack((unit.reshape(n,-1),np.log1p(norm[:,:,0])))


def get_streams(root,subject,s,t,old,prep):
    stem=f'{subject}_{s}';hits=list((root/'Data'/subject/s).glob(f'{stem}_task-emg2hand_run-001_*.xdf'))
    if len(hits)!=1:raise ValueError('expected one XDF')
    meta=json.loads(prep.with_suffix('.json').read_text(encoding='utf-8'))
    if Path(meta['source']).resolve()!=hits[0].resolve():raise ValueError('XDF source mismatch')
    import pyxdf
    found={m['name'] for m in pyxdf.resolve_streams(str(hits[0]))};selected=[n for n in IMUS if n in found]
    streams=load_xdf_streams(hits[0],selected+['StereoHandTracker_Angles'])
    at,aq,_=streams.pop('StereoHandTracker_Angles');obs,gate=align(at,np.where(np.isfinite(aq),aq,np.nan),t,.1)
    if not gate.all() or not np.allclose(obs,old,atol=1e-5,rtol=1e-6,equal_nan=True):raise ValueError('angle alignment mismatch')
    return streams


def pose_report(sub,t,trial,g,o,palm,pv,q,ok,age=None):
    report=dict(status='candidate only',assumptions='IMU1 provisionally radius-mounted; fixed forearm axis; hand_open calibration wrist assumed straight; nominal orientation used only to set sign; no independent calibration.',coverage=float(ok.mean()))
    roll=np.full(len(t),np.nan);res=roll.copy();rv=np.zeros(len(t),bool);rel=np.full_like(palm,np.nan);angles=np.full((len(t),2),np.nan);wv=rv.copy();calmask=rv.copy()
    try:
        zero,axis,c=fit_roll(q,ok,trial,g,o);report.update(c);roll,res=project_roll(q,ok,zero,axis);rv=ok&np.isfinite(roll)&(res<=15);calmask=np.isin(trial,list(c['calibration_trials'].values()));report['roll_status']='candidate available'
        try:
            rel,angles,wv,info=wrist_proxy(roll,rv,palm,pv,trial,c['calibration_trials']);report.update(info);report['wrist_status']='candidate available'
        except ValueError as e:report['wrist_status']=str(e)
    except ValueError as e:report['roll_status']=str(e);report['wrist_status']='not evaluated'
    report['by_trial']=[dict(trial=str(tid),gesture=str(g[trmask][0]),orientation=str(o[trmask][0]),roll_coverage=float(rv[trmask].mean()),wrist_coverage=float(wv[trmask].mean()),roll_deg=quant(roll[trmask&rv]),wrist_pitch_proxy_deg=quant(angles[trmask&wv,0]),wrist_yaw_proxy_deg=quant(angles[trmask&wv,1])) for tid in np.unique(trial) if (trmask:=trial==tid).any()];report['roll_coverage']=float(rv.mean());report['wrist_coverage']=float(wv.mean());report['calibration_windows']=int(calmask.sum());report['roll_by_orientation']={str(k):quant(roll[(o==k)&rv&~calmask]) for k in np.unique(o)}
    report['note']='Diagnostic reconstruction only; unverified stream identity, sensor convention and anatomical frames. Calibration trials not independent test data. Camera model cannot capture proximal arm motion. No pose features derived from these palm data are used for EMG decoding.'
    write_json(sub/'pose_candidate.json',report)
    np.savez_compressed(sub/'pose_candidate.npz',time=t,trial_id=trial,gesture=g,orientation=o,roll_proxy_deg=np.where(rv,roll,np.nan),offplane_deg=res,roll_valid=rv,wrist_relative_rotation=rel,wrist_distal_tilt_deg=angles,wrist_tilt_names=np.array(['pitch_about_radial_proxy','yaw_about_normal_proxy']),wrist_valid=wv,calibration_trial=calmask,imu_available=ok,imu_age_s=np.full(len(t),np.nan) if age is None else age)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project-root',required=True,type=Path);p.add_argument('--subject',default='sub-001');p.add_argument('--sessions',nargs='+',default=['ses-006','ses-007','ses-008']);p.add_argument('--run-id',required=True);p.add_argument('--epochs',type=int,default=30);p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto');p.add_argument('--skip-imu',action='store_true');a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_+.-]{1,180}',a.run_id) or a.run_id in ('.','..') or not re.fullmatch(r'sub-\d{3}',a.subject) or any(not re.fullmatch(r'ses-\d{3}',s) for s in a.sessions) or len(set(a.sessions))!=len(a.sessions):p.error('invalid identifiers')
    root=a.project_root.resolve(strict=True);results=root/'Results';cfg=results/'configs'/'channel_confirmation.local.json';confirmation=json.loads(cfg.read_text(encoding='utf-8'));config_hash=sha(cfg)
    if confirmation.get('subject')!=a.subject or set(confirmation.get('sessions',[]))!=set(a.sessions) or confirmation.get('same_recorded_channel_identities_and_order') is not True or not confirmation.get('evidence'):p.error('channel assumption must match requested sessions')
    out=results/'posture_phase'/a.run_id;out.mkdir(parents=True,exist_ok=False);summary={};rows=[]
    for s in a.sessions:
        print('SESSION',s,flush=True);sub=out/s;sub.mkdir();stem=f'{a.subject}_{s}_run-001';prep=results/'processed'/f'{stem}_prepared.npz';lm=results/'processed'/f'{stem}_landmark_orientation_slot0.npz';d=load_session(results,a.subject,s,0,5);d['h']=d['h'].astype(np.float32);d['x']=d['x'].astype(np.float32);rows.append(d);r=dict(input_sha256={prep.name:sha(prep),lm.name:sha(lm)})
        if not a.skip_imu:
            with np.load(prep,allow_pickle=False) as x,np.load(lm,allow_pickle=False) as l:
                t,tr,g,o=[x[k] for k in ('time','trial_id','gesture','orientation')];tr=tr.astype(str);palm=l['palm_rotation_matrix'];pv=l['palm_orientation_valid'].astype(bool)&np.isfinite(palm).all(axis=(1,2));streams=get_streams(root,a.subject,s,t,x['angles'],prep)
            if IMUS[0] not in streams:raise ValueError('primary IMU absent')
            ts,q,_=streams[IMUS[0]];q,ok,age=causal_quat(ts,q,t);f=quat_features(q,ok);ix=d['idx'];base=np.log1p(d['h']);r['imu_coverage']=float(ok.mean());r['imu_age_s_quantiles']=quant(age);r['pose']=pose_report(sub,t,tr,g,o,palm,pv,q,ok,age)
            rep,pred=run_models(d,[('log',base),('log_imu_mask',np.column_stack((base,ok[ix].astype(np.float32)))),('log_imu1',np.column_stack((base,f[ix].astype(np.float32))))],a.epochs,a.device);rep['note']='Causal latest-sample IMU1 quaternion projector and missingness flag, same target masks, no anatomical calibration, no gesture/orientation label as feature. Missingness-only control distinguishes sensor information from availability patterns. Offline EMG preprocessing not certified realtime.'
            # Score available and unavailable IMU windows separately on identical targets.
            rep['availability_ablation']={k:{label:paired_metrics({kk:(vv[mask] if isinstance(vv,np.ndarray) and vv.ndim and len(vv)==len(mask) else vv) for kk,vv in d.items()},v[mask],rep['models'])['all'] for label,mask in [('available',ok[ix]),('missing',~ok[ix])] if mask.any()} for k,v in pred.items()}
            save_benchmark(sub/'imu_decoder',d,rep,pred);r['imu_decoder']='complete';del pred,rep,base
        else:r['imu_decoder']='skipped'
        write_json(sub/'status.json',r);summary[s]=r
    if any(not np.array_equal(r['names'],rows[0]['names']) or r['x'].shape[1]!=rows[0]['x'].shape[1] or not np.isclose(r['dt'],rows[0]['dt'],rtol=.01) for r in rows):raise ValueError('incompatible schemas')
    d={k:np.concatenate([r[k] for r in rows]) for k in ('x','h','t','trial','gesture','orientation','session','y','v','idx')};d['names']=rows[0]['names'];del rows
    rep,pred=run_models(d,pooled_variants(d),a.epochs,a.device);rep['channel_confirmation']=confirmation;rep['note']='Pooled EMG-only neural benchmark; no test-session normalization; unit-norm channel pattern plus log total amplitude. Exploratory same participant; no claims of cross-participant or true realtime.';save_benchmark(out/'pooled_decoder',d,rep,pred);summary['pooled']='complete';summary['config_sha256']=config_hash;
    if sha(cfg)!=config_hash:raise ValueError('channel configuration changed during run')
    write_json(out/'summary.json',summary);print('Results:',out,flush=True)

if __name__=='__main__':main()
