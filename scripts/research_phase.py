"""Exploratory next-phase audits and matched decoder ablations. No physical channel mapping inferred."""
from __future__ import annotations
import argparse, json, hashlib, re
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
from benchmark_human_extended import load_session
from benchmark_temporal_mlp import run as mlp_run
from emg2hand.io import load_xdf_streams, check_time, align
from emg2hand.orientation import interpolate

ORIENTATIONS={'pronated':-1.,'neutral':0.,'supinated':1.}
IMUS=('NML-IMU-1_quat','NML-IMU-2_quat')

def write_json(p,d):
    with p.open('x',encoding='utf-8') as f: json.dump(d,f,indent=2,allow_nan=False)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def quant(x):
    a=np.asarray(x,float);a=a[np.isfinite(a)]
    return np.percentile(a,[5,50,95,99]).tolist() if a.size else None

def cosine(a,b):
    n=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(1-np.dot(a,b)/n,0,2)) if n>0 else None

def signal_audit(x,trial,g,o):
    x=np.asarray(x,float);trial=np.asarray(trial);g=np.asarray(g);o=np.asarray(o)
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all() or np.any(x<0) or any(a.shape!=(len(x),) for a in (trial,g,o)): raise ValueError('invalid RMS or labels')
    rows=[];maps={}
    for tid in np.unique(trial):
        m=trial==tid;gg=np.unique(g[m]);oo=np.unique(o[m])
        if len(gg)!=1 or len(oo)!=1:raise ValueError('trial spans conditions')
        z=x[m].mean(axis=0);maps.setdefault((str(gg[0]),str(oo[0])),[]).append(z)
        rows.append(dict(trial=str(tid),gesture=str(gg[0]),orientation=str(oo[0]),windows=int(m.sum()),mean_rms=z.tolist(),total_rms_quantiles=quant(np.linalg.norm(x[m],axis=1))))
    groups={};shift=[]
    for ori in np.unique(o):
        a=x[o==ori]; sd=a.std(axis=0); ok=sd>1e-12
        corr=np.corrcoef(a[:,ok],rowvar=False) if ok.sum()>1 else np.empty((0,0))
        groups[str(ori)]=dict(windows=len(a),channel_p05=np.percentile(a,5,axis=0).tolist(),channel_median=np.median(a,axis=0).tolist(),channel_p95=np.percentile(a,95,axis=0).tolist(),constant_channels=np.flatnonzero(~ok).tolist(),absolute_envelope_correlation_quantiles=quant(np.abs(corr[np.triu_indices(len(corr),1)])),total_rms_quantiles=quant(np.linalg.norm(a,axis=1)))
        tr=x[o!=ori]; mu=tr.mean(axis=0) if len(tr) else np.zeros(x.shape[1]); st=tr.std(axis=0) if len(tr) else np.zeros(x.shape[1]); valid=st>1e-12
        groups[str(ori)]['heldout_abs_z_quantiles']=quant(np.abs((a[:,valid]-mu[valid])/st[valid]))
        groups[str(ori)]['heldout_fraction_abs_z_gt5']=float((np.abs((a[:,valid]-mu[valid])/st[valid])>5).mean()) if valid.any() else None
    for gg in sorted(set(g)):
        for a,b in combinations(sorted(set(o)),2):
            if (gg,a) not in maps or (gg,b) not in maps:continue
            u=np.mean(maps[gg,a],axis=0);v=np.mean(maps[gg,b],axis=0)
            shift.append(dict(gesture=str(gg),orientations=[str(a),str(b)],cosine_distance=cosine(u,v),amplitude_ratio=float(np.linalg.norm(v)/np.linalg.norm(u)) if np.linalg.norm(u)>0 else None))
    return dict(channels=x.shape[1],windows=len(x),quantile_order=[5,50,95,99],by_orientation=groups,matched_gesture_shift=shift,trial_maps=rows,note='RMS feature audit only; not raw waveform clipping, impedance or line-noise measurement. Channels in acquisition order; no physical geometry assumed. Descriptive full-data analysis; not training transforms.')

def quat_normalize(q):
    q=np.asarray(q,float)
    if q.ndim!=2 or q.shape[1]!=4:raise ValueError('expected four quaternion components')
    norm=np.linalg.norm(q,axis=1);good=np.isfinite(q).all(axis=1)&(abs(norm-1)<=.05)
    out=np.full_like(q,np.nan);out[good]=q[good]/norm[good,None]
    return out,good,norm

def distance(a,b):
    # Quaternion inner product is invariant to component permutation, conjugation and antipodal sign.
    return np.degrees(2*np.arccos(np.clip(abs(np.sum(a*b,axis=-1)),0,1)))

def imu_audit(streams,t,trial,g,o,palm,pv,max_gap=.1):
    t=check_time(t);pv=np.asarray(pv,bool)&np.isfinite(palm).all(axis=(1,2));palmq=np.full((len(t),4),np.nan)
    if pv.any():palmq[pv]=Rotation.from_matrix(palm[pv]).as_quat()
    report={};arrays={}
    for name,(ts,q,info) in streams.items():
        ts=check_time(ts);q,ok,norm=quat_normalize(q)
        aligned,av=interpolate(ts,q,t,max_gap);arrays[name]=aligned;rows=[]
        for tid in np.unique(trial):
            idx=np.flatnonzero((trial==tid)&av&pv)
            if not len(idx):continue
            a=distance(aligned[idx],aligned[idx[0]]);b=distance(palmq[idx],palmq[idx[0]])
            rows.append(dict(trial=str(tid),gesture=str(g[idx[0]]),orientation=str(o[idx[0]]),overlap=len(idx),imu_excursion_deg=quant(a),palm_excursion_deg=quant(b),absolute_excursion_difference_deg=quant(abs(a-b))))
        # Change relative to first valid synchronized orientation, not anatomical neutral.
        first=np.flatnonzero(av);ref=aligned[first[0]] if len(first) else np.full(4,np.nan);exc=distance(aligned,ref)
        groups={str(k):dict(coverage=float(av[o==k].mean()),unsigned_reference_excursion_deg=quant(exc[o==k])) for k in np.unique(o)}
        report[name]=dict(native_samples=len(ts),native_valid_fraction=float(ok.mean()),norm_quantiles=quant(norm),native_interval_s=quant(np.diff(ts)),aligned_coverage=float(av.mean()),reference_time=float(t[first[0]]) if len(first) else None,by_orientation=groups,trial_excursion=rows)
    if len(arrays)==2:
        a,b=arrays.values();ok=np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
        # Difference in unsigned excursion from same first paired timestamp, not relative sensor rotation.
        ix=np.flatnonzero(ok);delta=abs(distance(a[ix],a[ix[0]])-distance(b[ix],b[ix[0]])) if len(ix) else []
        report['paired']=dict(coverage=float(ok.mean()),unsigned_excursion_difference_deg=quant(delta))
    return dict(streams=report,max_gap_s=max_gap,note='Offline SLERP; unsigned quaternion distances invariant to a consistent component order and conjugation. No sensor placement, anatomical axis, signed rotation, drift attribution or IMU fusion inferred. Palm and IMU can measure different segments.')

def features(d,mode):
    h=np.asarray(d['h'])
    if mode=='raw':return h
    if np.any(h<0):raise ValueError('negative RMS')
    z=np.log1p(h) # fixed transform, scale 1 recorded RMS unit; no fitted test statistics
    if mode=='log':return z
    if mode!='nominal':raise ValueError('unknown mode')
    # Ordered protocol code, not measured degrees. An oracle at inference time.
    c=np.array([ORIENTATIONS[str(o)] for o in d['orientation']])[:,None]
    return np.column_stack((z,c))

def paired_metrics(d,p,names):
    y=d['y'];v=d['v'];tr=d['trial'];out={}
    for group,sel in [('all',np.ones(len(y),bool))]+[(str(o),d['orientation']==o) for o in np.unique(d['orientation'])]:
        m=v&np.isfinite(y)&np.isfinite(p).all(axis=-1)&sel[:,None];rows=[]
        for j in range(y.shape[1]):
            k=m[:,j];ids=tr[k];e=p[k,j]-y[k,j,None]
            rows.append(np.mean([np.sqrt(np.mean(e[ids==i]**2,axis=0)) for i in np.unique(ids)],axis=0).tolist() if k.any() else None)
        good=[r for r in rows if r is not None]
        out[group]=dict(common_scored_coverage=float(m[sel].mean()),observed_coverage=float(v[sel].mean()),macro_trial_rmse_deg=dict(zip(names,np.mean(good,axis=0).tolist())) if good else dict.fromkeys(names),per_joint_trial_rmse_deg=rows)
    return out

def decoder(d,epochs=30,device='auto'):
    names=[];res={};folds=None
    with threadpool_limits(limits=2):
        for mode in ('raw','log','nominal'):
            report,p=mlp_run(dict(d,h=features(d,mode)),epochs=epochs,device=device)
            if folds is not None and folds!=report['folds']:raise ValueError('fold mismatch')
            folds=report['folds'];names.extend([mode+'_ridge',mode+'_mlp'])
            for k,val in p.items():res.setdefault(k,[]).append(val)
    pred={k:np.concatenate(v,axis=-1) for k,v in res.items()}
    return dict(settings=report['settings'],folds=folds,models=names,summary={k:paired_metrics(d,p,names) for k,p in pred.items()},note='Exploratory same-session ablation. Nominal condition is an oracle input (-1,0,1), not measured roll; held-out posture requires its label known, and extreme posture extrapolates. Same folds and scored masks; log1p uses fixed one recorded unit. No model selected or tuned on held-out results.'),pred

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project-root',required=True,type=Path);p.add_argument('--subject',default='sub-001');p.add_argument('--sessions',nargs='+',default=['ses-008','ses-006','ses-007']);p.add_argument('--hand-slot',type=int,choices=(0,1),default=0);p.add_argument('--run-id',required=True);p.add_argument('--epochs',type=int,default=30);p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto');p.add_argument('--skip-imu',action='store_true');p.add_argument('--skip-decoder',action='store_true');a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_+.-]{1,180}',a.run_id) or a.run_id in ('.','..') or not re.fullmatch(r'sub-\d{3}',a.subject) or any(not re.fullmatch(r'ses-\d{3}',s) for s in a.sessions) or len(set(a.sessions))!=len(a.sessions):p.error('invalid identifiers')
    root=a.project_root.resolve(strict=True);results=root/'Results';out=results/'next_phase'/a.run_id;out.mkdir(parents=True,exist_ok=False);summary={}
    for s in a.sessions:
        print('SESSION',s,flush=True);stem=f'{a.subject}_{s}_run-001';folder=results/'processed';prep=folder/f'{stem}_prepared.npz';lm=folder/f'{stem}_landmark_orientation_slot{a.hand_slot}.npz';sub=out/s;sub.mkdir();r={}
        with np.load(prep,allow_pickle=False) as d,np.load(lm,allow_pickle=False) as l:
            for k in ('time','trial_id','gesture','orientation'):
                if not np.array_equal(d[k],l[k]):raise ValueError('prepared/landmark alignment mismatch '+k)
            t,tr,g,o=[d[k] for k in ('time','trial_id','gesture','orientation')];x=d['emg_rms'];palm=l['palm_rotation_matrix'];pv=l['palm_orientation_valid'];old=d['angles'] if not a.skip_imu else None
        r['input_sha256']={prep.name:sha(prep),lm.name:sha(lm)}
        signal=signal_audit(x,tr,g,o);write_json(sub/'signal_audit.json',signal);r['signal']='complete';print('Signal audit complete',flush=True)
        if not a.skip_imu:
            hits=list((root/'Data'/a.subject/s).glob(f'{stem.replace("_run-001", "")}_task-emg2hand_run-001_*.xdf'))
            if len(hits)!=1:raise ValueError('expected exactly one XDF')
            import pyxdf
            found={m['name'] for m in pyxdf.resolve_streams(str(hits[0]))};selected=[n for n in IMUS if n in found]
            if selected:
                meta=json.loads(prep.with_suffix('.json').read_text(encoding='utf-8'))
                if Path(meta['source']).resolve()!=hits[0].resolve():raise ValueError('prepared source differs from selected XDF')
                streams=load_xdf_streams(hits[0],selected+['StereoHandTracker_Angles'])
                at,aq,_=streams.pop('StereoHandTracker_Angles');observed,gate=align(at,np.where(np.isfinite(aq),aq,np.nan),t,.1)
                if not gate.all() or not np.allclose(old,observed,atol=1e-5,rtol=1e-6,equal_nan=True):raise ValueError('angle stream does not reproduce prepared alignment')
                im=imu_audit(streams,t,tr,g,o,palm,pv);im['source']=str(hits[0]);im['angle_alignment_verified']=True;im['missing_streams']=sorted(set(IMUS)-set(selected));write_json(sub/'imu_audit.json',im);r['imu']='complete'
            else:r['imu']='no expected streams';write_json(sub/'imu_audit.json',dict(status=r['imu']))
        else:r['imu']='skipped'
        if not a.skip_decoder:
            data=load_session(results,a.subject,s,a.hand_slot,5);rep,pred=decoder(data,a.epochs,a.device);write_json(sub/'decoder.json',rep);np.savez_compressed(sub/'decoder.npz',time=data['t'],trial_id=data['trial'],gesture=data['gesture'],orientation=data['orientation'],target_deg=data['y'],target_valid=data['v'],angle_names=data['names'],models=np.array(rep['models']),**{k+'_predictions_deg':v for k,v in pred.items()});r['decoder']='complete';print(json.dumps({k:v['all']['macro_trial_rmse_deg'] for k,v in rep['summary'].items()},indent=2),flush=True)
        else:r['decoder']='skipped'
        ik=folder/f'{stem}_landmark_orientation_slot{a.hand_slot}_ik_targets.json'
        ik_meta=json.loads(ik.read_text(encoding='utf-8')) if ik.exists() else {}
        write_json(sub/'registration_readiness.json',dict(electrode_mapping='unverified: acquire recording-to-contact mapping and actual sleeve revision',ik_target_units=ik_meta.get('units'),ik_status='not executed: requires verified model landmark mapping and scale',protocol='right arm default; seated; nominal elbow flexion 90 degrees; central strip over brachioradialis in neutral wrist and forearm; no fixed channel count, pitch or arrangement'))
        summary[s]=r;write_json(sub/'status.json',r)
    write_json(out/'summary.json',summary);print('Research results:',out,flush=True)
if __name__=='__main__':main()
