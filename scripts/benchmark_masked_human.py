"""Single-session, trial-disjoint EMG-only benchmark of masked geometric bend targets.

No calibration, posture labels as features, target imputation or model selection.
Outputs are private research artifacts; source NPZ files are never modified.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

MODELS = ('mean', 'ridge', 'temporal_ridge')


def history(x, t, trial, taps=5):
    """Current and preceding causal features; reject histories crossing gaps/trials."""
    x=np.asarray(x,float); t=np.asarray(t,float); trial=np.asarray(trial)
    if x.ndim!=2 or t.shape!=(len(x),) or trial.shape!=t.shape or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or taps<1:
        raise ValueError('invalid feature/timestamp/trial inputs')
    dt=float(np.median(np.diff(t))); good=np.isfinite(x).all(axis=1)
    idx=np.arange(taps-1,len(t)); lag=idx[:,None]-np.arange(taps)[None,:]
    ok=good[lag].all(axis=1)&(trial[lag]==trial[idx,None]).all(axis=1)
    if taps>1: ok &= (np.diff(t[lag],axis=1)>=-1.5*dt).all(axis=1)
    idx=idx[ok]; lag=lag[ok]
    return idx,x[lag].reshape(len(idx),taps*x.shape[1]),dt


def splits(trial, gesture, orientation):
    """Three repeat folds within each gesture/orientation, plus leave-one-orientation-out."""
    groups={}
    for tid in np.unique(trial):
        mask=trial==tid; g=np.unique(gesture[mask]); o=np.unique(orientation[mask])
        if len(g)!=1 or len(o)!=1: raise ValueError('trial spans multiple conditions')
        groups.setdefault((str(o[0]),str(g[0])),[]).append(tid)
    if any(len(v)<3 for v in groups.values()): raise ValueError('need >=3 trials per condition for three-fold repeat CV')
    rng=np.random.default_rng(42)
    chunks=[np.array_split(rng.permutation(v),3) for v in groups.values()]
    for k in range(3):
        test=np.isin(trial,np.concatenate([v[k] for v in chunks])); yield 'repeat',str(k+1),~test,test
    for o in np.unique(orientation):
        test=orientation==o; yield 'orientation',str(o),~test,test


def fit_predict(x, xt, y, valid, alpha):
    """Independent per-joint training masks; scaler fit exclusively on training data."""
    z=StandardScaler().fit(x); a=z.transform(x); b=z.transform(xt)
    p=np.full((len(xt),y.shape[1]),np.nan); mean=p.copy()
    for j in range(y.shape[1]):
        m=valid[:,j]&np.isfinite(y[:,j]); n=int(m.sum())
        if n<2: continue
        mean[:,j]=y[m,j].mean()
        p[:,j]=Ridge(alpha=alpha,solver='cholesky').fit(a[m],y[m,j]).predict(b)
    return mean,p


def metrics(y, valid, preds, trial, names):
    # Match all models on exactly the same observed targets. Never use missing targets.
    observed=valid&np.isfinite(y)
    common=observed.copy()
    for p in preds: common &= np.isfinite(p)
    out=[]
    for j,name in enumerate(names):
        m=common[:,j]; row={'joint':str(name),'eligible_windows':len(y),'observed':int(observed[:,j].sum()),'scored':int(m.sum()),'scored_trials':int(len(np.unique(trial[m]))),'models':{}}
        for model,p in zip(MODELS,preds):
            if not m.any(): row['models'][model]={'rmse_deg':None,'mae_deg':None,'trial_mean_rmse_deg':None}; continue
            e=p[m,j]-y[m,j]; ts=trial[m]
            row['models'][model]={'rmse_deg':float(np.sqrt(np.mean(e**2))),'mae_deg':float(np.mean(np.abs(e))),'trial_mean_rmse_deg':float(np.mean([np.sqrt(np.mean(e[ts==k]**2)) for k in np.unique(ts)]))}
        out.append(row)
    return out


def run(x,t,trial,gesture,orientation,y,valid,names,taps=5,alpha=10.):
    t=np.asarray(t); trial=np.asarray(trial); gesture=np.asarray(gesture); orientation=np.asarray(orientation); y=np.asarray(y,float); valid=np.asarray(valid,bool); x=np.asarray(x,float)
    if y.ndim!=2 or y.shape!=valid.shape or len(y)!=len(t) or len(x)!=len(t) or len(names)!=y.shape[1] or any(a.shape!=t.shape for a in (trial,gesture,orientation)) or not np.isfinite(alpha) or alpha<=0:
        raise ValueError('invalid benchmark dimensions/alpha')
    if np.any(valid & (~np.isfinite(y)|(y<0)|(y>180))): raise ValueError('valid targets must be finite principal bends in [0,180]')
    idx,h,dt=history(x,t,trial,taps); X=x[idx]; T=trial[idx]; Y=y[idx]; V=valid[idx]; G=gesture[idx]; O=orientation[idx]
    if set(T)!=set(trial): raise ValueError('at least one trial lost all eligible feature windows')
    report={'settings':{'taps':taps,'median_feature_interval_s':dt,'history_span_s':(taps-1)*dt,'ridge_alpha':alpha,'seed':42,'target':'unsigned geometric bend, not validated anatomical flexion','orientation_used_as_input':False,'all_models_common_history':True,'no_hyperparameter_search':True},'total_windows':len(t),'eligible_windows':len(idx),'folds':[],'summary':{}}
    oof={k:np.full((len(idx),len(names),len(MODELS)),np.nan) for k in ('repeat','orientation')}; seen={k:np.zeros(len(idx),int) for k in oof}
    with threadpool_limits(limits=2):
        for scheme,fold,tr,te in splits(T,G,O):
            if not tr.any() or not te.any() or np.intersect1d(T[tr],T[te]).size: raise ValueError('empty or leaking split')
            mean,p=fit_predict(X[tr],X[te],Y[tr],V[tr],alpha)
            _,pt=fit_predict(h[tr],h[te],Y[tr],V[tr],alpha)
            pred=[mean,p,pt]; oof[scheme][te]=np.stack(pred,axis=-1); seen[scheme][te]+=1
            report['folds'].append({'scheme':scheme,'fold':fold,'train_trial_ids':[str(k) for k in np.unique(T[tr])],'test_trial_ids':[str(k) for k in np.unique(T[te])],'test_windows':int(te.sum()),'training_valid_counts':V[tr].sum(axis=0).tolist(),'per_joint':metrics(Y[te],V[te],pred,T[te],names)})
            print(f'{scheme} {fold}: {len(np.unique(T[tr]))} train trials, {len(np.unique(T[te]))} test trials',flush=True)
    for scheme,p in oof.items():
        if not np.all(seen[scheme]==1): raise ValueError('OOF coverage not exactly once')
        groups={}
        for label,sel in [('all',np.ones(len(idx),bool))]+[(str(o),O==o) for o in np.unique(O)]:
            rows=metrics(Y[sel],V[sel],[p[sel,:,k] for k in range(len(MODELS))],T[sel],names)
            groups[label]={'eligible_windows':int(sel.sum()),'target_coverage':float(V[sel].mean()),'common_scored_coverage':sum(r['scored'] for r in rows)/(int(sel.sum())*len(names)),'per_joint':rows,'macro_trial_rmse_deg':{m:float(np.mean(v)) if (v:=[r['models'][m]['trial_mean_rmse_deg'] for r in rows if r['models'][m]['trial_mean_rmse_deg'] is not None]) else None for m in MODELS}}
        report['summary'][scheme]=groups
    return report,idx,oof


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--results-root',default=os.environ.get('RESULTS_ROOT')); ap.add_argument('--subject',default='sub-001'); ap.add_argument('--session',default='ses-008'); ap.add_argument('--hand-slot',type=int,choices=(0,1),default=0); ap.add_argument('--taps',type=int,default=5); ap.add_argument('--alpha',type=float,default=10.); args=ap.parse_args()
    if not args.results_root: ap.error('provide RESULTS_ROOT or --results-root')
    p=Path(args.results_root)/'processed'; stem=f'{args.subject}_{args.session}_run-001'; a=p/f'{stem}_prepared.npz'; b=p/f'{stem}_landmark_orientation_slot{args.hand_slot}.npz'; output=p/f'{stem}_masked_benchmark_slot{args.hand_slot}.json'; pred=output.with_suffix('.npz')
    if output.exists() or pred.exists(): ap.error('benchmark output exists; preserve or move it before rerunning')
    with np.load(a,allow_pickle=False) as emg, np.load(b,allow_pickle=False) as kin:
        for k in ('time','trial_id','gesture','orientation'):
            if not np.array_equal(emg[k],kin[k]): ap.error(f'prepared/landmark mismatch: {k}')
        report,idx,oof=run(emg['emg_rms'],emg['time'],emg['trial_id'],emg['gesture'],emg['orientation'],kin['bend_angles_deg'],kin['bend_valid'],kin['angle_names'],args.taps,args.alpha)
        report['sources']={'prepared':str(a),'landmarks':str(b)}
        np.savez_compressed(pred,time=emg['time'][idx],trial_id=emg['trial_id'][idx],gesture=emg['gesture'][idx],orientation=emg['orientation'][idx],target_deg=kin['bend_angles_deg'][idx],target_valid=kin['bend_valid'][idx],angle_names=kin['angle_names'],models=np.array(MODELS),repeat_predictions_deg=oof['repeat'],orientation_predictions_deg=oof['orientation'])
    output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print('\nScheme | condition | target coverage % | mean | ridge | temporal ridge (macro trial RMSE deg)')
    for s,groups in report['summary'].items():
        for o,r in groups.items(): print(s,o,round(100*r['target_coverage'],2),*[None if v is None else round(v,3) for v in r['macro_trial_rmse_deg'].values()])
    print('Audit:',output,'\nPredictions:',pred)

if __name__=='__main__': main()
