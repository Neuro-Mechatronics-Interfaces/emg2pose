"""Masked EMG-only baselines; optional cross-session comparison with verified channel identity.
Outputs are private. No geometry, clinical accuracy or muscle identification is assumed.
"""
import argparse, json, os
from pathlib import Path
import numpy as np
from sklearn.decomposition import NMF
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from benchmark_masked_human import history, splits, fit_predict

MODELS=('mean','ridge','temporal_ridge','nmf_ridge','temporal_nmf_ridge')

def load_session(root,subject,session,slot,taps):
    p=Path(root)/'processed'; stem=f'{subject}_{session}_run-001'
    with np.load(p/f'{stem}_prepared.npz',allow_pickle=False) as a, np.load(p/f'{stem}_landmark_orientation_slot{slot}.npz',allow_pickle=False) as b:
        for k in ('time','trial_id','gesture','orientation'):
            if not np.array_equal(a[k],b[k]): raise ValueError(f'{session}: mismatch {k}')
        x=a['emg_rms']; t=a['time']; rawtrial=a['trial_id']; idx,h,dt=history(x,t,rawtrial,taps)
        if set(rawtrial[idx])!=set(rawtrial): raise ValueError('trial lost all eligible windows')
        y=b['bend_angles_deg'][idx]; v=b['bend_valid'][idx].astype(bool)
        if np.any(v&(~np.isfinite(y)|(y<0)|(y>180))): raise ValueError('invalid marked-valid bend')
        if np.any(x[idx]<0): raise ValueError('RMS must be nonnegative')
        return dict(x=x[idx],h=h,t=t[idx],trial=np.array([f'{session}:{k}' for k in rawtrial[idx]]),gesture=a['gesture'][idx],orientation=a['orientation'][idx],session=np.full(len(idx),session),y=y,v=v,names=b['angle_names'],idx=idx,dt=dt)

def partitions(d):
    tr=d['trial']; s=d['session']; g=d['gesture']; o=d['orientation']
    # Stratification within sessions; for cross-session data each trial stays distinct.
    group=np.array([f'{a}:{b}' for a,b in zip(s,g)])
    for kind,fold,a,b in splits(tr,group,o): yield kind,fold,a,b
    if len(np.unique(s))>1:
        for sid in np.unique(s):
            te=s==sid; yield 'session',str(sid),~te,te
        # Joint generalization: train on neither the held-out session nor orientation.
        for sid in np.unique(s):
            for ori in np.unique(o):
                te=(s==sid)&(o==ori); train=(s!=sid)&(o!=ori)
                if train.any() and te.any(): yield 'session_orientation',f'{sid}/{ori}',train,te

def nmf_features(x,h,train,test,k,taps,session,source_index):
    # Scale channels by train-only RMS; retain nonnegative amplitude.
    scale=np.sqrt(np.mean(x[train]**2,axis=0)); scale=np.where(scale>1e-12,scale,1.)
    a=x[train]/scale
    if k>min(a.shape) or not np.any(a): raise ValueError('invalid NMF rank or all-zero features')
    model=NMF(n_components=k,init='nndsvda',random_state=42,max_iter=2000,tol=1e-4)
    model.fit(a)
    # Apply one common training-fitted dictionary to each causal lag.
    # Deduplicate repeated causal feature rows by session + original row index.
    # The history helper has already enforced trial and time continuity.
    _,sid=np.unique(session,return_inverse=True); source_index=np.asarray(source_index,dtype=np.int64)
    base=int(source_index.max())+1; hv=h.reshape(len(x),taps,x.shape[1])
    def encode(mask):
        rows=np.flatnonzero(mask)
        keys=(sid[rows,None]*base+source_index[rows,None]-np.arange(taps)[None,:]).ravel()
        _,first,inverse=np.unique(keys,return_index=True,return_inverse=True)
        lag=hv[rows[first//taps],first%taps]/scale
        z=model.transform(lag)[inverse].reshape(-1,taps,k)
        return z[:,0,:],z.reshape(len(z),-1)
    za,ha=encode(train); zb,hb=encode(test)
    return za,zb,ha,hb,int(model.n_iter_)

def score(y,v,p,trial,names):
    obs=v&np.isfinite(y); common=obs&np.isfinite(p).all(axis=2); rows=[]
    for j,name in enumerate(names):
        m=common[:,j]; ids=trial[m]; e=p[m,j,:]-y[m,j,None]
        trials=np.unique(ids); values={}
        for z,model in enumerate(MODELS):
            values[model]={'rmse_deg':float(np.sqrt(np.mean(e[:,z]**2))) if len(e) else None,'mae_deg':float(np.mean(abs(e[:,z]))) if len(e) else None,'trial_mean_rmse_deg':float(np.mean([np.sqrt(np.mean(e[ids==i,z]**2)) for i in trials])) if len(trials) else None}
        rows.append(dict(joint=str(name),observed=int(obs[:,j].sum()),scored=int(m.sum()),scored_trials=len(trials),models=values))
    macro={m:float(np.mean(a)) if (a:=[r['models'][m]['trial_mean_rmse_deg'] for r in rows if r['models'][m]['trial_mean_rmse_deg'] is not None]) else None for m in MODELS}
    return dict(windows=len(y),target_coverage=float(obs.mean()),common_scored_coverage=float(common.mean()),macro_trial_rmse_deg=macro,per_joint=rows)

def run(d,taps=5,alpha=10.,k=6):
    if alpha<=0 or not np.isfinite(alpha) or k<1: raise ValueError('invalid settings')
    n=len(d['x']); y=d['y']; v=d['v']; names=d['names']; tr=d['trial']; x=d['x']; h=d['h']
    results={}; seen={}; folds=[]
    with threadpool_limits(limits=2):
        for kind,fold,a,b in partitions(d):
            if not a.any() or not b.any() or np.intersect1d(tr[a],tr[b]).size: raise ValueError('leaking or empty split')
            if kind not in results: results[kind]=np.full((n,len(names),len(MODELS)),np.nan); seen[kind]=np.zeros(n,int)
            mean,p=fit_predict(x[a],x[b],y[a],v[a],alpha); _,pt=fit_predict(h[a],h[b],y[a],v[a],alpha)
            za,zb,ha,hb,it=nmf_features(x,h,a,b,k,taps,d['session'],d['idx'])
            _,pn=fit_predict(za,zb,y[a],v[a],alpha); _,pnt=fit_predict(ha,hb,y[a],v[a],alpha)
            pred=np.stack([mean,p,pt,pn,pnt],axis=-1); results[kind][b]=pred; seen[kind][b]+=1
            folds.append(dict(scheme=kind,fold=fold,train_trials=np.unique(tr[a]).tolist(),test_trials=np.unique(tr[b]).tolist(),nmf_fit_iterations=it,nmf_fit_hit_iteration_limit=it>=2000,training_valid_counts=v[a].sum(axis=0).tolist(),metrics=score(y[b],v[b],pred,tr[b],names)))
            print(f'{kind} {fold}: {len(np.unique(tr[a]))} train trials; {len(np.unique(tr[b]))} test trials; NMF iterations {it}',flush=True)
    report=dict(settings=dict(taps=taps,alpha=alpha,nmf_rank=k,seed=42,inputs='EMG only; labels used only for splits',target='unsigned geometric bends',fixed_hyperparameters=True),folds=folds,summary={})
    for kind,p in results.items():
        if not np.all(seen[kind]==1): raise ValueError('OOF assignment must be exactly once')
        groups=[('all',np.ones(n,bool))]+[(str(o),d['orientation']==o) for o in np.unique(d['orientation'])]
        report['summary'][kind]={label:score(y[m],v[m],p[m],tr[m],names) for label,m in groups}
    return report,results

def main():
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('--results-root',default=os.getenv('RESULTS_ROOT')); a.add_argument('--subject',default='sub-001'); a.add_argument('--sessions',nargs='+',default=['ses-008']); a.add_argument('--hand-slot',type=int,choices=(0,1),default=0); a.add_argument('--taps',type=int,default=5); a.add_argument('--alpha',type=float,default=10.); a.add_argument('--nmf-rank',type=int,default=6); a.add_argument('--channel-confirmation',type=Path,help='JSON with subject, sessions, verified same channel identities/order and evidence; required for pooling'); args=a.parse_args()
    if not args.results_root or len(set(args.sessions))!=len(args.sessions): a.error('provide results root and unique sessions')
    confirmation=None
    if len(args.sessions)>1:
        if not args.channel_confirmation: a.error('cross-session pooling requires explicit channel identity confirmation')
        confirmation=json.loads(args.channel_confirmation.read_text(encoding='utf8'))
        if confirmation.get('subject')!=args.subject or set(confirmation.get('sessions',[]))!=set(args.sessions) or confirmation.get('same_recorded_channel_identities_and_order') is not True or not str(confirmation.get('evidence','')).strip() or confirmation['evidence'].startswith('REPLACE'): a.error('channel identity confirmation incomplete')
    rows=[load_session(args.results_root,args.subject,s,args.hand_slot,args.taps) for s in args.sessions]
    if any(not np.array_equal(r['names'],rows[0]['names']) or r['x'].shape[1]!=rows[0]['x'].shape[1] or not np.isclose(r['dt'],rows[0]['dt'],rtol=.01) for r in rows): a.error('incompatible target schemas, feature rates or channel counts')
    d={k:np.concatenate([r[k] for r in rows]) for k in ('x','h','t','trial','gesture','orientation','session','y','v','idx')}; d['names']=rows[0]['names']
    stem=f"{args.subject}_{'_'.join(args.sessions)}_extended_slot{args.hand_slot}"; out=Path(args.results_root)/'processed'/f'{stem}.json'; pred=out.with_suffix('.npz')
    if out.exists() or pred.exists(): a.error('output exists; move it before rerun')
    report,oof=run(d,args.taps,args.alpha,args.nmf_rank); report['channel_confirmation']=confirmation; report['settings']['subject']=args.subject; report['settings']['sessions']=args.sessions
    np.savez_compressed(pred,time=d['t'],trial_id=d['trial'],gesture=d['gesture'],orientation=d['orientation'],session=d['session'],source_index=d['idx'],target_deg=d['y'],target_valid=d['v'],angle_names=d['names'],models=np.array(MODELS),**{f'{s}_predictions_deg':p for s,p in oof.items()})
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    for scheme,groups in report['summary'].items():
        for name,m in groups.items(): print(scheme,name,'coverage',round(m['common_scored_coverage'],3),{k:None if v is None else round(v,3) for k,v in m['macro_trial_rmse_deg'].items()})
    print('Audit:',out,'\nPredictions:',pred)
if __name__=='__main__': main()
