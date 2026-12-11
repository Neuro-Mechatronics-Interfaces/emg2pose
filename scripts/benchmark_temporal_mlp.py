"""Fixed-epoch masked neural baseline on the same trial splits as extended benchmark.
No held-out tuning or early stopping. Uses CUDA if available; explicit CPU fallback.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from benchmark_human_extended import load_session,partitions
from benchmark_masked_human import fit_predict

def run(d,epochs=30,seed=42,device='auto',alpha=10.):
    import torch
    if epochs<1:raise ValueError('epochs must be positive')
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    from torch import nn
    models=['temporal_ridge','temporal_mlp'];res={};seen={};folds=[];y=d['y'];v=d['v'];tr=d['trial'];x=d['h']
    for scheme,fold,a,b in partitions(d):
        torch.manual_seed(seed);rng=np.random.default_rng(seed);sc=StandardScaler().fit(x[a]);z=sc.transform(x[a]).astype('float32');zt=sc.transform(x[b]).astype('float32');m=v[a]&np.isfinite(y[a]);counts=m.sum(axis=0);means=np.divide(np.where(m,y[a],0).sum(axis=0),counts,out=np.zeros(y.shape[1]),where=counts>0);std=np.sqrt(np.divide(np.where(m,(y[a]-means)**2,0).sum(axis=0),counts,out=np.ones(y.shape[1]),where=counts>0));std=np.maximum(std,1.)
        target=np.where(m,(y[a]-means)/std,0).astype('float32');net=nn.Sequential(nn.Linear(z.shape[1],256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,y.shape[1])).to(device);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-3)
        for _ in range(epochs):
            for ix in np.array_split(rng.permutation(len(z)),max(1,int(np.ceil(len(z)/512)))):
                mask=torch.as_tensor(m[ix],device=device);n=mask.sum()
                if not n.item():continue
                p=net(torch.as_tensor(z[ix],device=device));target_b=torch.as_tensor(target[ix],device=device);loss=((p-target_b)**2)[mask].mean();opt.zero_grad();loss.backward();opt.step()
        net.eval()
        with torch.no_grad():p=np.concatenate([net(torch.as_tensor(zb,device=device)).cpu().numpy() for zb in np.array_split(zt,max(1,int(np.ceil(len(zt)/2048))))])*std+means
        p[:,counts<2]=np.nan;_,ridge=fit_predict(x[a],x[b],y[a],v[a],alpha)
        if scheme not in res:res[scheme]=np.full((len(y),y.shape[1],2),np.nan);seen[scheme]=np.zeros(len(y),int)
        if np.intersect1d(tr[a],tr[b]).size:raise ValueError('leakage')
        res[scheme][b]=np.stack([ridge,p],axis=-1);seen[scheme][b]+=1;folds.append(dict(scheme=scheme,fold=fold,train_trials=np.unique(tr[a]).tolist(),test_trials=np.unique(tr[b]).tolist(),train_target_counts=counts.tolist()));print(scheme,fold,device,flush=True)
    summary={}
    for s,p in res.items():
        if not (seen[s]==1).all():raise ValueError('OOF mismatch')
        summary[s]={}
        for name,sel in [('all',np.ones(len(y),bool))]+[(str(o),d['orientation']==o) for o in np.unique(d['orientation'])]:
            mask=v&np.isfinite(y)&np.isfinite(p).all(axis=2)&sel[:,None];rows=[]
            for j in range(y.shape[1]):
                m=mask[:,j];ids=tr[m];e=p[m,j,:]-y[m,j,None];rows.append([float(np.mean([np.sqrt(np.mean(e[ids==i,k]**2)) for i in np.unique(ids)])) for k in range(2)] if m.any() else None)
            usable=[r for r in rows if r is not None];summary[s][name]=dict(common_scored_coverage=float(mask[sel].mean()),macro_trial_rmse_deg=dict(zip(models,np.mean(usable,axis=0).tolist())) if usable else dict.fromkeys(models),per_joint_trial_rmse_deg=rows)
    return dict(settings=dict(epochs=epochs,seed=seed,device=device,torch_version=torch.__version__,alpha=alpha,architecture=[256,128],note='fixed settings, unsigned bend targets, GPU operations not guaranteed bitwise reproducible'),folds=folds,summary=summary),res

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--results-root',default=os.getenv('RESULTS_ROOT'));a.add_argument('--subject',default='sub-001');a.add_argument('--session',default='ses-008');a.add_argument('--hand-slot',type=int,default=0);a.add_argument('--epochs',type=int,default=30);a.add_argument('--device',choices=('auto','cpu','cuda'),default='auto');a.add_argument('--taps',type=int,default=5);args=a.parse_args()
    if not args.results_root:a.error('provide root')
    d=load_session(args.results_root,args.subject,args.session,args.hand_slot,args.taps);out=Path(args.results_root)/'processed'/f'{args.subject}_{args.session}_mlp_slot{args.hand_slot}.json'
    if out.exists() or out.with_suffix('.npz').exists():a.error('output exists')
    r,p=run(d,args.epochs,device=args.device);out.write_text(json.dumps(r,indent=2,allow_nan=False));np.savez_compressed(out.with_suffix('.npz'),time=d['t'],trial_id=d['trial'],gesture=d['gesture'],orientation=d['orientation'],target_deg=d['y'],target_valid=d['v'],angle_names=d['names'],models=np.array(['temporal_ridge','temporal_mlp']),**{f'{s}_predictions_deg':a for s,a in p.items()});print(json.dumps({s:{g:v['macro_trial_rmse_deg'] for g,v in gr.items()} for s,gr in r['summary'].items()},indent=2));print(out)
if __name__=='__main__':main()
