"""Compare pooled EMG ridge with nominal-orientation-conditioned ridge.
Oracle diagnostic only: task labels are assumed available, not inferred at runtime.
Tests unseen repetitions within known orientations, NOT unseen orientations.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from benchmark_human_extended import load_session,partitions
from benchmark_masked_human import fit_predict
from threadpoolctl import threadpool_limits

def run(d,alpha):
    y,v,tr,o=d['y'],d['v'],d['trial'],d['orientation'];x=d['h'];pred=np.full((len(y),y.shape[1],2),np.nan);seen=np.zeros(len(y),int)
    with threadpool_limits(limits=2):
        for scheme,fold,a,b in partitions(d):
            if scheme!='repeat':continue
            _,pred[b,:,0]=fit_predict(x[a],x[b],y[a],v[a],alpha)
            for ori in np.unique(o):
                aa=a&(o==ori);bb=b&(o==ori)
                if aa.any() and bb.any(): _,pred[bb,:,1]=fit_predict(x[aa],x[bb],y[aa],v[aa],alpha)
            seen[b]+=1
    if not (seen==1).all():raise ValueError('OOF split mismatch')
    r={}
    for ori in ['all',*np.unique(o)]:
        sel=np.ones(len(y),bool) if ori=='all' else o==ori; common=sel[:,None]&v&np.isfinite(y)&np.isfinite(pred).all(axis=2);per=[]
        for j in range(y.shape[1]):
            m=common[:,j];ids=tr[m];e=pred[m,j]-y[m,j,None];per.append([float(np.mean([np.sqrt(np.mean(e[ids==i,k]**2)) for i in np.unique(ids)])) for k in range(2)] if m.any() else None)
        available=[x for x in per if x is not None];r[str(ori)]={'coverage':float(common[sel].mean()),'macro_trial_rmse_deg':dict(zip(('pooled','orientation_oracle'),np.mean(available,axis=0).tolist())) if available else None,'per_joint':per}
    return r,pred

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--results-root',default=os.getenv('RESULTS_ROOT'));a.add_argument('--subject',default='sub-001');a.add_argument('--session',default='ses-008');a.add_argument('--hand-slot',type=int,default=0);a.add_argument('--alpha',type=float,default=10);a.add_argument('--taps',type=int,default=5);args=a.parse_args()
    if not args.results_root or not np.isfinite(args.alpha) or args.alpha<=0:a.error('invalid root/alpha')
    d=load_session(args.results_root,args.subject,args.session,args.hand_slot,args.taps);out=Path(args.results_root)/'processed'/f'{args.subject}_{args.session}_orientation_oracle_slot{args.hand_slot}.json'
    if out.exists() or out.with_suffix('.npz').exists():a.error('output exists')
    r,p=run(d,args.alpha);out.write_text(json.dumps(dict(note=__doc__,results=r),indent=2,allow_nan=False));np.savez_compressed(out.with_suffix('.npz'),time=d['t'],trial_id=d['trial'],gesture=d['gesture'],orientation=d['orientation'],target_deg=d['y'],target_valid=d['v'],angle_names=d['names'],models=np.array(['pooled','orientation_oracle']),repeat_predictions_deg=p);print(json.dumps(r,indent=2));print(out)
if __name__=='__main__':main()
