"""Inventory XDF stream headers and optionally export selected IMU streams unchanged.
Does not infer quaternion order, units, sensor mounting or anatomy from channel count.
"""
import argparse,json,os
from pathlib import Path
import numpy as np

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--data-root',default=os.getenv('DATA_ROOT'));a.add_argument('--results-root',default=os.getenv('RESULTS_ROOT'));a.add_argument('--subject',default='sub-001');a.add_argument('--session',default='ses-008');a.add_argument('--streams',nargs='+',help='exact stream names to export; omit for inventory only');args=a.parse_args()
    if not args.data_root or not args.results_root:a.error('provide roots')
    root=Path(args.data_root).resolve(); outroot=Path(args.results_root).resolve();
    if outroot==root or root in outroot.parents:a.error('output must be outside raw data')
    hits=list((root/args.subject/args.session).glob(f'{args.subject}_{args.session}_task-emg2hand_run-001_*.xdf'))
    if len(hits)!=1:a.error('expected one matching recording')
    import pyxdf
    p=outroot/'processed'/f'{args.subject}_{args.session}_aux_streams.json'; p.parent.mkdir(parents=True,exist_ok=True)
    report=dict(source=str(hits[0]),streams=pyxdf.resolve_streams(str(hits[0])))
    print(json.dumps(report,indent=2,default=str))
    if args.streams:
        from emg2hand.io import load_xdf_streams
        if any('emg' in name.lower() or 'landmark' in name.lower() or 'angle' in name.lower() for name in args.streams):a.error('select auxiliary streams only')
        npz=p.with_suffix('.npz'); p=p.with_name(p.stem+'_export.json')
        if p.exists() or npz.exists():a.error('export exists')
        streams=load_xdf_streams(hits[0],args.streams); arrays={}; report['exported']=[]
        for i,(name,(t,x,info)) in enumerate(streams.items()):
            if not np.issubdtype(x.dtype,np.number):raise ValueError('only numerical auxiliary streams supported')
            arrays[f'time_{i}']=t;arrays[f'values_{i}']=x;report['exported'].append(dict(index=i,name=name,shape=list(x.shape),info=info))
        np.savez_compressed(npz,**arrays)
    with p.open('x',encoding='utf8') as f:json.dump(report,f,indent=2,default=str)
    print(p)
if __name__=='__main__':main()
