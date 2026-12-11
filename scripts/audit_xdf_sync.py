"""Read-only audit of EMG2Hand v0.4 synchronization rejection gates.
Copy into scripts/ and run from the installed EMG2Hand environment.
No signal arrays or subject motion samples are written.
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from emg2hand.dataset import read_trials
from emg2hand.io import align, load_xdf_streams, stream_channel_metadata


def describe(t, x, info):
    dt = np.diff(t)
    # Bound temporary memory while checking all samples.
    finite = np.zeros(x.shape[1], dtype=np.int64)
    complete = 0
    for i in range(0, len(x), 16384):
        mask = np.isfinite(x[i:i+16384])
        finite += mask.sum(axis=0)
        complete += int(mask.all(axis=1).sum())
    meta = stream_channel_metadata(info)
    def field(i, key):
        val = meta[i].get(key) if i < len(meta) and isinstance(meta[i], dict) else None
        return val[0] if isinstance(val, list) and val else val
    return dict(samples=len(t), columns=x.shape[1], start=float(t[0]), end=float(t[-1]),
                nominal_fs=float(info['nominal_srate'][0]), median_interval_s=float(np.median(dt)),
                interval_p99_s=float(np.quantile(dt,.99)), largest_gap_s=float(dt.max()),
                complete_rows=int(complete), channels=[dict(index=i,label=field(i,'label'),unit=field(i,'unit'),
                finite_samples=int(n),finite_fraction=round(float(n/len(t)),6)) for i,n in enumerate(finite)])


def audit(t, x, qt, q, trials, fs):
    nwin, step = round(fs*.1), round(fs/50)
    counts = Counter(); col_finite = np.zeros(q.shape[1], dtype=np.int64)
    bad_emg = np.zeros(x.shape[1], dtype=np.int64)
    details = []
    for tid,g,o,start,end in trials:
        c=Counter(); c['trials']=1
        if start < t[0] or end > t[-1]:
            c['trials_outside_emg']=1
        else:
            a,b = np.searchsorted(t,[start,end]); tt=t[a:b]; xx=x[a:b]
            cuts=np.flatnonzero(np.diff(tt)>2.5/fs)+1
            for idx in np.split(np.arange(len(tt)),cuts):
                c['blocks']+=1
                if len(idx)<nwin:
                    c['short_blocks']+=1; continue
                bt=tt[idx]; finite=np.isfinite(xx[idx]);
                ends=np.arange(nwin,len(bt)+1,step); target=bt[ends-1]
                c['candidate_windows']+=len(target)
                if not finite.all():
                    c['nonfinite_emg_blocks']+=1; c['windows_discarded_nonfinite_emg_block']+=len(target)
                    bad_emg += (~finite).sum(axis=0); continue
                y, valid=align(qt,q,target,.1)
                c['windows_after_emg_gate']+=len(target)
                c['windows_outside_angle_range']+=int(((target<qt[0])|(target>qt[-1])).sum())
                c['windows_rejected_angle_time_or_gap']+=int((~valid).sum())
                c['windows_after_angle_time_gate']+=int(valid.sum())
                col_finite += np.isfinite(y[valid]).sum(axis=0)
                full=valid & np.isfinite(y).all(axis=1)
                c['windows_rejected_nonfinite_angles']+=int((valid & ~full).sum())
                c['windows_after_angle_finite_gate']+=int(full.sum())
                keep=full & (target>=bt[0]+.2)
                c['windows_rejected_startup']+=int((full & ~keep).sum())
                c['kept_windows']+=int(keep.sum())
        counts.update(c); details.append(dict(trial_id=tid, **c))
    return dict(gates=dict(counts), emg_nonfinite_samples_in_rejected_blocks=bad_emg.tolist(),
                angle_finite_counts_after_time_gate=col_finite.tolist(),
                trials_with_kept_windows=sum(d.get('kept_windows',0)>0 for d in details), trial_details=details)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-root',default=os.environ.get('DATA_ROOT')); ap.add_argument('--subject',default='sub-001'); ap.add_argument('--session',default='ses-008'); ap.add_argument('--output',required=True); args=ap.parse_args()
    if not args.data_root: ap.error('provide --data-root or set DATA_ROOT')
    root=Path(args.data_root).resolve(); folder=root/args.subject
    files=sorted((folder/args.session).glob(f'{args.subject}_{args.session}_task-emg2hand_run-001_*.xdf'))
    if len(files)!=1: ap.error(f'expected one recording, found {len(files)}')
    labels=folder/'labels'/f'trial_labels_{args.session}.csv'
    out=Path(args.output).resolve()
    if out==root or root in out.parents: ap.error('output must be outside raw Data')
    print('Loading synchronized streams...',flush=True)
    streams=load_xdf_streams(files[0],['OpenEphys_EMG','StereoHandTracker_Angles'])
    t,x,info=streams['OpenEphys_EMG']; qt,q,qi=streams['StereoHandTracker_Angles']
    print('Auditing channels and rejection gates...',flush=True)
    report=dict(subject=args.subject,session=args.session,emg=describe(t,x,info),angles=describe(qt,q,qi))
    report['rejection_audit']=audit(t,x,qt,q,read_trials(labels,args.session),float(info['nominal_srate'][0]))
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report['rejection_audit']['gates'],indent=2))
    print('Angle columns not always finite:',[(a['index'],a['label'],a['finite_fraction']) for a in report['angles']['channels'] if a['finite_samples']!=report['angles']['samples']])
    print('EMG columns not always finite:',[(a['index'],a['label'],a['finite_fraction']) for a in report['emg']['channels'] if a['finite_samples']!=report['emg']['samples']])
    print('Audit saved:',out)

if __name__=='__main__': main()
