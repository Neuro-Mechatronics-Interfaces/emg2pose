"""Prepare paired causal EMG windows and measured joint-angle columns.

Angle names/units and electrode order remain unverified unless supplied by the caller.
The XDF adapter loads complete selected streams, so large recordings need local RAM.
"""
import csv
from pathlib import Path
import numpy as np
from .io import check_time,align,trial_slice,load_xdf_streams,stream_channel_metadata,file_sha256
from .preprocessing import bandpass,rms_windows


PREPARED_SCHEMA_VERSION = 1


def read_trials(path,session):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['session']==session]
    if not rows: raise ValueError('no labels for requested session')
    trials=[]
    for r in rows:
        start,end=float(r['t_on']),float(r['t_off'])
        if not np.isfinite([start,end]).all() or end<=start: raise ValueError('invalid label interval')
        trials.append((str(r['session_trial_idx']),r['gesture'],r['orientation'],start,end))
    trials.sort(key=lambda r:r[3])
    if len({r[0] for r in trials})!=len(trials): raise ValueError('duplicate trial ID')
    if any(a[4]>b[3] for a,b in zip(trials,trials[1:])): raise ValueError('overlapping trials')
    return trials


def paired_windows(t,emg,qt,q,trials,fs,window_ms=100,rate_hz=50,max_angle_gap=.1,settle_ms=100):
    """Filter each contiguous trial block separately, drop startup, align causal RMS endpoint to pose.
    No lag fitting or pose imputation. Keep partial angle observations with an explicit
    per-column mask; original recording column indices are preserved. Gap rejection
    protects temporal alignment. EMG validity remains strict.
    """
    t=check_time(t);qt=check_time(qt);emg=np.asarray(emg);q=np.asarray(q)
    if emg.ndim!=2 or q.ndim!=2 or emg.shape[1]==0 or q.shape[1]==0 or len(emg)!=len(t) or len(q)!=len(qt): raise ValueError('shape mismatch')
    if not (0<rate_hz<=fs and window_ms>0 and settle_ms>=0): raise ValueError('invalid feature settings')
    nwin=round(fs*window_ms/1000);step=round(fs/rate_hz)
    if nwin<1 or step<1: raise ValueError('invalid window or step')
    q=np.where(np.isfinite(q),q,np.nan)
    parts=[]; audit=[]
    for tid,g,o,start,end in trials:
        sl=trial_slice(t,start,end); tt=t[sl]; xx=emg[sl]
        split=np.flatnonzero(np.diff(tt)>2.5/fs)+1
        count=0; rejected=0; partial=0; full=0; no_angles=0; time_gap=0; startup=0; bad_emg=0; short_blocks=0
        for indices in np.split(np.arange(len(tt)),split):
            if len(indices)<nwin:
                short_blocks+=1; continue
            if not np.isfinite(xx[indices]).all():
                bad_emg+=1; continue
            block_t=tt[indices]; block=bandpass(xx[indices],fs)
            time,feat=rms_windows(block,block_t,nwin,step)
            # Remove filter startup and any kinematic samples bridging invalid observations.
            y,valid=align(qt,q,time,max_angle_gap)
            mask=np.isfinite(y)&valid[:,None]
            any_angle=mask.any(axis=1)
            time_gap+=int((~valid).sum())
            no_angles+=int((valid&~any_angle).sum())
            started=time>=block_t[0]+(settle_ms+window_ms)/1000
            startup+=int((valid&any_angle&~started).sum())
            valid &= any_angle&started
            rejected+=int((~valid).sum());count+=int(valid.sum())
            full+=int((valid&mask.all(axis=1)).sum());partial+=int((valid&~mask.all(axis=1)).sum())
            if valid.any(): parts.append((time[valid],feat[valid],y[valid],np.full(valid.sum(),tid),np.full(valid.sum(),g),np.full(valid.sum(),o),mask[valid]))
        audit.append({'trial_id':tid,'gesture':g,'orientation':o,'kept_windows':count,'rejected_windows':rejected,'emg_blocks':len(split)+1,'partial_angle_windows':partial,'full_angle_windows':full,'rejected_no_angles':no_angles,'rejected_time_gap':time_gap,'rejected_startup':startup,'nonfinite_emg_blocks':bad_emg,'short_emg_blocks':short_blocks})
    if not parts: raise ValueError('no valid synchronized windows: '+str({k:sum(a[k] for a in audit) for k in ('rejected_no_angles','rejected_time_gap','rejected_startup','nonfinite_emg_blocks','short_emg_blocks')}))
    keys=('time','emg_rms','angles','trial_id','gesture','orientation','angle_valid')
    return dict(zip(keys,[np.concatenate([p[i] for p in parts],axis=0) for i in range(len(keys))])),audit


def prepare_xdf(xdf,labels,session,output,emg_stream='OpenEphys_EMG',angle_stream='StereoHandTracker_Angles',subject=None):
    import json,re
    if not subject:
        match=re.search(r'(?i)(sub-[a-z0-9]+)',Path(xdf).name)
        if not match:raise ValueError('provide --subject explicitly for filenames without a subject ID')
        subject=match.group(1)
    xdf, labels = Path(xdf).resolve(), Path(labels).resolve()
    source_sha256, labels_sha256 = file_sha256(xdf), file_sha256(labels)
    streams=load_xdf_streams(xdf,[emg_stream,angle_stream]);t,x,info=streams[emg_stream];qt,q,qi=streams[angle_stream]
    fs=float(info['nominal_srate'][0]);effective=float(1/np.median(np.diff(t)))
    if abs(effective/fs-1)>.02: raise ValueError('effective sample rate differs from nominal by >2%; audit recording')
    data,audit=paired_windows(t,x,qt,q,read_trials(labels,session),fs)
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,**data)
    out.with_suffix('.json').write_text(json.dumps({
        'prepared_schema_version': PREPARED_SCHEMA_VERSION,
        'source': str(xdf), 'source_sha256': source_sha256,
        'labels': str(labels), 'labels_sha256': labels_sha256,
        'session': session, 'subject': subject, 'emg_stream': emg_stream, 'angle_stream': angle_stream,
        'nominal_fs': fs, 'effective_fs': effective, 'angle_columns': q.shape[1],
        'angle_validity_policy': 'retain windows with at least one finite angle; original indices preserved; missing values NaN',
        'angle_valid_counts': data['angle_valid'].sum(axis=0).tolist(),
        'angle_valid_fraction': data['angle_valid'].mean(axis=0).tolist(),
        'angle_channel_metadata': stream_channel_metadata(qi), 'emg_channel_metadata': stream_channel_metadata(info),
        'angle_units': 'unverified: inspect stream metadata and calibration',
        'window_ms': 100, 'feature_rate_target_hz': 50, 'audit': audit,
    }, indent=2), encoding='utf-8')
    return data,audit
