"""Read-only raw dataset planning and compact private feature export."""
from pathlib import Path
import json,re
from .dataset import prepare_xdf


def plan(root,subject,sessions,run='run-001'):
    root=Path(root).resolve(strict=True);folder=root/subject
    if not folder.is_dir():raise ValueError(f'no subject directory {folder}')
    results=[]
    for session in sessions:
        label=folder/'labels'/f'trial_labels_{session}.csv'
        prefix=f'{subject}_{session}_task-emg2hand_{run}_'.casefold()
        hits=sorted(p for p in folder.rglob('*.xdf') if p.name.casefold().startswith(prefix))
        result={'subject':subject,'session':session,'labels':str(label),'candidate_xdf':[str(p) for p in hits],'candidate_bytes':[p.stat().st_size for p in hits]}
        result['status']='ready' if len(hits)==1 and label.is_file() else 'ambiguous recording' if len(hits)>1 else 'missing recording' if not hits else 'missing labels'
        results.append(result)
    return results


def prepare_batch(root,subject,sessions,out_dir,run='run-001',execute=False,emg_stream='OpenEphys_EMG',angle_stream='StereoHandTracker_Angles'):
    rows=plan(root,subject,sessions,run)
    if not execute:return rows
    out=Path(out_dir).resolve();raw=Path(root).resolve()
    if out==raw or raw in out.parents:raise ValueError('output must be outside raw Data root')
    out.mkdir(parents=True,exist_ok=True)
    for row in rows:
        if row['status']!='ready':continue
        session=row['session'];p=out/f'{subject}_{session}_{run}_prepared.npz';row['output']=str(p)
        if p.exists() or p.with_suffix('.json').exists():row['status']='skipped existing output';continue
        try:
            data,audit=prepare_xdf(row['candidate_xdf'][0],row['labels'],session,p,emg_stream=emg_stream,angle_stream=angle_stream,subject=subject)
            row['status']='prepared';row['windows']=len(data['time']);row['angle_columns']=data['angles'].shape[1];row['size_bytes']=p.stat().st_size;row['angle_valid_counts']=data['angle_valid'].sum(axis=0).tolist();row['angle_columns_without_data']=[i for i,n in enumerate(row['angle_valid_counts']) if n==0]
            del data,audit
        except Exception as exc:row['status']='failed';row['error']=f'{type(exc).__name__}: {exc}'
    # Audit stays external and private.
    (out/f'{subject}_{run}_batch_audit.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    return rows
