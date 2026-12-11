"""Explicit stream selection, timebase checks and read-only dataset discovery."""
import hashlib
from pathlib import Path
import numpy as np

def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def discover(root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir(): raise ValueError("data root must be a directory")
    return sorted(root.rglob('*.xdf'))

def check_time(t):
    t=np.asarray(t,dtype=float)
    if t.ndim != 1 or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('timestamps must be finite and strictly increasing')
    return t

def align(t,x,target,max_gap):
    """Linear interpolation, no extrapolation or interpolation across large gaps."""
    t=check_time(t); target=np.asarray(target,dtype=float); x=np.asarray(x,dtype=float)
    if x.ndim!=2 or len(x)!=len(t) or max_gap<=0: raise ValueError('invalid shape or max_gap')
    j=np.searchsorted(t,target); a=np.clip(j-1,0,len(t)-1); b=np.clip(j,0,len(t)-1)
    exact=(t[b]==target)
    valid=(target>=t[0])&(target<=t[-1])&((t[b]-t[a]<=max_gap)|exact)
    result=np.column_stack([np.interp(target,t,x[:,i]) for i in range(x.shape[1])]);result[~valid]=np.nan
    return result,valid

def load_xdf_streams(path,names):
    """Load selected streams in a single pass using a shared XDF clock correction."""
    import pyxdf
    meta=pyxdf.resolve_streams(str(path)); selection=[]
    for name in names:
        matches=[m for m in meta if m['name']==name]
        if len(matches)!=1:raise ValueError(f'expected exactly one stream named {name!r}')
        selection.append({'stream_id':matches[0]['stream_id']})
    streams,_=pyxdf.load_xdf(str(path),select_streams=selection,synchronize_clocks=True,dejitter_timestamps=True)
    result={}
    for s in streams:
        name=s['info']['name'][0];t=check_time(s['time_stamps']);x=np.asarray(s['time_series'])
        if len(x)!=len(t): raise ValueError('stream shape mismatch')
        if name in result:raise ValueError('duplicate stream returned')
        result[name]=(t,x,s['info'])
    if set(result)!=set(names):raise ValueError('stream selection failed')
    return result


def load_xdf(path,stream_name):
    return load_xdf_streams(path,[stream_name])[stream_name]


def stream_channel_metadata(info):
    """Preserve actual channel descriptor dictionaries, never infer units/names."""
    try:return info['desc'][0]['channels'][0]['channel']
    except (KeyError,IndexError,TypeError):return []


def trial_slice(t,start,end):
    t=check_time(t)
    if not np.isfinite([start,end]).all() or start>=end or start<t[0] or end>t[-1]:
        raise ValueError('trial outside recording or invalid interval')
    a,b=np.searchsorted(t,[start,end]);
    if b<=a: raise ValueError('empty trial')
    return slice(a,b)
