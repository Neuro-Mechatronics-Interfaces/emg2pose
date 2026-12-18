"""Explicitly calibrated quaternion orientation. No implicit anatomical axes or units."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .io import check_time, load_xdf_streams


def read_quaternions(values, order, direction):
    q = np.asarray(values, float)
    if q.ndim != 2 or q.shape[1] != 4 or order not in ('xyzw','wxyz') or direction not in ('sensor_to_world','world_to_sensor'):
        raise ValueError('explicit quaternion convention and four columns required')
    if order == 'wxyz': q = q[:, [1,2,3,0]]
    norm = np.linalg.norm(q, axis=1)
    valid = np.isfinite(q).all(axis=1) & (np.abs(norm-1) <= .05)
    out = np.full_like(q, np.nan)
    out[valid] = q[valid] / norm[valid,None]
    if direction == 'world_to_sensor': out[:, :3] *= -1
    return out, valid


def interpolate(t, q, target, max_gap):
    """Shortest-arc SLERP, never bridge invalid samples or unsupported gaps."""
    t = check_time(t); target = check_time(target); q = np.asarray(q,float)
    if q.shape != (len(t),4) or not np.isfinite(max_gap) or max_gap <= 0:
        raise ValueError('invalid quaternion stream or gap limit')
    valid_q = np.isfinite(q).all(axis=1) & np.isclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
    out = np.full((len(target),4),np.nan)
    j = np.searchsorted(t,target); b = np.clip(j,0,len(t)-1); a = np.clip(j-1,0,len(t)-1)
    exact = (t[b] == target) & valid_q[b]
    out[exact] = q[b[exact]]
    inside = (~exact)&(target>t[0])&(target<t[-1])&(t[b]-t[a]<=max_gap)&valid_q[a]&valid_q[b]&(t[b]!=target)
    # Batch quaternion SLERP, sign-align endpoints to avoid antipodal artifacts.
    idx=np.flatnonzero(inside)
    if len(idx):
        u=q[a[idx]]; v=q[b[idx]].copy(); dot=np.einsum('ij,ij->i',u,v)
        v[dot<0]*=-1; dot=np.clip(np.abs(dot),0,1)
        # At exactly 180 degrees, interpolation direction is ambiguous: reject.
        good=dot>1e-8; idx=idx[good]; u=u[good]; v=v[good]; dot=dot[good]
        f=(target[idx]-t[a[idx]])/(t[b[idx]]-t[a[idx]])
        ang=np.arccos(dot); near=ang<1e-6; z=np.empty_like(u)
        z[near]=(1-f[near,None])*u[near]+f[near,None]*v[near]
        k=~near; z[k]=(np.sin((1-f[k])*ang[k])/np.sin(ang[k]))[:,None]*u[k]+(np.sin(f[k]*ang[k])/np.sin(ang[k]))[:,None]*v[k]
        out[idx]=z/np.linalg.norm(z,axis=1)[:,None]
    return out,np.isfinite(out).all(axis=1)


def _axis(axis):
    a=np.asarray(axis,float)
    if a.shape!=(3,) or not np.isfinite(a).all() or np.linalg.norm(a)<1e-8: raise ValueError('explicit calibrated axis required')
    return a/np.linalg.norm(a)


def swing_twist(q, axis):
    """R = swing * twist, twist axis in the reference coordinate frame.
    Principal signed angles only. At singular decomposition return NaN.
    """
    a=_axis(axis); q=np.asarray(q,float); n=len(q)
    if q.shape!=(n,4) or not np.isfinite(q).all() or not np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-6):raise ValueError('unit xyzw quaternions required')
    proj=q[:,:3]@a; w=q[:,3]; norm=np.hypot(proj,w); valid=norm>1e-8
    angle=np.full(n,np.nan); swing=np.full(n,np.nan)
    angle[valid]=(np.degrees(2*np.arctan2(proj[valid],w[valid]))+180)%360-180
    swing[valid]=np.degrees(2*np.arccos(np.clip(norm[valid],0,1)))
    return angle,swing


@dataclass(frozen=True)
class Calibration:
    mode: str
    axis_reference: tuple
    positive_sign: int
    neutral_start: float
    neutral_end: float
    max_gap_s: float
    max_neutral_spread_deg: float
    max_swing_deg: float
    min_deg: float
    max_deg: float
    frame: str
    provenance: str
    def __post_init__(self):
        if self.mode not in ('upper_arm_reference','fixed_reference_estimate'):raise ValueError('two sleeve IMUs are not an upper-arm reference')
        _axis(self.axis_reference)
        if self.positive_sign not in (-1,1) or not self.frame or not self.provenance: raise ValueError('explicit sign, frame, provenance required')
        vals=[self.neutral_start,self.neutral_end,self.max_gap_s,self.max_neutral_spread_deg,self.max_swing_deg,self.min_deg,self.max_deg]
        if not np.isfinite(vals).all() or self.neutral_end<=self.neutral_start or self.max_gap_s<=0 or not 0<self.max_neutral_spread_deg<180 or not 0<self.max_swing_deg<180 or not -180<self.min_deg<0<self.max_deg<180:raise ValueError('invalid calibration limits')


def _relative(q, parent):
    r=Rotation.from_quat(q)
    return r if parent is None else Rotation.from_quat(parent).inv()*r


def calibrate(t, q, target, cfg, *, parent_time=None, parent_q=None):
    """Measure twist from neutral. Parent reference is independently mounted upper arm.
    Fixed reference estimates require independently documented immobilized parent.
    Axis is expressed in parent sensor coordinates (or world for fixed reference).
    A common moving world reference cancels with a parent IMU.
    """
    t=check_time(t);target=check_time(target);q=np.asarray(q,float)
    if q.shape!=(len(t),4):raise ValueError('quaternion shape mismatch')
    if cfg.mode=='upper_arm_reference' and (parent_time is None or parent_q is None):raise ValueError('upper arm reference stream required')
    if cfg.mode=='fixed_reference_estimate' and (parent_time is not None or parent_q is not None):raise ValueError('unexpected parent in fixed-reference mode')
    if cfg.neutral_start<t[0] or cfg.neutral_end>t[-1]:raise ValueError('neutral interval outside stream')
    if parent_time is not None and (cfg.neutral_start<parent_time[0] or cfg.neutral_end>parent_time[-1]):raise ValueError('neutral interval outside parent stream')
    nt=t[(t>=cfg.neutral_start)&(t<=cfg.neutral_end)]
    if len(nt)<3 or np.max(np.diff(nt))>cfg.max_gap_s:raise ValueError('insufficient neutral calibration coverage')
    def sample(ts):
        f,ok=interpolate(t,q,ts,cfg.max_gap_s);p=None
        if parent_time is not None:
            p,pk=interpolate(parent_time,parent_q,ts,cfg.max_gap_s);ok &= pk
        return f,p,ok
    f,p,ok=sample(nt)
    if not ok.all():raise ValueError('invalid neutral calibration samples')
    neutral_samples=_relative(f,p);zero=neutral_samples.mean();spread=float(np.degrees((neutral_samples*zero.inv()).magnitude()).max())
    if spread>cfg.max_neutral_spread_deg:raise ValueError('unstable neutral calibration')
    f,p,ok=sample(target);angle=np.full(len(target),np.nan);swing=angle.copy()
    if ok.any():
        delta=_relative(f[ok],None if p is None else p[ok])*zero.inv()
        angle[ok],swing[ok]=swing_twist(delta.as_quat(),cfg.axis_reference);angle*=cfg.positive_sign
    valid=ok&np.isfinite(angle)&(swing<=cfg.max_swing_deg)&(angle>=cfg.min_deg)&(angle<=cfg.max_deg)
    return {'time':target,'posture_deg':np.where(valid,angle,np.nan),'raw_twist_deg':angle,'swing_deg':swing,'valid':valid}, {'mode':cfg.mode,'frame':cfg.frame,'provenance':cfg.provenance,'neutral_spread_deg':spread,'neutral_samples':len(nt),'n_valid':int(valid.sum()),'n_total':len(valid),'positive_sign':cfg.positive_sign,'axis_reference':_axis(cfg.axis_reference).tolist(),'angle_convention':'principal signed twist relative to neutral; not full wrist orientation','interpolation':'offline SLERP uses future bracketing samples; not a causal real-time decoder'}


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def calibrate_recording(prepared,xdf,config,output):
    """Load only named IMU streams. Save validity mask; invalid poses are never invented."""
    prepared=Path(prepared);xdf=Path(xdf);out=Path(output);config=Path(config)
    if out.suffix!='.npz' or out.exists() or out.with_suffix('.json').exists():raise ValueError('new NPZ output required')
    cfg=json.loads(config.read_text());cal=Calibration(**cfg['calibration']);meta=json.loads(prepared.with_suffix('.json').read_text())
    if Path(meta['source']).resolve()!=xdf.resolve():raise ValueError('prepared recording source does not match supplied XDF')
    f=cfg['forearm'];p=cfg.get('parent')
    if p and p['stream']==f['stream']:raise ValueError('parent and forearm streams must differ')
    if p and p.get('mount')!='upper_arm':raise ValueError('parent must be independently mounted on upper arm')
    if f.get('mount')!='forearm':raise ValueError('explicit forearm mounting required')
    if cal.mode=='fixed_reference_estimate' and not cfg.get('fixed_reference_evidence'):raise ValueError('document independent evidence for a fixed reference')
    if 'REPLACE' in cal.frame or 'EXAMPLE ONLY' in cal.provenance or 'REPLACE' in f['stream'] or (p and 'REPLACE' in p['stream']):raise ValueError('replace example configuration placeholders with verified calibration')
    streams=load_xdf_streams(xdf,[f['stream']]+([p['stream']] if p else []))
    def get(s):
        t,q,_=streams[s['stream']];cols=s.get('columns')
        if not isinstance(cols,list) or len(cols)!=4 or len(set(cols))!=4 or any(type(i)!=int or not 0<=i<q.shape[1] for i in cols):raise ValueError('explicit distinct quaternion columns required')
        return t,read_quaternions(q[:,cols],s['order'],s['direction'])[0]
    t,q=get(f);pt,pq=get(p) if p else (None,None)
    with np.load(prepared,allow_pickle=False) as z:target=z['time']
    data,audit=calibrate(t,q,target,cal,parent_time=pt,parent_q=pq)
    audit.update({'recording':prepared.name,'prepared_sha256':file_sha(prepared),'configuration_sha256':file_sha(config),'forearm_stream':f['stream'],'parent_stream':p['stream'] if p else None,'invalid_policy':'NaN posture, explicit valid mask; estimator excludes invalid rows'})
    out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(out,**data);out.with_suffix('.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return audit


def sleeve_agreement(t_a,q_a,t_b,q_b,target,neutral_start,neutral_end,max_gap):
    """Two same-sleeve IMUs: relative orientation change, NOT anatomical twist.
    A changing relative rotation can indicate motion, local sleeve deformation,
    sensor drift, or a combination; this metric cannot distinguish them.
    """
    target=check_time(target);t_a=check_time(t_a);t_b=check_time(t_b)
    if not np.isfinite([neutral_start,neutral_end,max_gap]).all() or neutral_end<=neutral_start or neutral_start<max(t_a[0],t_b[0]) or neutral_end>min(t_a[-1],t_b[-1]):raise ValueError('invalid neutral interval')
    nt=t_a[(t_a>=neutral_start)&(t_a<=neutral_end)]
    if len(nt)<3 or np.max(np.diff(nt))>max_gap:raise ValueError('insufficient neutral samples')
    def pair(ts):
        a,av=interpolate(t_a,q_a,ts,max_gap);b,bv=interpolate(t_b,q_b,ts,max_gap);return a,b,av&bv
    a,b,ok=pair(nt)
    if not ok.all():raise ValueError('invalid neutral samples')
    zero=(Rotation.from_quat(a).inv()*Rotation.from_quat(b)).mean()
    a,b,valid=pair(target);delta=np.full(len(target),np.nan)
    if valid.any():delta[valid]=np.degrees((Rotation.from_quat(a[valid]).inv()*Rotation.from_quat(b[valid])*zero.inv()).magnitude())
    return {'time':target,'relative_change_deg':delta,'valid':valid}
