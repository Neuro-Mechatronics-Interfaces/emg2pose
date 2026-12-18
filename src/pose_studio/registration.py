"""Explicit contact geometry and posture-dependent source priors.

No channel count, pitch, layout, anatomical center or posture displacement is
inferred. A pose model requires independent geometry/calibration, not test EMG
or test kinematics. Coordinates are millimeters in a declared common frame.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls


def _ids(ids, name):
    ids=tuple(ids)
    if not ids or any(not isinstance(x,str) or not x.strip() for x in ids) or len(set(ids))!=len(ids):
        raise ValueError(f'{name} must be unique nonempty strings')
    return ids


def _finite(x,shape,name):
    a=np.array(x,dtype=float,copy=True)
    if a.shape!=shape or not np.isfinite(a).all():
        raise ValueError(f'{name}: expected finite array {shape}')
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class RegisteredContacts:
    ids: tuple[str,...]
    xyz_mm: np.ndarray
    frame: str
    provenance: str

    def __post_init__(self):
        object.__setattr__(self,'ids',_ids(self.ids,'contact IDs'))
        object.__setattr__(self,'xyz_mm',_finite(self.xyz_mm,(len(self.ids),3),'contact coordinates'))
        if not self.frame or not self.provenance: raise ValueError('explicit frame and provenance required')
        if len(np.unique(self.xyz_mm,axis=0))!=len(self.ids): raise ValueError('duplicate contact positions')

    def select(self,ids):
        """Subset/reorder AFTER registration; missing channels never move anchors."""
        ids=_ids(ids,'selected contact IDs'); lookup={x:i for i,x in enumerate(self.ids)}
        if set(ids)-set(lookup): raise ValueError('unknown electrode IDs')
        return RegisteredContacts(ids,self.xyz_mm[[lookup[x] for x in ids]],self.frame,self.provenance)

    @classmethod
    def from_strips(cls,layout,*,frame,provenance,**fitting):
        from .geometry import worn_projection
        return cls(layout.ids,worn_projection(layout,**fitting),frame,provenance)


@dataclass(frozen=True)
class SourcePrior:
    """Piecewise linear interpolation of independently specified source segments.

    Each source is represented as a line segment at each measured calibration
    posture. This is a phenomenological geometric kernel, not a volume conductor.
    Source strength has arbitrary calibration units; it is not force or activation.
    """
    names: tuple[str,...]
    posture_deg: np.ndarray
    segments_mm: np.ndarray  # pose, source, endpoint, xyz
    width_mm: np.ndarray     # source-specific decay length
    frame: str
    provenance: str

    def __post_init__(self):
        names=_ids(self.names,'source names');object.__setattr__(self,'names',names)
        p=np.asarray(self.posture_deg,float)
        if p.ndim!=1 or len(p)<1 or not np.isfinite(p).all() or np.any(np.diff(p)<=0): raise ValueError('sorted unique finite posture angles required')
        object.__setattr__(self,'posture_deg',_finite(p,(len(p),),'posture'))
        object.__setattr__(self,'segments_mm',_finite(self.segments_mm,(len(p),len(names),2,3),'source segments'))
        w=_finite(self.width_mm,(len(names),),'width')
        if np.any(w<=0) or not self.frame or not self.provenance: raise ValueError('positive widths and explicit frame/provenance required')
        object.__setattr__(self,'width_mm',w)
        if np.any(np.linalg.norm(self.segments_mm[:,:,1]-self.segments_mm[:,:,0],axis=-1)<=0): raise ValueError('zero length source segment')

    def segments_at(self,angle):
        angle=float(angle);p=self.posture_deg
        if not np.isfinite(angle) or angle<p[0] or angle>p[-1]: raise ValueError('posture outside calibrated range; no extrapolation')
        if len(p)==1:return self.segments_mm[0].copy()
        b=min(np.searchsorted(p,angle,side='right'),len(p)-1);a=b-1
        f=(angle-p[a])/(p[b]-p[a]);return (1-f)*self.segments_mm[a]+f*self.segments_mm[b]

    def matrix(self,contacts,angle):
        if contacts.frame!=self.frame: raise ValueError('contact and source frame mismatch')
        s=self.segments_at(angle);a=s[:,0];v=s[:,1]-a;den=(v*v).sum(axis=1)
        if np.any(den<=1e-12):raise ValueError('interpolated source segment collapsed')
        w=contacts.xyz_mm[:,None,:]-a[None,:,:]
        frac=np.clip(np.einsum('nmi,mi->nm',w,v)/den,0,1)
        d=np.linalg.norm(w-frac[:,:,None]*v,axis=-1)
        return np.exp(-.5*(d/self.width_mm)**2)

    @classmethod
    def read(cls,path):
        d=json.loads(Path(path).read_text());return cls(tuple(d['names']),d['posture_deg'],d['segments_mm'],d['width_mm'],d['frame'],d['provenance'])


def diagnostics(h,rcond=1e-6):
    """Rank/conditioning diagnostic in source space; not proof of physiological identifiability."""
    h=np.asarray(h,float)
    if h.ndim!=2 or not h.size or not np.isfinite(h).all() or not 0<rcond<1: raise ValueError('invalid observation matrix')
    s=np.linalg.svd(h,compute_uv=False);rank=int(np.sum(s>rcond*s[0])) if s[0]>0 else 0
    return {'rank':rank,'sources':h.shape[1],'condition':float(s[0]/s[-1]) if rank==h.shape[1] else None,'singular_values':s.tolist(),'column_norms':np.linalg.norm(h,axis=0).tolist()}


def estimate(features,contacts,prior,posture_deg,*,regularization=.01,noise_floor=None):
    """Bounded-to-nonnegative source estimates and explicit reconstruction residual.

    Uses a linear envelope model, not raw EMG superposition. Noise floor must
    be independently calibrated or zero. Does not normalize each sample.
    """
    e=np.asarray(features,float);p=np.asarray(posture_deg,float);n=len(contacts.ids);m=len(prior.names)
    if e.ndim!=2 or e.shape[1]!=n or not len(e) or p.shape!=(len(e),) or not np.isfinite(e).all() or np.any(e<0) or not np.isfinite(p).all() or not np.isfinite(regularization) or regularization<0:raise ValueError('invalid feature/posture/regularization input')
    floor=np.zeros(n) if noise_floor is None else np.asarray(noise_floor,float)
    if floor.shape!=(n,) or np.any(floor<0) or not np.isfinite(floor).all():raise ValueError('invalid independent noise floor')
    u=np.empty((len(e),m));reconstruction=np.empty_like(e);audit={}
    for angle in np.unique(p):
        ii=np.flatnonzero(p==angle);h=prior.matrix(contacts,angle);A=np.vstack([h,np.sqrt(regularization)*np.eye(m)]);audit[float(angle)]=diagnostics(h)
        for i in ii:
            u[i]=nnls(A,np.r_[e[i]-floor,np.zeros(m)])[0]
        reconstruction[ii]=u[ii]@h.T+floor
    residual=e-reconstruction
    return u,reconstruction,residual,audit


def estimate_recording(prepared, contact_file, prior_file, binding_file, posture_file, output, regularization=.01):
    """Run the observation layer on a private prepared recording.

    The binding explicitly declares recording column order. The posture sidecar
    must have identical timestamps and independently obtained numeric angles.
    No cue-to-angle conversion, test kinematics, or implicit geometry binding.
    """
    prepared=Path(prepared);out=Path(output)
    if out.suffix!='.npz' or out.exists() or out.with_suffix('.json').exists():raise ValueError('new .npz output required; no overwrite')
    c=json.loads(Path(contact_file).read_text());contacts=RegisteredContacts(c['ids'],c['xyz_mm'],c['frame'],c['provenance'])
    from .anatomy import read_prior
    from .orientation import file_sha
    b=json.loads(Path(binding_file).read_text());prior=read_prior(prior_file)
    if not b.get('provenance') or not b.get('recording') or Path(b['recording']).name!=prepared.name:raise ValueError('explicit recording-specific binding and provenance required')
    contacts=contacts.select(b['electrode_ids_in_recording_order'])
    with np.load(prepared,allow_pickle=False) as f:t=f['time'];x=f['emg_rms']
    with np.load(posture_file,allow_pickle=False) as f:
        pt=f['time'];p=f['posture_deg'];valid=f['valid'] if 'valid' in f else np.ones(len(pt),dtype=bool)
    if t.ndim!=1 or not np.array_equal(t,pt) or not np.isfinite(t).all():raise ValueError('posture sidecar must match prepared timestamps exactly')
    pose_meta=json.loads(Path(posture_file).with_suffix('.json').read_text())
    if not pose_meta.get('provenance') or pose_meta.get('frame')!=contacts.frame or pose_meta.get('recording')!=prepared.name:raise ValueError('independent posture provenance, recording and matching frame required')
    if pose_meta.get('prepared_sha256') and pose_meta['prepared_sha256']!=file_sha(prepared):raise ValueError('prepared content hash differs from posture sidecar')
    if valid.dtype!=np.bool_ or valid.shape!=t.shape or p.shape!=t.shape or not valid.any() or not np.isfinite(p[valid]).all() or np.isfinite(p[~valid]).any():raise ValueError('invalid or contradictory posture mask')
    if np.any(np.diff(t)<=0) or x.shape!=(len(t),len(contacts.ids)):raise ValueError('invalid prepared time/features')
    # Reject outside independently calibrated posture support, no extrapolation or silent clipping.
    n_invalid_pose=int((~valid).sum())
    n_outside_support=int((valid & ((p<prior.posture_deg[0]) | (p>prior.posture_deg[-1]))).sum())
    valid=valid & (p>=prior.posture_deg[0]) & (p<=prior.posture_deg[-1])
    if not valid.any():raise ValueError('no posture samples inside source calibration range')
    floor=b.get('independent_noise_floor');uv,yv,rv,audit=estimate(x[valid],contacts,prior,p[valid],regularization=regularization,noise_floor=floor)
    u=np.full((len(t),len(prior.names)),np.nan);y=np.full_like(x,np.nan,dtype=float);r=y.copy();u[valid]=uv;y[valid]=yv;r[valid]=rv
    out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(out,time=t,posture_deg=p,sources=u,reconstructed_features=y,residual=r,valid=valid,source_names=np.array(prior.names),electrode_ids=np.array(contacts.ids))
    meta={'recording':prepared.name,'frame':contacts.frame,'contact_provenance':contacts.provenance,'source_prior_provenance':prior.provenance,'binding_provenance':b['provenance'],'posture_provenance':pose_meta['provenance'],'regularization':regularization,'units':'uncalibrated source amplitude, not muscle force','feature_rmse':float(np.sqrt(np.mean(rv*rv))),'n_valid':int(valid.sum()),'n_total':len(valid),'n_invalid_pose':n_invalid_pose,'n_outside_source_support':n_outside_support,'posture_mode':pose_meta.get('mode','external sidecar; mode unspecified'),'prepared_sha256':file_sha(prepared),'diagnostics':audit}
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2,allow_nan=False));return meta
