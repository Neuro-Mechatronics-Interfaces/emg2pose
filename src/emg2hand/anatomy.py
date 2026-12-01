"""Curated muscle-belly centerlines sampled in the registered sleeve frame.
Mechanical tendon paths are NOT electrical sources. No automatic belly inference.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from .registration import _ids, _finite, SourcePrior


@dataclass(frozen=True)
class PolylinePrior:
    names: tuple
    posture_deg: np.ndarray
    paths_mm: tuple  # one (pose, points, xyz) per named source; variable point counts
    width_mm: np.ndarray
    frame: str
    provenance: str

    def __post_init__(self):
        names=_ids(self.names,'source names');object.__setattr__(self,'names',names)
        a=np.asarray(self.posture_deg,float)
        if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or np.any(np.diff(a)<=0):raise ValueError('sorted finite posture knots required')
        object.__setattr__(self,'posture_deg',_finite(a,a.shape,'postures'))
        if len(self.paths_mm)!=len(names):raise ValueError('one path per source required')
        paths=[]
        for name,path in zip(names,self.paths_mm):
            p=np.asarray(path,float)
            if p.ndim!=3 or p.shape[0]!=len(a) or p.shape[1]<2 or p.shape[2]!=3:raise ValueError(f'{name}: at least two ordered points per posture')
            p=_finite(p,p.shape,name)
            if np.any(np.linalg.norm(np.diff(p,axis=1),axis=-1)<=1e-8):raise ValueError(f'{name}: collapsed path segment')
            paths.append(p)
        object.__setattr__(self,'paths_mm',tuple(paths));w=_finite(self.width_mm,(len(names),),'width')
        if np.any(w<=0) or not self.frame or not self.provenance:raise ValueError('positive width and explicit frame/provenance required')
        object.__setattr__(self,'width_mm',w)

    def paths_at(self,angle):
        angle=float(angle);p=self.posture_deg
        if not np.isfinite(angle) or not p[0]<=angle<=p[-1]:raise ValueError('posture outside calibrated range; no extrapolation')
        if len(p)==1:return tuple(x[0].copy() for x in self.paths_mm)
        b=min(np.searchsorted(p,angle,side='right'),len(p)-1);a=b-1;f=(angle-p[a])/(p[b]-p[a]);return tuple((1-f)*x[a]+f*x[b] for x in self.paths_mm)

    def matrix(self,contacts,angle):
        if contacts.frame!=self.frame:raise ValueError('contact and source frame mismatch')
        h=[]
        for path,width in zip(self.paths_at(angle),self.width_mm):
            v=np.diff(path,axis=0);den=np.einsum('ij,ij->i',v,v)
            if np.any(den<=1e-12):raise ValueError('collapsed interpolated segment')
            w=contacts.xyz_mm[:,None,:]-path[:-1][None,:,:]
            f=np.clip(np.einsum('nki,ki->nk',w,v)/den,0,1)
            dist2=np.min(np.sum((w-f[:,:,None]*v)**2,axis=-1),axis=1)
            h.append(np.exp(-.5*dist2/width**2))
        return np.column_stack(h)

    @classmethod
    def read(cls,path):
        d=json.loads(Path(path).read_text())
        if d.get('kind')!='curated_belly_polylines' or d.get('units')!='mm':raise ValueError('explicit curated belly path kind and mm units required')
        for s in d['sources']:
            if not s.get('anatomical_provenance') or s.get('region')!='muscle_belly':raise ValueError('each path must be explicitly curated as a muscle belly; never use entire tendon')
        return cls(tuple(s['name'] for s in d['sources']),d['posture_deg'],tuple(s['paths_mm'] for s in d['sources']),[s['width_mm'] for s in d['sources']],d['frame'],d['provenance'])


def read_prior(path):
    d=json.loads(Path(path).read_text())
    if d.get('kind')=='curated_belly_polylines':return PolylinePrior.read(path)
    if 'kind' in d and d['kind']!='segment_prior':raise ValueError('unknown source prior kind')
    return SourcePrior.read(path)


def transform_points(points,rotation,translation):
    """Rigid transform of row-vector points; require proper orthonormal rotation."""
    p=np.asarray(points,float);r=np.asarray(rotation,float);t=np.asarray(translation,float)
    if p.ndim!=2 or p.shape[1]!=3 or r.shape!=(3,3) or t.shape!=(3,) or not all(np.isfinite(a).all() for a in (p,r,t)) or not np.allclose(r.T@r,np.eye(3),atol=1e-7) or not np.isclose(np.linalg.det(r),1,atol=1e-7):raise ValueError('finite points and proper rigid transform required')
    return p@r.T+t


@dataclass(frozen=True)
class SourceActuatorMap:
    """Explicit calibrated nonnegative mapping. Observation-only sources retained.
    Unobserved actuators must be independently supplied, never silently zeroed.
    """
    sources: tuple
    actuators: tuple
    weights: np.ndarray # actuator x source
    observation_only: tuple
    unobserved_actuators: tuple
    provenance: str
    def __post_init__(self):
        s=_ids(self.sources,'sources');a=_ids(self.actuators,'actuators');w=_finite(self.weights,(len(a),len(s)),'weights')
        object.__setattr__(self,'sources',s);object.__setattr__(self,'actuators',a);object.__setattr__(self,'weights',w)
        if np.any(w<0) or not self.provenance:raise ValueError('nonnegative calibrated weights and provenance required')
        if len(set(self.observation_only))!=len(self.observation_only) or set(self.observation_only)!={s[i] for i in range(len(s)) if not w[:,i].any()}:raise ValueError('explicit observation-only sources must match zero columns')
        if len(set(self.unobserved_actuators))!=len(self.unobserved_actuators) or set(self.unobserved_actuators)!={a[i] for i in range(len(a)) if not w[i].any()}:raise ValueError('explicit unobserved actuators must match zero rows')
    def predict(self,source_amplitude,*,latent_excitation=None):
        x=np.asarray(source_amplitude,float)
        if x.ndim!=2 or x.shape[1]!=len(self.sources) or not np.isfinite(x).all() or np.any(x<0):raise ValueError('invalid source amplitude')
        y=x@self.weights.T;ii=[self.actuators.index(a) for a in self.unobserved_actuators]
        if ii:
            z=np.asarray(latent_excitation,float)
            if z.shape!=(len(x),len(ii)) or not np.isfinite(z).all() or np.any((z<0)|(z>1)):raise ValueError('explicit latent or independently estimated excitation required for all unobserved actuators')
            y[:,ii]=z
        elif latent_excitation is not None:raise ValueError('unexpected latent excitation')
        return np.clip(y,0,1), {'clipped_fraction':float(np.mean(y>1)),'unobserved_actuators':list(self.unobserved_actuators),'observation_only':list(self.observation_only),'provenance':self.provenance}
