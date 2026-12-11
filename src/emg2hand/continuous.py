"""Trial-disjoint continuous decoding, with a deliberately reduced-order dynamics baseline.

The physics controls are abstract signed joint drives, NOT named-muscle estimates.
The simulator receives no measured states after initialization (or none at all in
rest-initialized mode). Only training trajectories are differentiated for pseudo-labels.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from sklearn.model_selection import GroupKFold
from .decoders import baseline, synergy_decoder

JOINTS = ('wrist_flexion', 'index_mcp_flexion', 'index_pip_flexion')

@dataclass(frozen=True)
class Dynamics:
    # Illustrative reduced-order constants, deliberately not subject-specific.
    inertia: tuple = (.015, .0018, .0010)
    damping: tuple = (.18, .030, .018)
    stiffness: tuple = (.60, .15, .09)
    max_torque: tuple = (2.5, .55, .32)
    activation_tau: float = .06

    def __post_init__(self):
        for x in (self.inertia,self.damping,self.stiffness,self.max_torque):
            if len(x)!=3 or not np.isfinite(x).all() or np.any(np.array(x)<=0):
                raise ValueError('three positive finite constants required per property')
        if not np.isfinite(self.activation_tau) or self.activation_tau<=0: raise ValueError('invalid time constant')

    def simulate(self,t,drive,q0=None):
        t=np.asarray(t,float);drive=np.asarray(drive,float)
        if t.ndim!=1 or len(t)<1 or drive.shape!=(len(t),3) or not np.isfinite(t).all() or not np.isfinite(drive).all() or np.any(np.diff(t)<=0): raise ValueError('invalid time or drive')
        u=np.clip(drive,-1,1);q=np.zeros(3) if q0 is None else np.asarray(q0,float).copy()
        if q.shape!=(3,) or not np.isfinite(q).all(): raise ValueError('invalid initial position')
        v=np.zeros(3);a=np.zeros((2,3));inertia=np.array(self.inertia);b=np.array(self.damping);k=np.array(self.stiffness);max_tau=np.array(self.max_torque)
        angles=np.empty_like(u);act=np.empty((len(t),2,3));torque=np.empty_like(u);angles[0]=q;act[0]=a;torque[0]=0
        for i,span in enumerate(np.diff(t),1):
            if span>.1: raise ValueError('split recording gaps before simulation')
            n=int(np.ceil(span/.002));dt=span/n;w=-np.expm1(-dt/self.activation_tau)
            target=np.stack([np.maximum(u[i-1],0),np.maximum(-u[i-1],0)])
            for _ in range(n):
                a+=w*(target-a);tau=max_tau*(a[0]-a[1]);v+=dt*(tau-b*v-k*q)/inertia;q+=dt*v
            angles[i]=q;act[i]=a;torque[i]=tau
        return angles,act,torque

    def pseudo_drive(self,t,q):
        """Approximate training-only signed excitation via inverse dynamics.
        Smoothed derivatives assume near-uniform feature sampling; reject gaps.
        """
        t=np.asarray(t,float);q=np.asarray(q,float);dt=np.median(np.diff(t));
        if len(t)<9 or not np.isfinite(q).all() or np.any(np.abs(np.diff(t)-dt)>.12*dt): raise ValueError('need >=9 uniformly sampled training windows')
        win=min(len(t) if len(t)%2 else len(t)-1,max(9,int(round(.25/dt))|1));poly=3
        qs=savgol_filter(q,win,poly,axis=0);v=savgol_filter(q,win,poly,deriv=1,delta=dt,axis=0);acc=savgol_filter(q,win,poly,deriv=2,delta=dt,axis=0)
        torque=(np.array(self.inertia)*acc+np.array(self.damping)*v+np.array(self.stiffness)*qs)/np.array(self.max_torque)
        cmd=torque+self.activation_tau*savgol_filter(torque,win,poly,deriv=1,delta=dt,axis=0)
        return np.clip(cmd,-1,1),np.arange(win//2,len(t)-win//2)


def _selected_angles(angles, schema, validity=None):
    angles=np.asarray(angles,float);cols=[];out=[]
    if angles.ndim!=2:raise ValueError('angles must be 2D')
    if set(schema)!=set(JOINTS): raise ValueError(f'need explicit definitions for {JOINTS}')
    for name in JOINTS:
        v=schema[name];c=v['column'];unit=v['unit'];sign=v['sign'];offset=v['zero']
        if not isinstance(c,int) or not 0<=c<angles.shape[1] or c in cols or unit not in ('deg','rad') or sign not in (-1,1) or not isinstance(offset,(int,float)) or not np.isfinite(offset):raise ValueError(f'invalid angle definition: {name}')
        cols.append(c);out.append(sign*(angles[:,c]-offset)*(np.pi/180 if unit=='deg' else 1.))
    selected=np.column_stack(out)
    if validity is not None:
        if validity.shape != angles.shape or validity.dtype != np.dtype(bool):
            raise ValueError('angle_valid must be a boolean mask matching the angle array')
        selected[~validity[:, cols]] = np.nan
    return selected


def select_angles(angles,schema):
    """Convert a complete trajectory using an explicit joint schema."""
    selected = _selected_angles(angles, schema)
    if not np.isfinite(selected).all():
        missing={name:int((~np.isfinite(selected[:,i])).sum()) for i,name in enumerate(JOINTS) if not np.isfinite(selected[:,i]).all()}
        raise ValueError(f'selected joint targets contain missing values: {missing}')
    return selected


def load_prepared(paths,schema,geometry_manifest=None):
    paths=list(paths)
    if len(paths)>1 and geometry_manifest is None:
        raise ValueError('multiple recordings require explicit geometry manifest; channel count is not a layout')
    canonical=None; bound_layout=None
    if geometry_manifest is not None:
        from .geometry import Layout
        manifest_path=Path(geometry_manifest)
        manifest=json.loads(manifest_path.read_text())
        layout=Layout.read(manifest_path.parent/manifest['layout_csv'])
        canonical=tuple(manifest['canonical_electrode_ids'])
        if not canonical or len(set(canonical))!=len(canonical): raise ValueError('invalid canonical IDs')
        bound_layout=layout.bind(canonical,{i:i for i in canonical})
    chunks=[]
    for path in paths:
        p=Path(path); meta=json.loads(p.with_suffix('.json').read_text());session=meta['session'];subject=meta.get('subject')
        if not subject: raise ValueError(f'{p}: missing subject ID; regenerate with prepare --subject')
        with np.load(p,allow_pickle=False) as f:
            d={k:f[k] for k in ('time','emg_rms','angles','trial_id','orientation','gesture')}
            selected = _selected_angles(d['angles'], schema, f.get('angle_valid'))
        keep = np.isfinite(selected).all(axis=1)
        if not keep.any():
            raise ValueError(f'{p}: no complete rows for the selected joint targets')
        if any(len(values) != len(keep) for values in d.values()):
            raise ValueError(f'{p}: prepared arrays have inconsistent row counts')
        d = {key: values[keep] for key, values in d.items()}
        d['angles'] = selected[keep]
        d['source_index'] = np.flatnonzero(keep)
        if geometry_manifest is not None:
            entry=manifest['recordings'].get(f'{subject}/{session}/{p.name}')
            if not entry: raise ValueError(f'no recording binding for {p.name}')
            ids=entry['electrode_ids_in_recording_order']
            if len(ids)!=d['emg_rms'].shape[1] or len(set(ids))!=len(ids) or set(ids)!=set(canonical): raise ValueError('recording binding must cover identical verified contacts; register different layouts separately')
            d['emg_rms']=d['emg_rms'][:,[ids.index(i) for i in canonical]]
        n=len(d['time']);d['session']=np.full(n,f'{subject}/{session}');d['trial_id']=np.array([f'{subject}/{session}/{x}' for x in d['trial_id']]);chunks.append(d)
    out={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    validate(out)
    if bound_layout is not None: out["layout"]=bound_layout
    return out


def validate(d):
    n=len(d['time']);x=np.asarray(d['emg_rms']);q=np.asarray(d['angles'])
    if n<2 or x.ndim!=2 or len(x)!=n or q.shape!=(n,3) or not np.isfinite(x).all() or np.any(x<0) or not np.isfinite(q).all() or not np.isfinite(d['time']).all(): raise ValueError('invalid feature or angle data')
    for key in ('trial_id','gesture','orientation','session'):
        if np.asarray(d[key]).shape!=(n,): raise ValueError(f'invalid {key}')
    for tid in np.unique(d['trial_id']):
        m=d['trial_id']==tid
        if np.any(np.diff(d['time'][m])<=0) or any(len(np.unique(d[k][m]))!=1 for k in ('gesture','orientation','session')): raise ValueError('inconsistent trial')


def segments(d,idx):
    idx=np.asarray(idx,int);out=[]
    for tid in np.unique(d['trial_id'][idx]):
        sel = idx[d['trial_id'][idx] == tid]
        sel = sel[np.argsort(d['time'][sel])]
        dt = np.diff(d['time'][sel])
        if not len(dt):
            out.append(sel)
            continue
        gaps = dt > min(.1, 1.5 * np.median(dt))
        if 'source_index' in d:
            gaps |= np.diff(d['source_index'][sel]) != 1
        out.extend(np.split(sel, np.flatnonzero(gaps) + 1))
    return out


def splits(d,kind):
    n=len(d['time']);groups=d['trial_id']
    if kind=='trial':
        unique=len(np.unique(groups));
        if unique<2: raise ValueError('need at least two trials')
        folds=((str(i+1),a,b) for i,(a,b) in enumerate(GroupKFold(min(3,unique)).split(np.zeros(n),groups=groups)))
    elif kind in ('orientation','session','gesture'):
        v=d[kind];folds=((str(h),np.flatnonzero(v!=h),np.flatnonzero(v==h)) for h in np.unique(v))
    else:raise ValueError('unknown split')
    for name,a,b in folds:
        if not len(a) or not len(b):raise ValueError('empty fold')
        if set(groups[a])&set(groups[b]):raise ValueError('trial leakage')
        yield name,a,b


def causal_history(d,lags=(.04,.10,.20,.35)):
    """Trailing feature taps, never cross trials or missing segments. First frame padded."""
    x=d['emg_rms'];out=np.empty((len(x),x.shape[1]*(len(lags)+1)))
    for seg in segments(d,np.arange(len(x))):
        t=d['time'][seg];values=[x[seg]]
        for lag in lags:
            ix=np.clip(np.searchsorted(t,t-lag,side='right')-1,0,len(t)-1)
            values.append(x[seg[ix]])
        out[seg]=np.concatenate(values,axis=1)
    return out


def evaluate(d,kind='orientation',k=8,initial='rest',model=None):
    validate(d);model=model or Dynamics();x=d['emg_rms'];q=d['angles'];t=d['time'];n=len(t)
    if initial not in ('rest','measured'):raise ValueError('invalid initialization')
    names=('train_mean','ridge','temporal_ridge','nmf_ridge','reduced_dynamics');pred={m:np.full_like(q,np.nan,dtype=float) for m in names};drive=np.full_like(q,np.nan,dtype=float);activation=np.full((n,2,3),np.nan);torque=np.full_like(q,np.nan,dtype=float);fold_id=np.full(n,'',dtype='U160');audit=[]
    hx=causal_history(d)
    for held,train,test in splits(d,kind):
        fold_id[test]=held;pred['train_mean'][test]=q[train].mean(axis=0)
        pred['ridge'][test]=baseline().fit(x[train],q[train]).predict(x[test]);pred['temporal_ridge'][test]=baseline(alpha=10).fit(hx[train],q[train]).predict(hx[test]);pred['nmf_ridge'][test]=synergy_decoder(min(k,x.shape[1],len(train))).fit(x[train],q[train]).predict(x[test]);
        xx=[];yy=[];skipped=0
        for seg in segments(d,train):
            try:u,keep=model.pseudo_drive(t[seg],q[seg]);xx.append(x[seg[keep]]);yy.append(u[keep])
            except ValueError:skipped+=1
        if not xx or sum(len(a) for a in xx)<5:raise ValueError(f'fold {held}: insufficient contiguous training samples for inverse dynamics')
        fit=baseline(alpha=10).fit(np.concatenate(xx),np.concatenate(yy));drive[test]=np.clip(fit.predict(x[test]),-1,1)
        for seg in segments(d,test):
            qi=q[seg[0]] if initial=='measured' else None
            pred['reduced_dynamics'][seg],activation[seg],torque[seg]=model.simulate(t[seg],drive[seg],qi)
        audit.append({'held_out':held,'train_trials':len(np.unique(d['trial_id'][train])),'test_trials':len(np.unique(d['trial_id'][test])),'train_windows':len(train),'test_windows':len(test),'pseudo_label_windows':sum(len(a) for a in xx),'skipped_training_segments':skipped})
    if not all(np.isfinite(p).all() for p in pred.values()):raise ValueError('missing predictions')
    return pred,drive,activation,torque,fold_id,audit


def metrics(d,pred):
    q=d['angles'];out=[]
    for name,y in pred.items():
        for j,joint in enumerate(JOINTS):
            err=y[:,j]-q[:,j];den=np.sum((q[:,j]-q[:,j].mean())**2)
            # Equal weight per trial (not per overlapping feature window).
            per_trial=[np.mean(err[d['trial_id']==tid]**2) for tid in np.unique(d['trial_id'])]
            out.append({'model':name,'joint':joint,'rmse_deg':float(np.sqrt(np.mean(per_trial))*180/np.pi),'pooled_r2':float(1-np.sum(err**2)/den) if den>0 else None})
    return out


def synthetic(seed=42,n_channels=128):
    """Synthetic configurable-channel feature fixture; no participant data, no raw EMG."""
    rng=np.random.default_rng(seed);model=Dynamics();h=rng.uniform(.05,1,(n_channels,6));h/=h.max(axis=1,keepdims=True);chunks=[];t=np.arange(0,3,.02)
    for o,shift in [('neutral',0),('pronated',7),('supinated',-7)]:
        for gesture,joint in zip(('wrist','index_mcp','index_pip'),range(3)):
            for rep in range(3):
                u=np.zeros((len(t),3));amp=.15+.10*rng.random();u[:,joint]=amp*np.sin(2*np.pi*(.55+.15*rng.random())*t)*np.minimum(t/.35,1);u[:,(joint+1)%3]=.025*np.sin(2*np.pi*.7*t)
                q,a,tau=model.simulate(t,u);source=np.concatenate([np.maximum(u,0),np.maximum(-u,0)],axis=1);e=np.maximum(source@np.roll(h,shift,axis=0).T+.008*rng.normal(size=(len(t),n_channels))+.025,0)
                n=len(t);chunks.append({'time':t,'emg_rms':e,'angles':q,'trial_id':np.full(n,f'{o}/{gesture}/{rep}'),'orientation':np.full(n,o),'gesture':np.full(n,gesture),'session':np.full(n,'synthetic')})
    return {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
