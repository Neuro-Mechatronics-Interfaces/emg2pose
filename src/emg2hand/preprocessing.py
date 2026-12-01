"""Causal filtering and trailing RMS; preserve amplitude independently of spatial normalization."""
import numpy as np
from scipy.signal import butter,sosfilt

def bandpass(x,fs,low=20,high=450):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all() or not 0<low<high<fs/2: raise ValueError('invalid EMG or frequency limits')
    return sosfilt(butter(4,[low,high],fs=fs,btype='bandpass',output='sos'),x,axis=0)

def rms_windows(x,t,window,step):
    x=np.asarray(x,dtype=float);t=np.asarray(t,dtype=float)
    if x.ndim!=2 or len(x)!=len(t) or not 1<=window<=len(x) or step<1 or not np.isfinite(x).all(): raise ValueError('invalid windows')
    ends=np.arange(window,len(x)+1,step); sums=np.vstack([np.zeros(x.shape[1]),np.cumsum(x*x,axis=0)])
    return t[ends-1],np.sqrt(np.maximum((sums[ends]-sums[ends-window])/window,0))

def spatial_normalize(x):
    x=np.asarray(x,dtype=float)
    if not np.isfinite(x).all() or np.any(x<0):raise ValueError('expected nonnegative finite amplitude')
    s=x.sum(axis=-1,keepdims=True)
    return np.divide(x,s,out=np.zeros_like(x),where=s>0)
