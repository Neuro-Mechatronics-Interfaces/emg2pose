"""Generic nonnegative envelope-domain observation prior; not BioMime validation."""
import numpy as np
from scipy.optimize import nnls

def distance_prior(electrodes,muscles,width):
    e=np.asarray(electrodes,float);m=np.asarray(muscles,float)
    if e.ndim!=2 or m.ndim!=2 or e.shape[1]!=m.shape[1] or width<=0: raise ValueError('incompatible positions')
    h=np.exp(-np.sum((e[:,None,:]-m[None,:,:])**2,axis=-1)/(2*width**2))
    return h

def infer_excitation(features,h,regularization=.01):
    """Nonnegative regularized source estimate; not absolute activation."""
    e=np.asarray(features,float);h=np.asarray(h,float)
    if e.ndim!=2 or h.ndim!=2 or e.shape[1]!=h.shape[0] or np.any(e<0) or np.any(h<0) or regularization<0: raise ValueError('invalid inputs')
    A=np.vstack([h,np.sqrt(regularization)*np.eye(h.shape[1])]);return np.array([nnls(A,np.r_[row,np.zeros(h.shape[1])])[0] for row in e])
