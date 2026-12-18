"""Spatial metrics. Coordinates are explicit; legacy grid is not anatomical registration."""
import numpy as np
from scipy.spatial.distance import correlation,cosine
from .preprocessing import spatial_normalize

def legacy_coords(n,cols=None):
    # Without an explicit historical display, channel index is not geometry.
    if cols is None: return np.arange(n,dtype=float)[:,None]
    return np.array([(i%cols,i//cols) for i in range(n)],float)

def centroid(x,coords):
    x=np.asarray(x,float); coords=np.asarray(coords,float)
    if x.ndim!=1 or coords.shape[0]!=len(x) or x.sum()<=0: raise ValueError('invalid map or coordinates')
    return spatial_normalize(x)@coords

def distances(a,b,coords):
    a=np.asarray(a,float);b=np.asarray(b,float)
    return dict(centroid=float(np.linalg.norm(centroid(a,coords)-centroid(b,coords))),correlation=float(correlation(a,b)) if np.std(a)>0 and np.std(b)>0 else float('nan'),cosine=float(cosine(a,b)))

def load_maps(path):
    with np.load(path,allow_pickle=False) as f:
        data={k:np.array(f[k],float) for k in f.files}
    if not data or len({x.shape for x in data.values()})!=1 or any('__' not in k or x.ndim!=1 or not len(x) or not np.isfinite(x).all() or np.any(x<0) or x.sum()<=0 for k,x in data.items()): raise ValueError('invalid legacy map archive')
    return data
