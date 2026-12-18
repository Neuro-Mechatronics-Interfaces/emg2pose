"""Fit all preprocessing and latent mappings inside a training fold only."""
import numpy as np
from sklearn.decomposition import NMF
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def baseline(alpha=1.): return make_pipeline(StandardScaler(),Ridge(alpha=alpha))

def synergy_decoder(k=8,alpha=1.,seed=42):
    return make_pipeline(NMF(n_components=k,init='nndsvda',random_state=seed,max_iter=1500),Ridge(alpha=alpha))

def orientation_splits(orientations,trial_ids):
    o=np.asarray(orientations);g=np.asarray(trial_ids)
    if o.shape!=g.shape: raise ValueError('label shape mismatch')
    for held in np.unique(o):
        test=o==held; train=~test
        if set(g[train])&set(g[test]): raise ValueError('trial leakage across orientation folds')
        if train.any() and test.any(): yield str(held),np.flatnonzero(train),np.flatnonzero(test)
