import numpy as np
import pytest
from emg2hand.io import align,trial_slice
from emg2hand.preprocessing import rms_windows,spatial_normalize
from emg2hand.spatial import centroid,distances,legacy_coords
from emg2hand.decoders import orientation_splits,baseline,synergy_decoder
from emg2hand.physics import Wrist
from emg2hand.observation import distance_prior,infer_excitation

def test_gap_and_no_extrapolation():
    y,m=align([0,1,5],[[0],[1],[5]],[-1,.5,3,5,6],1.1)
    assert m.tolist()==[False,True,False,True,False];assert y[1,0]==.5

def test_outside_trial_rejected():
    with pytest.raises(ValueError):trial_slice([0,1,2],-1,1)

def test_rms_causal():
    t,r=rms_windows(np.array([[1],[3],[5],[7]]),np.arange(4),2,1)
    np.testing.assert_allclose(t,[1,2,3]);np.testing.assert_allclose(r[:,0],np.sqrt([5,17,37]))

def test_spatial_zero_and_centroid():
    assert not spatial_normalize([0,0]).any();np.testing.assert_allclose(centroid([0,1],[[0,0],[1,2]]),[1,2]);assert distances([1,2],[1,2],[[0,0],[1,0]])['correlation']==pytest.approx(0)

def test_split_no_leakage():
    assert len(list(orientation_splits(['a','a','b','b'],[1,1,2,2])))==2
    with pytest.raises(ValueError):list(orientation_splits(['a','b'],[1,1]))

def test_baselines():
    rng=np.random.default_rng(42);x=rng.random((100,8));y=x[:,0]
    assert baseline().fit(x[:80],y[:80]).predict(x[80:]).shape==(20,)
    assert synergy_decoder(3).fit(x[:80],y[:80]).predict(x[80:]).shape==(20,)

def test_wrist_symmetry():
    w=Wrist();u=np.tile([.6,.2],(500,1));a=w.rollout(u,.001);b=w.rollout(u[:,::-1],.001);np.testing.assert_allclose(a[:,0],-b[:,0]);assert np.max(np.abs(w.rollout(np.ones((500,2))*.5,.001)[:,0]))==0

def test_observation_recovery():
    h=distance_prior([[0],[1],[2]],[[0],[2]],.6);u=np.array([[.4,.8]]);np.testing.assert_allclose(infer_excitation(u@h.T,h,0),u,atol=1e-8)
