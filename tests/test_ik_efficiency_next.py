import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import retarget_phase as r
import biomechanics_phase as b
from dynamics_smoothing_audit import compare

def test_bounded_smoothing_and_derivatives():
    t=np.arange(41)*.02;q=np.column_stack((np.zeros_like(t),.2+.3*t,np.where(t>.4,1.,0.)))
    qs,qd,qdd=r.smooth_trajectory(q,.02,'bounded_gaussian')
    assert np.all(qs>=-1e-12) and np.all(qs<=1+1e-12)
    np.testing.assert_allclose(qd[5:-5,1],.3,atol=1e-12);np.testing.assert_allclose(qdd[5:-5,1],0,atol=1e-10)
    assert np.all(qd[:,0]==0) and np.all(qdd[:,0]==0)
    with pytest.raises(ValueError):r.smooth_trajectory(q[:5],.02,'bounded_gaussian')

def test_default_smoothing_parity():
    from scipy.signal import savgol_filter
    q=np.random.default_rng(42).normal(size=(31,23))
    for i,y in enumerate(r.smooth_trajectory(q,.02)):
        np.testing.assert_array_equal(y,savgol_filter(q,11,3,axis=0,deriv=i,delta=.02))

def test_compare_common_rows():
    a=dict(source_index=np.arange(3),time=np.arange(3)*.02,trial_id=np.array(['a']*3),solved=np.array([True,True,False]),feasible_candidate=np.array([True,False,False]),finger_torque_residual_Nm=np.array([.02,.1,np.nan]))
    c=dict(a,solved=np.array([True,False,True]),feasible_candidate=np.array([False,False,True]),finger_torque_residual_Nm=np.array([.03,np.nan,.01]))
    out=compare(a,c);assert out['common_solved']==1 and out['newly_solved']==1 and out['lost_solved']==1 and out['common_candidate_feasible']==0
    with pytest.raises(ValueError):compare(a,dict(c,time=c['time']+1))

def test_actual_separate_kinematics_state_optional():
    mj=pytest.importorskip('mujoco');pytest.importorskip('myo_sim')
    if mj.__version__!='3.17.0':pytest.skip('runtime not enabled for optimized path')
    h=b.Hand(kinematics_only=True);slow=b.Hand();assert h.kin_data is not h.d
    before=h.d.qpos.copy();rng=np.random.default_rng(42)
    for _ in range(10):
        q=rng.uniform(h.lo,h.hi);np.testing.assert_allclose(h.points(q),slow.points(q),atol=1e-12,rtol=0)
    np.testing.assert_array_equal(h.d.qpos,before);assert r.synthetic(h)['passed']
