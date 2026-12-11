import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import biomechanics_phase as b


def chain(q):
    # 4 independent angles: two-axis MCP, PIP, DIP; no MuJoCo dependency.
    R=Rotation.from_euler('zy',[q[1],q[0]]);a=np.zeros(3);c=a+R.apply([.04,0,0]);R=R*Rotation.from_euler('y',q[2]);d=c+R.apply([.025,0,0]);R=R*Rotation.from_euler('y',q[3]);e=d+R.apply([.018,0,0]);return np.array([a,c,d,e])


def test_known_pose_and_missing_tip():
    q=np.array([.4,.2,.6,.3]);lo=np.array([0,-.3,0,0]);hi=np.array([1.5,.3,1.5,1.5]);v=np.ones(4,bool);r=b.fit_digit(chain,chain(q),v,lo,hi,np.zeros(4),.08,threshold=1e-5)
    assert r['accepted'];np.testing.assert_allclose(r['x'],q,atol=1e-5)
    v[-1]=False;r=b.fit_digit(chain,chain(q),v,lo,hi,np.zeros(4),.08);assert not r['accepted'] and r['rank']==3
    assert b.fit_digit(chain,chain(q),np.zeros(4,bool),lo,hi,np.zeros(4),.08) is None


def test_scale_calibration_only():
    ref=np.zeros((21,3));ref[[0,5,9,17]]=[[0,0,0],[.07,.025,0],[.08,0,0],[.06,-.025,0]];y=np.tile(ref*1000,(20,1,1));v=np.ones((20,21),bool)
    s,r=b.scale_from_palm(y,v,ref);assert r['accepted'];assert s==pytest.approx(.001)
    y[:,5]*=3;s,r=b.scale_from_palm(y,v,ref);assert not r['accepted']
    with pytest.raises(ValueError):b.scale_from_palm(y[:5],v[:5],ref)


def test_length_derivative_at_limits():
    q=np.array([0.,.5,1.]);lo=np.zeros(3);hi=np.ones(3);M=np.array([[2.,-1.,3.],[-2.,4.,5.]])
    np.testing.assert_allclose(b.length_jacobian(lambda x:M@x,q,lo,hi),M,atol=1e-9)



def test_animation(tmp_path):
    x=np.zeros((2,21,3));x[1,1]=np.nan;f=tmp_path/'view.html';b.animation(f,x,x,np.array([0.,.16]),'test');assert 'exploratory palm-local IK' in f.read_text(encoding='utf8')


def test_actual_model_optional():
    pytest.importorskip('mujoco');pytest.importorskip('myo_sim');h=b.Hand();r=b.synthetic_recovery(h);assert r['passed'],r


def test_human_candidate_export(tmp_path,monkeypatch):
    class H:
        base=np.zeros(23);lo=np.r_[[-1]*3,np.tile([0.,-.3,0.,0.],5)];hi=np.r_[[1]*3,np.tile([1.5,.3,1.5,1.5],5)];groups=np.arange(3,23).reshape(5,4);norm=.08;joints=[f'j{i}' for i in range(23)]
        def digit(self,q,g):return chain(q)+np.array([.08,(2-g)*.02,0])
    h=H();h.ref=np.vstack((np.zeros(3),*[h.digit(np.zeros(4),g) for g in range(5)]));q=np.array([.4,.2,.6,.3]);pose=np.vstack((np.zeros(3),*[h.digit(q,g) for g in range(5)]));tr=np.repeat([111,*b.TRIALS],16);n=len(tr);y=np.tile(pose*1000,(n,1,1));y[tr==111]=h.ref*1000;v=np.ones((n,21),bool);v[tr==69,4]=False;y[~v]=np.nan;source=tmp_path/'input.npz';np.savez_compressed(source,landmarks=y,palm_rotation_matrix=np.tile(np.eye(3),(n,1,1)),landmark_valid=v,palm_orientation_valid=np.ones(n,bool),time=np.arange(n)*.02,trial_id=tr,gesture=np.where(tr==111,'hand_open','test'),orientation=np.repeat('neutral',n))
    monkeypatch.setattr(b,'animation',lambda *a:None);r=b.human_pilot(h,source,tmp_path);assert r['status']=='candidate exported' and r['frames']==12 and r['fully_accepted_frames']==10
    with np.load(tmp_path/'human_ik_candidate.npz') as d:
        assert not np.any(d['trial_id']=='111');assert np.isnan(d['qpos_candidate_rad'][:2,:7]).all();assert d['digit_accepted'][2:].all();np.testing.assert_allclose(d['scale'],.001)
