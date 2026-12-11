import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import retarget_phase as r
from test_biomechanics_phase import chain

LO=np.array([0.,-.3,0.,0.]);HI=np.array([1.5,.3,1.5,1.5])

def test_direction_ik_invariant_to_segment_lengths():
    q=np.array([.4,.2,.6,.3]);x=chain(q);x=np.vstack([np.zeros(3),np.cumsum(np.diff(x,axis=0)*np.array([.6,1.4,.8])[:,None],axis=0)])+4
    u,v,_=r.directions(x,np.ones(4,bool));f=r.fit_directions(chain,u,v,LO,HI,np.zeros(4),threshold=.01)
    assert f['accepted'];np.testing.assert_allclose(f['x'],q,atol=1e-5)
    v[-1]=False;f=r.fit_directions(chain,u,v,LO,HI,np.zeros(4));assert not f['accepted'] and f['rank']==3

def test_invalid_and_zero_segments():
    x=np.array([[0,0,0],[0,0,0],[1,0,0],[np.nan,0,0.]])
    u,v,_=r.directions(x,np.ones(4,bool));assert v.tolist()==[False,True,False];assert np.isnan(u[~v]).all()
    assert r.fit_directions(chain,u,v,LO,HI,np.zeros(4)) is None

def test_proper_direction_correction():
    a=np.array([1.,0,0]);b=np.array([0.,1,0]);R=r.rotation_between(a,b);np.testing.assert_allclose(R@a,b,atol=1e-12);assert np.linalg.det(R)==pytest.approx(1)
    with pytest.raises(ValueError):r.rotation_between(a,-a)

def test_recruitment_bounds_and_residual():
    A=np.array([[1.,-1.,2.],[0,2.,1.]]);b=np.array([.1,-.2]);target=b+A@np.array([.3,.6,.1]);a,rep=r.recruitment(A,b,target,reg=1e-9);assert np.all((a>=0)&(a<=1));assert rep['residual_norm_Nm']<1e-6;assert rep['rank']==2
    a,rep=r.recruitment(A,b,np.array([100.,100.]));assert rep['residual_norm_Nm']>100

def test_contiguous_runs_do_not_bridge_gaps():
    i=np.arange(40);t=i*.02;tr=np.repeat(['a','b'],20);good=np.ones(40,bool);good[5]=False
    runs=r.contiguous_runs(i,t,tr,good);assert [len(x) for x in runs]==[14,20];assert all(len(set(tr[x]))==1 for x in runs)
    i[20:]+=5;assert [len(x) for x in r.contiguous_runs(i,t,tr,good)]==[14,20]

class Hand:
    base=np.zeros(23);lo=np.r_[[-1]*3,np.tile(LO,5)];hi=np.r_[[1]*3,np.tile(HI,5)];groups=np.arange(3,23).reshape(5,4);joints=[f'j{i}' for i in range(23)]
    def digit(self,q,g):return chain(q)+np.array([.08,(2-g)*.02,0])
    @property
    def ref(self):return np.vstack((np.zeros(3),*[self.digit(np.zeros(4),g) for g in range(5)]))

def test_geometry_and_fit_gate():
    h=Hand();q=np.array([.4,.2,.6,.3]);pose=np.vstack((np.zeros(3),*[h.digit(q,g) for g in range(5)]));y=np.tile(pose,(60,1,1));y[:30]=h.ref;v=np.ones((60,21),bool);cal=np.arange(60)<30
    offsets,ok,geo=r.geometry_audit(y,v,h.ref,cal);assert ok.all() and len(geo)==15
    t=np.arange(60)*.02;tr=np.where(cal,'111','112');idx=np.arange(30,60);f=r.fit_rows(h,y,v,t,tr,idx,offsets,ok,'raw');assert r.fit_summary(f)['gate'];np.testing.assert_allclose(f['qpos_candidate_rad'][:,3:],np.tile(q, (30,5)),atol=.001)
    v[30:,4]=False;f=r.fit_rows(h,y,v,t,tr,idx,offsets,ok,'raw');assert not r.fit_summary(f)['gate'];assert np.isnan(f['qpos_candidate_rad'][:,:7]).all()

def test_actual_model_optional():
    pytest.importorskip('mujoco');pytest.importorskip('myo_sim');h=r.bio.Hand();assert r.synthetic(h)['passed']
