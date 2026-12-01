import json
import numpy as np
import pytest
from emg2hand.registration import RegisteredContacts,SourcePrior,estimate,diagnostics,estimate_recording
from emg2hand.geometry import Layout,Contact


def setup_model():
    c=RegisteredContacts(('a','b','c'),[[10,0,0],[0,10,0],[-10,0,0]],'local','synthetic')
    s=np.array([[[[8,0,-2],[8,0,2]],[[0,8,-2],[0,8,2]]],[[[0,8,-2],[0,8,2]],[[-8,0,-2],[-8,0,2]]]])
    p=SourcePrior(('s1','s2'),[-45,45],s,[5,5],'local','synthetic');return c,p


def test_posture_interpolation_and_frame():
    c,p=setup_model();np.testing.assert_allclose(p.segments_at(0),(p.segments_mm[0]+p.segments_mm[1])/2)
    assert not np.allclose(p.matrix(c,-45),p.matrix(c,45))
    with pytest.raises(ValueError):p.matrix(c,46)
    with pytest.raises(ValueError):p.matrix(RegisteredContacts(c.ids,c.xyz_mm,'other','fixture'),0)


def test_exact_recovery_and_channel_order():
    c,p=setup_model();phi=np.array([-45,0,45]);truth=np.array([[.2,.8],[.5,.1],[.3,.2]])
    e=np.array([p.matrix(c,a)@u for a,u in zip(phi,truth)]);u,y,r,_=estimate(e,c,p,phi,regularization=0)
    np.testing.assert_allclose(u,truth,atol=1e-10);np.testing.assert_allclose(r,0,atol=1e-10)
    u2,*_=estimate(e[:,[2,0,1]],c.select(['c','a','b']),p,phi,regularization=0);np.testing.assert_allclose(u2,u,atol=1e-10)


def test_partial_coverage_does_not_change_geometry():
    l=Layout(tuple(Contact(f'e{i}',s,x,y) for i,(s,x,y) in enumerate([('a',0,0),('a',4,10),('b',20,0),('b',24,10),('c',40,0)])))
    c=RegisteredContacts.from_strips(l,frame='forearm',provenance='synthetic',anchor_strip='b',strip_pitch_mm=20,circumference_mm=180,distal_sign=1,circumferential_sign=1,strip_order=['a','b','c']);np.testing.assert_allclose(c.select(['e4','e2']).xyz_mm,c.xyz_mm[[4,2]])
    with pytest.raises(ValueError):c.select(['e4','e4'])


def test_rank_deficiency_reported():
    assert diagnostics(np.ones((2,3)))['rank']==1
    assert diagnostics(np.ones((2,3)))['condition'] is None


def test_nonfinite_and_missing_calibration():
    c,p=setup_model()
    with pytest.raises(ValueError):estimate(np.ones((1,3)),c,p,[np.nan])
    with pytest.raises(ValueError):estimate(np.ones((1,3)),c,p,[60])
    with pytest.raises(ValueError):estimate(np.ones((1,2)),c,p,[0])


def test_file_workflow(tmp_path):
    c,p=setup_model();phi=np.array([-45.,45.]);t=np.array([1.,2.]);x=np.stack([p.matrix(c,v)@np.array([.3,.4]) for v in phi]);rec=tmp_path/'r.npz';np.savez(rec,time=t,emg_rms=x);pose=tmp_path/'pose.npz';np.savez(pose,time=t,posture_deg=phi)
    def js(name,val):path=tmp_path/name;path.write_text(json.dumps(val));return path
    js('pose.json',{'frame':'local','provenance':'independent synthetic','recording':'r.npz'})
    cp=js('contacts.json',{'ids':c.ids,'xyz_mm':c.xyz_mm.tolist(),'frame':c.frame,'provenance':c.provenance});pp=js('prior.json',{'names':p.names,'posture_deg':p.posture_deg.tolist(),'segments_mm':p.segments_mm.tolist(),'width_mm':p.width_mm.tolist(),'frame':p.frame,'provenance':p.provenance});bp=js('binding.json',{'recording':'r.npz','electrode_ids_in_recording_order':c.ids,'provenance':'verified synthetic'});o=tmp_path/'out.npz'
    estimate_recording(rec,cp,pp,bp,pose,o,0);np.testing.assert_allclose(np.load(o)['sources'],[[.3,.4],[.3,.4]],atol=1e-10)
    with pytest.raises(ValueError):estimate_recording(rec,cp,pp,bp,pose,o)
    np.savez(pose,time=t+.1,posture_deg=phi)
    with pytest.raises(ValueError):estimate_recording(rec,cp,pp,bp,pose,tmp_path/'other.npz')


def test_legacy_report_requires_binding(tmp_path):
    from emg2hand.benchmark import build_multisession_report
    with pytest.raises(ValueError):build_multisession_report({},tmp_path/'x.html')
