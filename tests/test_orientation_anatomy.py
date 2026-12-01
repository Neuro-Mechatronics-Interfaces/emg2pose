import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from emg2hand.orientation import Calibration,calibrate,read_quaternions,interpolate,swing_twist,file_sha
from emg2hand.anatomy import PolylinePrior,SourceActuatorMap,transform_points,read_prior
from emg2hand.registration import RegisteredContacts,SourcePrior,estimate,estimate_recording


def cfg(mode='upper_arm_reference',**kw):
    d=dict(mode=mode,axis_reference=(0,0,1),positive_sign=1,neutral_start=0.,neutral_end=.4,max_gap_s=.15,max_neutral_spread_deg=2,max_swing_deg=15,min_deg=-100,max_deg=100,frame='test',provenance='independent fixture')
    d.update(kw);return Calibration(**d)


def trial():
    t=np.linspace(0,4,81);phi=np.where(t<=.5,0,75*np.sin((t-.5)*1.4));par=Rotation.from_euler('xyz',np.c_[22*t,13*t,18*t],degrees=True);mount=Rotation.from_euler('xyz',[23,41,12],degrees=True);f=par*Rotation.from_rotvec(np.c_[np.zeros_like(phi),np.zeros_like(phi),np.radians(phi)])*mount
    return t,phi,f.as_quat(),par.as_quat()


def test_parent_motion_cancels_and_mount_offset():
    t,phi,f,p=trial();data,audit=calibrate(t,f,t,cfg(),parent_time=t,parent_q=p)
    np.testing.assert_allclose(data['posture_deg'],phi,atol=1e-10);assert data['valid'].all();assert audit['neutral_spread_deg']<1e-7
    with pytest.raises(ValueError,match='unstable neutral'):calibrate(t,f,t,cfg('fixed_reference_estimate'))


def test_quaternion_conventions_antipodal_and_slerp():
    r=Rotation.from_rotvec(np.c_[np.zeros(3),np.zeros(3),np.radians([0,90,90])]);q=r.inv().as_quat()[:,[3,0,1,2]];q[1]*=-1
    x,ok=read_quaternions(q,'wxyz','world_to_sensor');assert ok.all()
    out,valid=interpolate([0,1,2],x,[0,.5,1,2],1.1);assert valid.all()
    angles,_=swing_twist(out,[0,0,1]);np.testing.assert_allclose(angles,[0,45,90,90],atol=1e-10)
    with pytest.raises(ValueError):read_quaternions(q,'unknown','sensor_to_world')


def test_gap_invalid_no_extrapolation():
    q=Rotation.from_rotvec(np.c_[np.zeros(4),np.zeros(4),np.radians([0,15,30,90])]).as_quat();q[1]=np.nan
    x,valid=interpolate([0,.1,.2,1],q,[-.1,0,.05,.1,.15,.2,.5,1,1.1],.25)
    assert valid.tolist()==[False,True,False,False,False,True,False,True,False]
    assert np.isnan(x[~valid]).all()
    y,ok=read_quaternions([[0,0,0,2],[0,0,0,1]],'xyzw','sensor_to_world');assert ok.tolist()==[False,True]


def test_ambiguous_half_turn_and_swing():
    q=Rotation.from_rotvec(np.c_[np.radians([0,180]),np.zeros(2),np.zeros(2)]).as_quat();_,v=interpolate([0,1],q,[0,.5,1],1.1);assert not v[1]
    a,s=swing_twist(q,[0,0,1]);assert np.isnan(a[1]);assert np.isnan(s[1])
    t,phi,f,p=trial();rot=Rotation.from_quat(f);rot[40]=Rotation.from_quat(p[40])*Rotation.from_euler('x',60,degrees=True)*Rotation.from_euler('xyz',[23,41,12],degrees=True);d,_=calibrate(t,rot.as_quat(),t,cfg(),parent_time=t,parent_q=p);assert not d['valid'][40]


def test_neutral_and_reference_validation():
    t,phi,f,p=trial()
    with pytest.raises(ValueError):calibrate(t,f,t,cfg())
    with pytest.raises(ValueError):Calibration(**{**vars(cfg()),'mode':'two_sleeve_imus'})
    with pytest.raises(ValueError):calibrate(t,f,t,cfg(neutral_end=1.2),parent_time=t,parent_q=p)
    with pytest.raises(ValueError):calibrate(t,f,t,cfg(neutral_end=5),parent_time=t,parent_q=p)


def test_polyline_min_distance_and_segment_equivalence():
    c=RegisteredContacts(('a','b','c'),[[0,0,0],[2,0,0],[2,2,0]],'test','fixture')
    path=np.array([[[0,0,0],[2,0,0],[2,2,0]],[[0,0,1],[2,0,1],[2,2,1]]]);p=PolylinePrior(('s',),[0,90],(path,),[1],'test','fixture')
    np.testing.assert_allclose(p.matrix(c,0),1);np.testing.assert_allclose(p.matrix(c,45),np.exp(-.125))
    p2=PolylinePrior(('s',),[0,90],(path[:,:2],),[1],'test','fixture');p3=SourcePrior(('s',),[0,90],path[:,:2,None,:].transpose(0,2,1,3),[1],'test','fixture')
    np.testing.assert_allclose(p2.matrix(c,45),p3.matrix(c,45));
    with pytest.raises(ValueError):p.matrix(c,91)


def test_model_transform_and_mapping():
    r=Rotation.from_euler('z',90,degrees=True).as_matrix();np.testing.assert_allclose(transform_points([[1,0,0]],r,[1,1,0]),[[1,2,0]],atol=1e-9)
    with pytest.raises(ValueError):transform_points([[1,0,0]],np.diag([-1,1,1]),[0,0,0])
    m=SourceActuatorMap(('BRD','FCR'),('wrist_flexor','intrinsic'),[[0,2],[0,0]],('BRD',),('intrinsic',),'synthetic coefficients')
    x=np.array([[.9,.7],[.1,.2]])
    with pytest.raises(ValueError):m.predict(x)
    y,audit=m.predict(x,latent_excitation=[[.1],[.2]]);np.testing.assert_allclose(y,[[1,.1],[.4,.2]]);assert audit['clipped_fraction']==.25
    with pytest.raises(ValueError):SourceActuatorMap(m.sources,m.actuators,m.weights,(),m.unobserved_actuators,'x')


def test_curated_paths_require_belly_and_units(tmp_path):
    p=tmp_path/'p.json';d={'kind':'curated_belly_polylines','units':'mm','frame':'test','provenance':'fixture','posture_deg':[0],'sources':[{'name':'FCR','region':'tendon','anatomical_provenance':'fixture','width_mm':3,'paths_mm':[[[0,0,0],[0,0,2]]]}]};p.write_text(json.dumps(d))
    with pytest.raises(ValueError):read_prior(p)
    d['sources'][0]['region']='muscle_belly';p.write_text(json.dumps(d));assert isinstance(read_prior(p),PolylinePrior)


def test_masked_sidecar_never_invents_sources(tmp_path):
    def js(n,d):p=tmp_path/n;p.write_text(json.dumps(d));return p
    rec=tmp_path/'r.npz';t=np.arange(4.);np.savez(rec,time=t,emg_rms=np.ones((4,2)))
    pose=tmp_path/'pose.npz';np.savez(pose,time=t,posture_deg=[0,np.nan,60,10],valid=[True,False,True,True]);meta={'recording':rec.name,'frame':'test','provenance':'fixture','prepared_sha256':file_sha(rec)};js('pose.json',meta)
    c=js('c.json',{'ids':['a','b'],'xyz_mm':[[0,0,0],[1,0,0]],'frame':'test','provenance':'fixture'})
    p=js('p.json',{'names':['s'],'posture_deg':[-20,20],'segments_mm':[[[[0,0,0],[0,0,1]]],[[[0,0,0],[0,0,1]]]],'width_mm':[1],'frame':'test','provenance':'fixture'})
    b=js('b.json',{'recording':rec.name,'provenance':'fixture','electrode_ids_in_recording_order':['a','b']});out=tmp_path/'out.npz'
    a=estimate_recording(rec,c,p,b,pose,out);assert a['n_valid']==2
    with np.load(out) as z:assert z['valid'].tolist()==[True,False,False,True];assert np.isnan(z['sources'][1:3]).all()
    meta['prepared_sha256']='wrong';js('pose.json',meta)
    with pytest.raises(ValueError,match='hash'):estimate_recording(rec,c,p,b,pose,tmp_path/'other.npz')


def test_sleeve_agreement_is_not_joint_angle():
    from emg2hand.orientation import sleeve_agreement
    t,phi,f,p=trial();r=Rotation.from_quat(f);offset=Rotation.from_euler('xyz',[30,45,10],degrees=True);q2=(r*offset).as_quat()
    a=sleeve_agreement(t,f,t,q2,t,0,.4,.15);np.testing.assert_allclose(a['relative_change_deg'],0,atol=1e-10)
    q2[40]=np.nan;a=sleeve_agreement(t,f,t,q2,t,0,.4,.15);assert not a['valid'][40]


def test_file_calibration_checks_parent_mount_and_hash(tmp_path,monkeypatch):
    import emg2hand.orientation as ori
    t,phi,f,p=trial();rec=tmp_path/'recording.npz';xdf=tmp_path/'rec.xdf';xdf.touch();np.savez(rec,time=t,emg_rms=np.ones((len(t),2)));rec.with_suffix('.json').write_text(json.dumps({'source':str(xdf)}))
    monkeypatch.setattr(ori,'load_xdf_streams',lambda path,names:{'fore':(t,f,{}),'parent':(t,p,{})})
    d={'calibration':vars(cfg()),'forearm':{'stream':'fore','mount':'forearm','columns':[0,1,2,3],'order':'xyzw','direction':'sensor_to_world'},'parent':{'stream':'parent','mount':'forearm','columns':[0,1,2,3],'order':'xyzw','direction':'sensor_to_world'}}
    c=tmp_path/'config.json';c.write_text(json.dumps(d));out=tmp_path/'pose.npz'
    with pytest.raises(ValueError,match='upper arm'):ori.calibrate_recording(rec,xdf,c,out)
    d['parent']['mount']='upper_arm';c.write_text(json.dumps(d));audit=ori.calibrate_recording(rec,xdf,c,out);assert audit['prepared_sha256']==file_sha(rec);np.testing.assert_allclose(np.load(out)['posture_deg'],phi,atol=1e-10)
    with pytest.raises(ValueError):ori.calibrate_recording(rec,xdf,c,out)


def test_orientation_demo_quality():
    from emg2hand.orientation_demo import fixture
    t,truth,r,f,a,c,p,summary=fixture();assert summary['relative_rmse_deg_on_common']<1e-9;assert summary['fixed_rmse_deg_on_common']>10;assert summary['relative_valid']<len(t);assert np.isnan(r['posture_deg'][~r['valid']]).all();assert len(c.ids)==37


def test_asynchronous_quaternions_and_sign():
    t=np.arange(0,4.01,.02);parent_t=np.arange(0,4.01,.04);target=np.arange(.01,3.99,.04)
    angle=lambda ts:20*np.maximum(ts-.6,0)
    def z(a):return Rotation.from_rotvec(np.c_[np.zeros_like(a),np.zeros_like(a),np.radians(a)])
    p=z(-12*np.maximum(parent_t-.6,0));f=z(8*np.maximum(t-.6,0))*Rotation.from_euler('xyz',[10,20,30],degrees=True)
    result,_=calibrate(t,f.as_quat(),target,cfg(positive_sign=-1),parent_time=parent_t,parent_q=p.as_quat());assert result['valid'].all();np.testing.assert_allclose(result['posture_deg'],-angle(target),atol=.21)
