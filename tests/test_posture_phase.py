import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from posture_phase import causal_quat,quat_features,fit_roll,project_roll,wrist_proxy,pooled_variants,run_models,pose_report
from benchmark_human_extended import load_session
from test_human_workflow_scripts import dataset


def test_causal_no_future_or_stale():
    t=np.array([0.,.05,.2,.3]);q=Rotation.from_euler('x',np.array([0,20,40,60])[:,None],degrees=True).as_quat();q[2]=np.nan
    out,ok,age=causal_quat(t,q,np.array([-.1,.025,.08,.16,.21,.31]));assert ok.tolist()==[False,True,True,False,False,True];np.testing.assert_allclose(out[1],q[0]);assert age[2]==pytest.approx(.03)
    np.testing.assert_allclose(quat_features(out,ok),quat_features(-out,ok));assert not quat_features(out,ok)[0].any()


def synthetic_pose():
    o=np.repeat(['pronated','neutral','supinated','neutral'],30);tr=np.repeat(['0','1','2','3'],30);g=np.repeat(['hand_open']*3+['wrist_flex'],30);roll=np.repeat([-60.,0,65,30],30);q=Rotation.from_euler('x',roll[:,None],degrees=True).as_quat();p=(Rotation.from_euler('x',roll[:,None],degrees=True)*Rotation.from_euler('y',np.repeat([0,0,0,40],30)[:,None],degrees=True)).as_matrix();return q,p,tr,g,o,roll


def test_roll_and_wrist():
    q,p,tr,g,o,truth=synthetic_pose();valid=np.ones(len(q),bool)
    for z in (q,q[:,[3,0,1,2]],-q):
        zero,axis,cal=fit_roll(z,valid,tr,g,o);r,res=project_roll(z,valid,zero,axis);np.testing.assert_allclose(r,truth,atol=1e-6);assert np.max(res)<1e-5
        rel,tilt,ok,info=wrist_proxy(r,valid,p,valid,tr,cal['calibration_trials']);np.testing.assert_allclose(tilt[-30:,0],40,atol=1e-6);np.testing.assert_allclose(tilt[-30:,1],0,atol=1e-6);assert ok.all()
    q[30:60]=Rotation.from_euler('x',np.linspace(-45,45,30)[:,None],degrees=True).as_quat()
    with pytest.raises(ValueError):fit_roll(q,valid,tr,g,o)


def test_missing_and_export(tmp_path):
    q,p,tr,g,o,truth=synthetic_pose();valid=np.ones(len(q),bool);valid[:30]=False;q[~valid]=np.nan
    r=pose_report(tmp_path,np.arange(len(q))*.02,tr,g,o,p,np.ones(len(q),bool),q,valid);assert r['roll_coverage']==0 and r['wrist_coverage']==0
    with np.load(tmp_path/'pose_candidate.npz') as a:assert np.isnan(a['roll_proxy_deg']).all()


def test_pooled_and_imu_models(dataset):
    torch=pytest.importorskip('torch');torch.set_num_threads(1)
    a,b=[load_session(dataset,'sub-001',s,0,3) for s in ['ses-007','ses-008']];d={k:np.concatenate([a[k],b[k]]) for k in ('x','h','t','trial','gesture','orientation','session','y','v','idx')};d['names']=a['names'];r,p=run_models(d,pooled_variants(d),1,'cpu');assert set(p)=={'repeat','orientation','session','session_orientation'};assert all(np.isfinite(v).all() for v in p.values());assert all(not set(f['train_trials'])&set(f['test_trials']) for f in r['folds']);assert r['summary']['session']['all']['common_scored_coverage']==pytest.approx(d['v'].mean())
    f=quat_features(np.tile([0,0,0,1.],(len(a['y']),1)),np.arange(len(a['y']))%2==0);z=np.log1p(a['h']);r,p=run_models(a,[('log',z),('log_imu1',np.column_stack((z,f)))],1,'cpu');assert p['repeat'].shape==(len(a['y']),3,4)



def test_successful_pose_export(tmp_path):
    q,p,tr,g,o,truth=synthetic_pose();valid=np.ones(len(q),bool)
    r=pose_report(tmp_path,np.arange(len(q))*.02,tr,g,o,p,valid,q,valid)
    assert r['roll_coverage']==1 and r['wrist_coverage']==1 and r['calibration_windows']==90
    with np.load(tmp_path/'pose_candidate.npz') as a:
        assert a['calibration_trial'].sum()==90
        np.testing.assert_allclose(a['wrist_distal_tilt_deg'][-30:,0],40,atol=1e-6)


def test_cli_pooled_synthetic(dataset,tmp_path,monkeypatch):
    import json,shutil
    import posture_phase as pp
    torch=pytest.importorskip('torch');torch.set_num_threads(1)
    root=tmp_path/'project';(root/'Results'/'configs').mkdir(parents=True);shutil.copytree(dataset/'processed',root/'Results'/'processed')
    (root/'Results'/'configs'/'channel_confirmation.local.json').write_text(json.dumps(dict(subject='sub-001',sessions=['ses-007','ses-008'],same_recorded_channel_identities_and_order=True,evidence='synthetic test')),encoding='utf-8')
    # Synthetic stream injection; not an XDF parsing test.
    for s in ['ses-007','ses-008']:
        file=root/'Results'/'processed'/f'sub-001_{s}_run-001_prepared.npz'
        with np.load(file) as a: data={k:a[k] for k in a.files}
        data['angles']=np.zeros((len(data['time']),28));np.savez_compressed(file,**data)
    def streams(root,subject,s,t,old,prep):
        with np.load(prep) as a:o=a['orientation'];roll=np.array([{'neutral':0,'pronated':-60,'supinated':60}[x] for x in o],float)
        return {pp.IMUS[0]:(t,Rotation.from_euler('x',roll[:,None],degrees=True).as_quat(),{})}
    monkeypatch.setattr(pp,'get_streams',streams)
    monkeypatch.setattr(sys,'argv',['posture_phase','--project-root',str(root),'--sessions','ses-007','ses-008','--run-id','test','--epochs','1','--device','cpu'])
    pp.main();out=root/'Results'/'posture_phase'/'test';report=json.loads((out/'summary.json').read_text(encoding='utf-8'));assert report['pooled']=='complete' and report['ses-007']['imu_decoder']=='complete';assert (out/'pooled_decoder.npz').exists();assert (out/'ses-008'/'pose_candidate.npz').exists()
    with pytest.raises(FileExistsError):pp.main()
