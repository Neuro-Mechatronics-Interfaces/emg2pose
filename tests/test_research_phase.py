import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from research_phase import signal_audit, imu_audit, distance, features, paired_metrics, decoder
from test_human_workflow_scripts import dataset

def test_signal_arbitrary_geometry():
    x=np.array([[1,2,3],[1,2,3],[2,4,6],[2,4,6.]])
    r=signal_audit(x,np.array([1,1,2,2]),np.array(['a']*4),np.array(['neutral']*2+['supinated']*2))
    assert r['channels']==3
    assert r['matched_gesture_shift'][0]['cosine_distance']==pytest.approx(0)
    assert r['matched_gesture_shift'][0]['amplitude_ratio']==pytest.approx(2)
    assert r['by_orientation']['neutral']['constant_channels']==[0,1,2]

def test_imu_unsigned_and_gap():
    t=np.array([0.,.05,.1,.4,.45]);q=Rotation.from_euler('x',np.array([0,10,20,30,40])[:,None],degrees=True).as_quat();p=Rotation.from_quat(q).as_matrix();q[1]*=-1
    assert distance(q[0],q[1])==pytest.approx(10)
    assert distance(q[0,[3,0,1,2]],q[1,[3,0,1,2]])==pytest.approx(10)
    target=np.array([0.,.05,.1,.2,.4,.45]);pp=Rotation.from_euler('x',np.array([0,10,20,25,30,40])[:,None],degrees=True).as_matrix()
    r=imu_audit({'imu':(t,q,{})},target,np.zeros(6),np.array(['a']*6),np.array(['neutral']*6),pp,np.ones(6,bool))
    assert r['streams']['imu']['aligned_coverage']==pytest.approx(5/6)
    assert r['streams']['imu']['trial_excursion'][0]['absolute_excursion_difference_deg'][2]<1e-5

def test_features_and_masks():
    d=dict(h=np.ones((3,4)),orientation=np.array(['neutral','pronated','supinated']),y=np.array([[1.],[2.],[np.nan]]),v=np.array([[1],[1],[0]],bool),trial=np.array(['a','a','b']))
    assert features(d,'nominal')[:,-1].tolist()==[0,-1,1]
    p=np.array([[[1,2]],[[3,2]],[[9,9]]]);r=paired_metrics(d,p,['a','b']);assert r['all']['common_scored_coverage']==pytest.approx(2/3);assert r['all']['macro_trial_rmse_deg']['a']==pytest.approx(np.sqrt(.5))

def test_decoder(dataset):
    torch=pytest.importorskip('torch');torch.set_num_threads(1)
    from benchmark_human_extended import load_session
    d=load_session(dataset,'sub-001','ses-008',0,3);r,p=decoder(d,1,'cpu');assert p['repeat'].shape==(len(d['y']),3,6);assert r['summary']['repeat']['all']['common_scored_coverage']==pytest.approx(d['v'].mean());assert all(not set(f['train_trials'])&set(f['test_trials']) for f in r['folds'])

def test_cli_synthetic_export(dataset,tmp_path):
    pytest.importorskip("torch", reason="The synthetic export runs the optional neural decoder")
    import shutil,json,subprocess
    root=tmp_path/'project';(root/'Results').mkdir(parents=True);shutil.copytree(dataset/'processed',root/'Results'/'processed')
    cmd=[sys.executable,str(Path(__file__).resolve().parents[1]/'scripts'/'research_phase.py'),'--project-root',str(root),'--sessions','ses-008','--run-id','synthetic-test','--skip-imu','--epochs','1','--device','cpu']
    p=subprocess.run(cmd,capture_output=True,text=True,env={**__import__('os').environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},check=True)
    out=root/'Results'/'next_phase'/'synthetic-test';assert json.loads((out/'summary.json').read_text(encoding='utf-8'))['ses-008']['decoder']=='complete'
    assert (out/'ses-008'/'decoder.npz').exists();assert (out/'ses-008'/'registration_readiness.json').exists()
    assert subprocess.run(cmd,capture_output=True).returncode!=0
