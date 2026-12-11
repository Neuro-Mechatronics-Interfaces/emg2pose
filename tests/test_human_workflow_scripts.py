"""Regression tests using synthetic streams only; no participant data."""
import sys,json,subprocess,os
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_human_extended import load_session,run
from benchmark_orientation_oracle import run as oracle
from calibrate_palm_reference import calibrate
from prepare_ik_targets import local_targets
from fit_model_landmarks import fit_frame,palm_local
from report_human_benchmark import build

@pytest.fixture
def dataset(tmp_path):
    p=tmp_path/'processed';p.mkdir();rng=np.random.default_rng(2)
    for s in ['ses-008','ses-007']:
        n=18*60; t=np.concatenate([100+i*3+np.arange(60)*.02 for i in range(18)]);tid=np.repeat(np.arange(18).astype(str),60);g=np.repeat(np.tile(np.repeat(['hand_open','index_flex'],3),3),60);o=np.repeat(np.repeat(['neutral','pronated','supinated'],6),60);x=rng.uniform(.1,2,(n,7));y=20+10*x[:,:3];v=np.ones_like(y,bool);v[::5,1]=False;y[~v]=np.nan
        lm=rng.normal(0,.01,(n,21,3));lm[:,:,0]+=.1;lm[:,0]=[.1,0,0];lm[:,9]=[.2,0,0];lm[:,5]=[.19,.04,0];lm[:,17]=[.19,-.04,0];rot=np.broadcast_to(np.eye(3),(n,3,3)).copy()
        common=dict(time=t,trial_id=tid,gesture=g,orientation=o);stem=f'sub-001_{s}_run-001';np.savez_compressed(p/f'{stem}_prepared.npz',**common,emg_rms=x);(p/f'{stem}_prepared.json').write_text('{}');np.savez_compressed(p/f'{stem}_landmark_orientation_slot0.npz',**common,bend_angles_deg=y,bend_valid=v,angle_names=np.array(['a','b','c']),landmarks=lm,landmark_valid=np.ones((n,21),bool),palm_rotation_matrix=rot,palm_orientation_valid=np.ones(n,bool));(p/f'{stem}_landmark_orientation_slot0.json').write_text('{}')
    return tmp_path

def test_extended_and_report(dataset):
    d=load_session(dataset,'sub-001','ses-008',0,3);r,p=run(d,3,10.,2)
    assert set(p)=={'repeat','orientation'}
    for f in r['folds']:assert not set(f['train_trials'])&set(f['test_trials'])
    assert np.isfinite(p['repeat']).all()
    assert r['summary']['repeat']['all']['common_scored_coverage']==pytest.approx(d['v'].mean())
    out=dataset/'p.npz';np.savez(out,time=d['t'],trial_id=d['trial'],gesture=d['gesture'],orientation=d['orientation'],target_deg=d['y'],target_valid=d['v'],angle_names=d['names'],models=np.array(['mean','ridge','temporal_ridge','nmf_ridge','temporal_nmf_ridge']),**{s+'_predictions_deg':v for s,v in p.items()});out.with_suffix('.json').write_text(json.dumps(r));build(out,out.with_suffix('.json'),out.with_suffix('.html'));assert 'Trial explorer' in out.with_suffix('.html').read_text(encoding="utf-8")

def test_cross_session_partitions(dataset):
    from benchmark_human_extended import partitions
    a,b=[load_session(dataset,'sub-001',s,0,3) for s in ['ses-008','ses-007']];d={k:np.concatenate([a[k],b[k]]) for k in ('trial','gesture','orientation','session')};seen={}
    for s,f,tr,te in partitions(d):
        assert not set(d['trial'][tr])&set(d['trial'][te]);seen.setdefault(s,np.zeros(len(tr),int));seen[s][te]+=1
        if s=='session_orientation':assert not set(d['session'][tr])&set(d['session'][te]) and not set(d['orientation'][tr])&set(d['orientation'][te])
    assert all(np.all(v==1) for v in seen.values())

def test_oracle(dataset):
    d=load_session(dataset,'sub-001','ses-008',0,3);r,p=oracle(d,10.);assert np.isfinite(p).all();assert r['all']['coverage']==pytest.approx(d['v'].mean())

def test_calibration_and_palm_local(dataset):
    p=dataset/'processed/sub-001_ses-008_run-001_landmark_orientation_slot0.npz'
    with np.load(p) as d:
        t=d['time'];roll,tilt,proxy,a=calibrate(t,d['palm_rotation_matrix'],d['palm_orientation_valid'],d['trial_id'],d['gesture'],d['orientation'],t[0],t[50]);assert np.nanmax(abs(proxy))<1e-8
        with pytest.raises(ValueError):calibrate(t,d['palm_rotation_matrix'],d['palm_orientation_valid'],d['trial_id'],d['gesture'],d['orientation'],t[0],t[70])
        x=d['landmarks'];r=d['palm_rotation_matrix'];v=d['landmark_valid'];pv=d['palm_orientation_valid'];q,ok=local_targets(x,r,v,pv);rot=Rotation.from_euler('z',50,degrees=True).as_matrix();qq,ok2=local_targets(x@rot.T+2,rot@r,v,pv);np.testing.assert_allclose(q,qq,atol=1e-12);assert np.array_equal(ok,ok2)

def test_ik_optimizer():
    rng=np.random.default_rng(3);a=rng.normal(size=(21,3,2));base=rng.normal(size=(21,3));f=lambda z:(base+np.einsum('ijk,k->ij',a,z),np.array([]));x=np.array([.1,.3]);target=f(x)[0];fit=fit_frame(f,target,np.ones(21,bool),np.zeros(2),np.array([-1,-1]),np.ones(2),tolerance=.001,eq_tolerance=.001);assert fit['success'];np.testing.assert_allclose(fit['x'],x,atol=1e-6)
    bad=lambda z:(f(z)[0],np.array([.1]));assert not fit_frame(bad,target,np.ones(21,bool),np.zeros(2),np.array([-1,-1]),np.ones(2),tolerance=.001,eq_tolerance=.001)['success']
    assert fit_frame(f,target,np.arange(21)<5,np.zeros(2),np.array([-1,-1]),np.ones(2),tolerance=.001,eq_tolerance=.001) is None

def test_mlp(dataset):
    torch=pytest.importorskip('torch');torch.set_num_threads(1)
    from benchmark_temporal_mlp import run as mlp
    d=load_session(dataset,'sub-001','ses-008',0,3);r,p=mlp(d,epochs=1,device='cpu');assert set(p)=={'repeat','orientation'};assert np.isfinite(p['repeat']).all()

@pytest.fixture
def workflow_source(dataset):
    root = dataset / 'raw'
    folder = root / 'sub-001' / 'ses-008'
    folder.mkdir(parents=True)
    source = folder / 'sub-001_ses-008_task-emg2hand_run-001_eeg.xdf'
    source.touch()
    labels = folder.parent / 'labels' / 'trial_labels_ses-008.csv'
    labels.parent.mkdir()
    labels.touch()
    script = Path(__file__).resolve().parents[1] / 'scripts/run_human_workflow.py'
    command = [sys.executable, str(script), '--data-root', str(root)]
    return source, labels, command


def test_workflow_dry_run(dataset, workflow_source):
    _, _, command = workflow_source
    out = dataset / 'fresh'
    p = subprocess.run([*command, '--results-root', str(out)], capture_output=True, text=True, check=True)
    assert 'Dry run only' in p.stdout and not out.exists()


def test_workflow_rejects_unversioned_prepared_cache(dataset, workflow_source):
    _, _, command = workflow_source
    p = subprocess.run([*command, '--results-root', str(dataset)], capture_output=True, text=True)
    assert p.returncode and 'prepared_schema_version' in p.stderr
    assert not (dataset/'processed/sub-001_ses-008_extended_slot0.npz').exists()

def test_workflow_execute_from_prepared(dataset, workflow_source):
    from emg2hand.dataset import PREPARED_SCHEMA_VERSION
    from emg2hand.io import file_sha256
    from audit_reconstruct_landmarks_orientation import REF

    source, labels, command = workflow_source
    prep = dataset/'processed/sub-001_ses-008_run-001_prepared.npz'
    kin = dataset/'processed/sub-001_ses-008_run-001_landmark_orientation_slot0.npz'
    with np.load(prep, allow_pickle=False) as captured:
        data = dict(captured)
    data['angles'] = np.zeros((len(data['time']), 28))
    data['angle_valid'] = np.ones_like(data['angles'], dtype=bool)
    np.savez_compressed(prep, **data)
    prep.with_suffix('.json').write_text(json.dumps(dict(
        prepared_schema_version=PREPARED_SCHEMA_VERSION, subject='sub-001', session='ses-008',
        source=str(source), source_sha256=file_sha256(source),
        labels=str(labels), labels_sha256=file_sha256(labels),
        emg_stream='OpenEphys_EMG', angle_stream='StereoHandTracker_Angles',
    )), encoding='utf-8')
    kin.with_suffix('.json').write_text(json.dumps(dict(
        schema_revision=REF, source=str(source), source_sha256=file_sha256(source),
        prepared=str(prep), prepared_sha256=file_sha256(prep), max_gap_s=.1, neutral_interval_s=[None, None],
        laterality='right', hand_slot=0,
    )), encoding='utf-8')
    cmd = [*command, '--results-root', str(dataset)]
    p = subprocess.run([*cmd, '--execute'], capture_output=True, text=True, check=True)
    assert 'Done.' in p.stdout
    for stem in ['sub-001_ses-008_extended_slot0','sub-001_ses-008_orientation_oracle_slot0','sub-001_ses-008_run-001_landmark_orientation_slot0_ik_targets']:
        assert (dataset/'processed'/f'{stem}.npz').exists() and (dataset/'processed'/f'{stem}.json').exists()
    assert (dataset/'processed/sub-001_ses-008_extended_slot0.html').exists()
    resumed = subprocess.run([*cmd, '--execute'], capture_output=True, text=True, check=True)
    assert 'SKIP verified:' in resumed.stdout and 'RUN prepare-batch' not in resumed.stdout
    script = Path(__file__).resolve().parents[1] / 'scripts/review_landmark_trial.py'
    extended_receipt = dataset/'processed/sub-001_ses-008_extended_slot0.npz.workflow.json'
    receipt = json.loads(extended_receipt.read_text(encoding='utf-8'))
    helper = str(script.with_name('benchmark_masked_human.py'))
    assert receipt['inputs'][helper] == file_sha256(helper)
    oracle_receipt = dataset/'processed/sub-001_ses-008_orientation_oracle_slot0.npz.workflow.json'
    oracle_provenance = json.loads(oracle_receipt.read_text(encoding='utf-8'))
    for name in ('benchmark_masked_human.py', 'benchmark_human_extended.py'):
        dependency = script.with_name(name)
        assert oracle_provenance['inputs'][str(dependency)] == file_sha256(dependency)
    subprocess.run([sys.executable,str(script),'--results-root',str(dataset),'--trial','0'],capture_output=True,text=True,check=True)
    assert (dataset/'processed/sub-001_ses-008_run-001_landmark_orientation_slot0_trial_0.html').exists()

    wrong_hand = subprocess.run([*cmd, '--laterality', 'left'], capture_output=True, text=True)
    assert wrong_hand.returncode and 'laterality' in wrong_hand.stderr
    original_kin = kin.read_bytes()
    with kin.open('ab') as stream:
        stream.write(b'stale')
    stale_input = subprocess.run(cmd, capture_output=True, text=True)
    assert stale_input.returncode and 'inputs' in stale_input.stderr
    kin.write_bytes(original_kin)
    labels.write_text('labels changed', encoding='utf-8')
    stale_labels = subprocess.run(cmd, capture_output=True, text=True)
    assert stale_labels.returncode and 'labels_sha256' in stale_labels.stderr

def test_nmf_lag_deduplication(dataset):
    from benchmark_human_extended import nmf_features
    from sklearn.decomposition import NMF
    d=load_session(dataset,'sub-001','ses-008',0,3);a=d['orientation']!='supinated';b=~a;x=d['x'];h=d['h'];za,zb,ha,hb,it=nmf_features(x,h,a,b,2,3,d['session'],d['idx']);scale=np.sqrt(np.mean(x[a]**2,axis=0));m=NMF(n_components=2,init='nndsvda',random_state=42,max_iter=2000,tol=1e-4).fit(x[a]/scale);expected=m.transform(h[b].reshape(-1,x.shape[1])/scale).reshape(len(hb),-1);np.testing.assert_allclose(hb,expected,atol=5e-3,rtol=5e-3)
