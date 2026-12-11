import numpy as np
from emg2hand.dataset import paired_windows,read_trials
import pytest

def test_paired_trial_and_gap():
    fs=2000;t=np.arange(8000)/fs;x=np.sin(2*np.pi*70*t)[:,None];qt=np.r_[np.arange(0,1,.02),np.arange(1.4,4,.02)];q=qt[:,None]
    d,a=paired_windows(t,x,qt,q,[('1','flex','neutral',.1,1.8),('2','extend','pronated',2,3.5)],fs)
    np.testing.assert_allclose(d['time'],d['angles'][:,0]);assert not np.any((d['time']>1.02)&(d['time']<1.38));assert np.all(d['time'][d['trial_id']=='2']>=2.2);assert a[0]['rejected_windows']>0

def test_overlapping_labels(tmp_path):
    p=tmp_path/'labels.csv';p.write_text('session,session_trial_idx,gesture,orientation,t_on,t_off\ns,1,g,n,0,2\ns,2,g,n,1,3\n')
    with pytest.raises(ValueError,match='overlapping'):read_trials(p,'s')


def test_missing_hand_keeps_original_columns_and_valid_windows():
    fs=2000;t=np.arange(4000)/fs;x=np.sin(2*np.pi*70*t)[:,None];qt=np.arange(0,2,.02)
    q=np.column_stack([np.tile(qt[:,None],(1,14)),np.full((len(qt),14),np.nan)])
    trials=[('1','flex','neutral',.1,1.8)]
    d,a=paired_windows(t,x,qt,q,trials,fs)
    ref,_=paired_windows(t,x,qt,q[:,:14],trials,fs)
    np.testing.assert_array_equal(d['time'],ref['time'])
    np.testing.assert_array_equal(d['emg_rms'],ref['emg_rms'])
    assert d['angles'].shape==(len(ref['time']),28)
    assert d['angle_valid'][:,:14].all() and not d['angle_valid'][:,14:].any()
    assert np.isnan(d['angles'][:,14:]).all()
    assert a[0]['partial_angle_windows']==len(d['time']) and a[0]['full_angle_windows']==0


def test_partial_dropout_and_gaps_not_imputed():
    fs=2000;t=np.arange(6000)/fs;x=np.sin(2*np.pi*70*t)[:,None]
    qt=np.r_[np.arange(0,1,.02),np.arange(1.4,3,.02)];q=np.column_stack([qt,qt])
    q[(qt>.5)&(qt<.8),1]=np.nan
    q[(qt>2)&(qt<2.4),:]=np.nan
    d,a=paired_windows(t,x,qt,q,[('1','flex','neutral',.1,2.8)],fs)
    mask=d['angle_valid'];time=d['time']
    assert np.array_equal(mask,np.isfinite(d['angles']))
    assert ((time>.55)&(time<.75)&~mask[:,1]&mask[:,0]).any()
    assert not ((time>1.02)&(time<1.38)).any()
    assert not ((time>2.05)&(time<2.35)).any()
    assert a[0]['rejected_no_angles']>0 and a[0]['rejected_time_gap']>0


def test_all_missing_angles_rejected():
    fs=2000;t=np.arange(4000)/fs;x=np.sin(2*np.pi*70*t)[:,None];qt=np.arange(0,2,.02)
    with pytest.raises(ValueError,match='no valid synchronized windows.*rejected_no_angles'):
        paired_windows(t,x,qt,np.full((len(qt),3),np.nan),[('1','flex','neutral',.1,1.8)],fs)


def test_prepare_preserves_mask_and_metadata(tmp_path,monkeypatch):
    import json
    from emg2hand import dataset
    fs=2000;t=np.arange(4000)/fs;x=np.sin(2*np.pi*70*t)[:,None];qt=np.arange(0,2,.02)
    q=np.column_stack([qt,np.full(len(qt),np.nan)])
    info={'nominal_srate':[str(fs)]};qi={'desc':[{'channels':[{'channel':[{'label':['a']},{'label':['b']}]}]}]}
    monkeypatch.setattr(dataset,'load_xdf_streams',lambda *args: {'OpenEphys_EMG':(t,x,info),'StereoHandTracker_Angles':(qt,q,qi)})
    labels=tmp_path/'labels.csv';labels.write_text('session,session_trial_idx,gesture,orientation,t_on,t_off\ns,1,g,n,0.1,1.8\n')
    xdf = tmp_path / 'sub-001_fake.xdf'
    xdf.write_bytes(b'synthetic stream source')
    out=tmp_path/'prepared.npz';d,_=dataset.prepare_xdf(xdf,labels,'s',out)
    with np.load(out,allow_pickle=False) as z: np.testing.assert_array_equal(z['angle_valid'],d['angle_valid'])
    meta=json.loads(out.with_suffix('.json').read_text())
    assert meta['angle_columns']==2 and meta['angle_valid_counts']==[len(d['time']),0]
    assert meta['angle_channel_metadata'][1]['label']==['b']
    assert meta['prepared_schema_version'] == dataset.PREPARED_SCHEMA_VERSION
    assert meta['source_sha256'] == dataset.file_sha256(xdf)
    assert meta['labels_sha256'] == dataset.file_sha256(labels)
