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
