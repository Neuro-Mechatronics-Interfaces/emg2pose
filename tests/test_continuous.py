import numpy as np
import pytest
from emg2hand.continuous import (Dynamics, JOINTS, select_angles, synthetic, segments,
                                 causal_history, splits, evaluate, metrics)


def test_angle_schema_requires_semantics():
    schema={j:{'column':i,'unit':'deg','sign':-1 if i==1 else 1,'zero':10} for i,j in enumerate(JOINTS)}
    np.testing.assert_allclose(select_angles([[10,20,100]],schema),[[0,-np.pi/18,np.pi/2]])
    with pytest.raises(ValueError): select_angles([[10,20,100]],{})
    schema[JOINTS[0]]['zero']=None
    with pytest.raises(ValueError): select_angles([[10,20,100]],schema)


def test_dynamics_stationary_and_symmetry():
    m=Dynamics();t=np.arange(60)*.02;u=np.tile([.1,.2,.05],(len(t),1));q,a,tau=m.simulate(t,u)
    qn,an,taun=m.simulate(t,-u)
    np.testing.assert_allclose(q,-qn);np.testing.assert_allclose(tau,-taun)
    assert np.all(m.simulate(t,np.zeros_like(u))[0]==0)
    assert np.all((a>=0)&(a<=1));assert np.allclose(a[:,0],an[:,1])
    with pytest.raises(ValueError):m.simulate([0,.2],u[:2])


def test_causal_history_no_trial_or_gap_leakage():
    d={'time':np.array([0,.02,.04,1,1.02,0,.02]),'trial_id':np.array(['a']*5+['b']*2),'emg_rms':np.arange(7.)[:,None]}
    h=causal_history(d,lags=(.04,))
    np.testing.assert_allclose(h[:,1],[0,0,0,3,3,5,5]);assert len(segments(d,np.arange(7)))==3


def test_full_fixture_out_of_fold_predictions():
    d=synthetic();pred,u,a,tau,fold,audit=evaluate(d,'trial',k=4)
    assert len(audit)==3 and len(np.unique(fold))==3
    for held,train,test in splits(d,'trial'):
        assert set(d['trial_id'][train]).isdisjoint(d['trial_id'][test])
        assert np.all(fold[test]==held)
    for arr in pred.values():assert np.isfinite(arr).all() and arr.shape==d['angles'].shape
    assert np.all(np.abs(u)<=1);assert np.all((a>=0)&(a<=1));assert len(metrics(d,pred))==15
    # Model-consistent synthetic fixture: smoke-test numerical accuracy only.
    assert np.sqrt(np.mean((pred['reduced_dynamics']-d['angles'])**2))<.1


def test_load_prepared_multi_session(tmp_path):
    import json
    from emg2hand.continuous import load_prepared
    schema={j:{'column':i,'unit':'rad','sign':1,'zero':0} for i,j in enumerate(JOINTS)}
    paths=[]
    for s in ['s1','s2']:
        p=tmp_path/f'{s}.npz';np.savez(p,time=[0,.02],emg_rms=np.ones((2,128)),angles=np.zeros((2,3)),trial_id=['1','1'],orientation=['n','n'],gesture=['g','g']);p.with_suffix('.json').write_text(json.dumps({'session':s,'subject':'sub-test'}));paths.append(p)
    with pytest.raises(ValueError,match='geometry manifest'):load_prepared(paths,schema)
    from emg2hand.geometry import Contact,Layout
    ids=[f'e{i}' for i in range(128)];Layout(tuple(Contact(e,'',i,0) for i,e in enumerate(ids))).write(tmp_path/'layout.csv')
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps({'layout_csv':'layout.csv','canonical_electrode_ids':ids,'recordings':{f'sub-test/{s}/{s}.npz':{'electrode_ids_in_recording_order':ids if s=='s1' else ids[::-1]} for s in ['s1','s2']}}))
    d=load_prepared(paths,schema,manifest);assert len(np.unique(d['trial_id']))==2 and len(np.unique(d['session']))==2 and d['layout'].ids==tuple(ids)


def test_batch_planning_read_only(tmp_path):
    from emg2hand.batch import prepare_batch
    root=tmp_path/'Data';p=root/'sub-test';(p/'labels').mkdir(parents=True);(p/'labels'/'trial_labels_s1.csv').touch();(p/'s1').mkdir();(p/'s1'/'sub-test_s1_task-emg2hand_run-001_eeg.xdf').touch()
    out=tmp_path/'Results';r=prepare_batch(root,'sub-test',['s1','s2'],out)
    assert [v['status'] for v in r]==['ready','missing recording'] and not out.exists()
    (p/'s1'/'sub-test_s1_task-emg2hand_run-001_emg.xdf').touch()
    assert prepare_batch(root,'sub-test',['s1'],out)[0]['status']=='ambiguous recording'
    with pytest.raises(ValueError):prepare_batch(root,'sub-test',['s1'],root/'outputs',execute=True)


def test_selected_missing_targets_fail_clearly():
    import pytest
    q=np.zeros((5,4));q[:,2]=np.nan
    schema={name:{'column':i,'unit':'rad','sign':1,'zero':0} for i,name in enumerate(JOINTS)}
    with pytest.raises(ValueError,match='selected joint targets contain missing values'):
        select_angles(q,schema)
    schema[JOINTS[2]]['column']=3
    assert np.isfinite(select_angles(q,schema)).all()


def test_load_prepared_keeps_complete_selected_rows_and_splits_dropout(tmp_path):
    import json
    from emg2hand.continuous import load_prepared
    from emg2hand.dataset import paired_windows

    fs = 2000
    emg_time = np.arange(2 * fs) / fs
    angle_time = np.arange(0, 2, .02)
    angles = np.column_stack((angle_time, 2 * angle_time, 3 * angle_time, np.full(len(angle_time), np.nan)))
    angles[(angle_time > .9) & (angle_time < 1.1), 1] = np.nan
    prepared, _ = paired_windows(
        emg_time, np.sin(2 * np.pi * 70 * emg_time)[:, None], angle_time, angles,
        [('1', 'flex', 'neutral', .1, 1.8)], fs,
    )
    complete = prepared['angle_valid'][:, :3].all(axis=1)
    assert complete.any() and not complete.all()
    # A false validity bit must exclude a row even if its value is finite.
    prepared['angles'][~complete, 1] = 999.
    path = tmp_path / 'partial.npz'
    np.savez_compressed(path, **prepared)
    path.with_suffix('.json').write_text(json.dumps({'subject': 'sub-test', 'session': 's1'}))
    schema = {name: {'column': i, 'unit': 'rad', 'sign': 1, 'zero': 0} for i, name in enumerate(JOINTS)}

    result = load_prepared([path], schema)
    np.testing.assert_array_equal(result['source_index'], np.flatnonzero(complete))
    np.testing.assert_array_equal(result['time'], prepared['time'][complete])
    blocks = segments(result, np.arange(len(result['time'])))
    assert len(blocks) == 2
    history = causal_history(result, lags=(.04,))
    assert history[blocks[1][0], 1] == result['emg_rms'][blocks[1][0], 0]
    # A surviving pair can't infer a regular interval across a removed row.
    sparse = {'time': np.array([0., .04]), 'trial_id': np.array(['t', 't']),
              'source_index': np.array([0, 2])}
    assert [part.tolist() for part in segments(sparse, [0, 1])] == [[0], [1]]
