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
