import numpy as np
from emg2hand.benchmark import folds,evaluate

def test_joint_holdout():
    rows=np.array([(s,g,o) for s in ('a','b','c') for g in ('g1','g2') for o in ('n','p','s')])
    for held,train,test in folds(rows,'session_orientation'):
        s,o=held.split('/')
        assert np.all(rows[train,0]!=s) and np.all(rows[train,2]!=o)
        assert np.all(rows[test,0]==s) and np.all(rows[test,2]==o)
        assert not (train&test).any()

def test_synthetic_recovery():
    rows=np.array([(s,g,o) for s in ('a','b','c') for g in ('g1','g2') for o in ('n','p','s')]);x=np.array([[1.,.01,.01] if r[1]=='g1' else [.01,1.,.01] for r in rows]);r=evaluate(rows,x,k=2)
    assert len(r)==30 and all(v['accuracy']==1 for v in r)
