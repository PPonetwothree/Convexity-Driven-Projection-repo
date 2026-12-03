import numpy as np
from src.cdp.benchmarks import cloud,warehouse_obstacles
from src.cdp.config import CFG
from src.cdp.randomness import rng
from src.cdp.statistics import bootstrap_indices

def test_calibration_uses_fitting_transform():
    A,X,t=cloud('annulus',100,99)
    B,C,u=cloud('annulus',100,99,calibration=True,transform=t)
    assert u==t
    assert not np.allclose(B.mean(0),0)
    assert not np.array_equal(X,C)
    assert np.allclose(A.mean(0),0,atol=1e-14)
    # The transformation does not depend on how many calibration points are requested.
    _,_,u2=cloud('annulus',150,99,calibration=True,transform=t)
    assert u2==t

def test_bootstrap_is_a_hierarchy_of_realization_blocks():
    idx=bootstrap_indices().reshape(CFG['bootstrap']['repetitions'],len(CFG['benchmarks']),len(CFG['seeds']))
    cluster=idx//len(CFG['seeds'])
    assert np.all(cluster==cluster[:,:,:1])
    assert (idx>=0).all() and (idx<60).all()
    assert np.array_equal(idx.reshape(-1,60),bootstrap_indices())

def test_warehouse_definition_and_sampling_agree():
    A,_,t=cloud('warehouse_layout',100,99);raw=A*t['scale']+t['center']
    assert all(abs((b-a)-CFG['geometry']['warehouse_obstacle_side'])<1e-14 for a,b,c,d in warehouse_obstacles())
    for a,b,c,d in warehouse_obstacles():
        assert not np.any((raw[:,0]>=a)&(raw[:,0]<=b)&(raw[:,1]>=c)&(raw[:,1]<=d))
