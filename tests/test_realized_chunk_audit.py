import numpy as np
import pytest
from benchmarks.b1k2026.data.realized_chunk_audit import chunk_pair

def test_full_horizon_static():
    q=np.zeros((25,2));a=q+.003
    old,new,mask=chunk_pair(q,a,q.copy())
    assert old.shape==(10,16,2)
    assert np.allclose(old,.003)
    assert not new.any() and mask.all()

def test_motion_and_end():
    q=np.arange(20,dtype=float)[:,None]*.01
    b=np.concatenate([q[1:],q[-1:]])
    _,new,mask=chunk_pair(q,q,b)
    assert np.allclose(new[0,:,0],np.arange(1,17)*.01)
    assert new[-1,-1,0]==new[-1,-2,0]
    assert not mask.any()
    with pytest.raises(ValueError):chunk_pair(q,q,q)
