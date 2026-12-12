import numpy as np
import pytest
from benchmarks.b1k2026.data.realized_actions import relabel_episode, rewrite_table

def test_next_state_and_terminal():
    q=np.arange(4*61,dtype=np.float32).reshape(4,61)/100
    a=np.arange(4*23,dtype=np.float32).reshape(4,23)/100
    r=relabel_episode(q,a)
    for s,p,d in ((53,3,4),(3,7,7),(28,15,7)):
        np.testing.assert_array_equal(r[:-1,p:p+d],q[1:,s:s+d])
        np.testing.assert_array_equal(r[-1,p:p+d],q[-1,s:s+d])
    np.testing.assert_array_equal(r[:,[0,1,2,14,22]],a[:,[0,1,2,14,22]])
    with pytest.raises(ValueError):
        relabel_episode(q[:1],a[:1])

def test_table_no_cross_episode():
    pa=pytest.importorskip('pyarrow')
    q=np.arange(6*61,dtype=np.float32).reshape(6,61)/100
    a=np.arange(6*23,dtype=np.float32).reshape(6,23)/100
    t=pa.table({'episode_index':[8000]*3+[8001]*3,'frame_index':[0,1,2]*2,
        'observation.state':pa.array(q.tolist(),type=pa.list_(pa.float32(),61)),
        'action':pa.array(a.tolist(),type=pa.list_(pa.float32(),23))})
    result,stats=rewrite_table(t,{8000:3,8001:3})
    assert result.schema==t.schema
    assert result['observation.state']==t['observation.state']
    b=np.array(result['action'].to_pylist())
    np.testing.assert_array_equal(b[2,7:14],q[2,3:10])
    np.testing.assert_array_equal(b[3,7:14],q[4,3:10])
    assert set(stats)=={8000,8001}
    with pytest.raises(ValueError):
        rewrite_table(t,{8000:3})
