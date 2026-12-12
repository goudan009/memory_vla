import numpy as np
import pytest
from benchmarks.b1k2026.data.realized_audit import metrics

def test_command_error_not_motion():
    q=np.array([[0.1],[0.1],[0.1]])
    a=np.array([[1.3],[0.1],[0.1]])
    d,v,w=metrics(q,a,q.copy())
    assert abs(d[0,0]+1.2)<1e-12
    assert not v.any()
    assert abs(w[0,0]+1.2)<1e-12

def test_real_jump_and_alignment():
    q=np.array([[0.1],[0.8],[0.9]])
    a=q.copy()
    b=np.array([[0.8],[0.9],[0.9]])
    d,v,w=metrics(q,a,b)
    assert abs(v[0,0]-.7)<1e-12 and v[-1,0]==0
    with pytest.raises(ValueError):
        metrics(q,a,a)
