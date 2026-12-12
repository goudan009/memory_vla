import ast
from pathlib import Path
import numpy as np
import pytest

source=Path(__file__).resolve().parents[1]/'benchmarks/b1k2026/simulation/behavior_earlier.py'
tree=ast.parse(source.read_text())
ns={'LABEL_PHASES':('label_replay_all','label_replay_static'),'MODE':'behavior_earlier_positive'}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('validate_request','candidate_actions')],type_ignores=[]),str(source),'exec'),ns)

def test_candidates():
    q=np.zeros((50,61))
    a=np.zeros((50,23))
    a[:,7:14]=np.deg2rad(.2)
    a[:,15:22]=.3
    a[:,[0,1,2,14,22]]=.8
    q[:,3]=np.arange(50)*.02
    q[:,4]=np.deg2rad(.1)
    static,stats=ns['candidate_actions'](q,a,'label_replay_static',start=0,count=20)
    assert np.array_equal(static[:,7],a[:20,7])
    assert np.allclose(static[:,8],q[1:21,4])
    assert np.array_equal(static[:,15:],a[:20,15:])
    full,_=ns['candidate_actions'](q,a,'label_replay_all',start=0,count=20)
    assert np.allclose(full[:,7],q[1:21,3])
    assert np.array_equal(full[:,[0,1,2,14,22]],a[:20,[0,1,2,14,22]])
    assert stats['7']['replaced_per_joint'][0]==0
    a[:,9]=.1
    static,_=ns['candidate_actions'](q,a,'label_replay_static',start=0,count=20)
    assert np.array_equal(static[:,9],a[:20,9])

def test_request():
    r=dict(kind='b1k2026_stage_restore',mode='behavior_earlier_positive',gpu=0,seed=42,max_steps=295)
    ns['validate_request'](r)
    ns['validate_request'](dict(r,gpu=1,phase='label_replay_all'))
    ns['validate_request'](dict(r,gpu=0,phase='label_replay_static'))
    with pytest.raises(ValueError): ns['validate_request'](dict(r,phase='unknown'))
    with pytest.raises(ValueError): ns['validate_request'](dict(r,gpu=1))
