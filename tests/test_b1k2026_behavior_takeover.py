"""Scope, real proof and input boundary tests; no simulated success data."""
from pathlib import Path
from unittest.mock import patch
import pytest
from benchmarks.b1k2026.simulation import behavior_takeover as m
from workbench.jobs.benchmarks import BenchmarkManager


def request():
    return dict(kind='b1k2026_stage_restore',mode=m.MODE,gpu=0,model='train02120k',seed=42,max_steps=60,port=5586)


@pytest.mark.parametrize('change',[{'gpu':1},{'gpu':False},{'model':'train00812k'},
    {'seed':43},{'max_steps':61},{'max_steps':True},{'episode':8001},{'start':2013},{'port':5585},
    {'checkpoint':'arbitrary'},{'residual_lambda':0}])
def test_reject_scope_changes_before_resource_access(change):
    r=dict(request(),**change)
    with patch.object(m,'certificate',side_effect=AssertionError('must reject before access')):
        with pytest.raises(ValueError,match='fixed train8000'):m.prepare(BenchmarkManager(Path('/tmp')),r)


def test_dispatch_has_no_other_effect(tmp_path):
    r=request()
    with patch.object(m,'prepare',return_value={'own':'takeover'}) as call:
        assert BenchmarkManager(tmp_path).prepare(r)=={'own':'takeover'}
        assert call.call_args.args[1]==r


def test_second_model_cannot_bypass_failed_or_missing_original_control(tmp_path):
    r=dict(request(),model='train00120k')
    with patch.object(m,'service',side_effect=AssertionError('must reject before service access')):
        with pytest.raises(ValueError,match='failed control blocks pair'):
            m.prepare(BenchmarkManager(tmp_path),r)


def test_actual_certificate_and_original_action_proof():
    c=m.certificate();e=c['entry'];p=e['verification']
    assert e['source']['source_episode_id']==8000 and e['source']['start_action_index']==2012
    assert p['replayed_actions']==15 and p['hold_steps']==3 and p['remainder_success'] is True
    assert p['roundtrip']['passed'] and p['stability']['passed']


def test_privileged_fields_rejected_before_network():
    pytest.importorskip('numpy')
    with pytest.raises(ValueError,match='privileged'):
        m.policy_observation({'physical_state':{},'task_id':None})


@pytest.mark.parametrize('channels',[3,4])
def test_observation_requires_real_camera_and_proprio_contract(channels):
    import numpy as np
    class Tensor:
        def __init__(self,a):self.a=a;self.shape=a.shape
        def detach(self):return self
        def cpu(self):return self
        def contiguous(self):return self
        def numpy(self):return self.a
    # Contract test only; these buffers are not accepted as experiment evidence.
    obs={k:Tensor(np.zeros((1,2,2,channels),dtype=np.uint8)) for k in ['head::rgb','left::rgb','right::rgb']}
    obs['robot::proprio']=Tensor(np.zeros((1,61)));obs['task_id']=Tensor(np.array([[40]]))
    assert len(m.policy_observation(obs))==5
    obs['robot::proprio']=Tensor(np.zeros((1,25)))
    with pytest.raises(ValueError,match='61d'):m.policy_observation(obs)


def test_worker_durable_report_precedes_actual_shutdown():
    import ast,inspect
    tree=ast.parse(inspect.getsource(m.worker))
    evaluator=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='RawEvaluator')
    exit_method=next(n for n in evaluator.body if isinstance(n,ast.FunctionDef) and n.name=='__exit__')
    assert not any(isinstance(n,ast.Attribute) and n.attr in ('shutdown','close') for n in ast.walk(exit_method))
    # The original context-manager exit killed the process before our durable
    # error handler. The isolated override must propagate errors to that handler.
    assert isinstance(exit_method.body[-1],ast.Return) and exit_method.body[-1].value.value is False
