"""CPU contracts only; synthetic tensors here are never experiment evidence."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from benchmarks.b1k2026.simulation import single_arm_pilot as m
from workbench.jobs.benchmarks import BenchmarkManager


def request(phase='original_control'):
    r=dict(kind='b1k2026_stage_restore',mode=m.MODE,phase=phase,gpu=1,seed=42,
        max_steps=15 if phase=='original_control' else 60,snapshot_sha256=m.SNAP_SHA,
        lock_mode='none' if phase=='model' else 'initial_non_right',attempt=1,notes='single-arm pilot')
    if phase!='original_control':r.update(model=m.MODEL,port=5586,positive_job='20261208-170000-1234abcd')
    if phase=='locked_model':r['paired_job']='20261208-171000-abcd1234'
    return r


@pytest.mark.parametrize('phase',['original_control','model','locked_model'])
def test_known_typed_modes(phase):
    m.validate_request(request(phase))


@pytest.mark.parametrize('change',[{'command':'x'},{'argv':['x']},{'output':'/tmp/x'},
    {'snapshot_sha256':'a'*64},{'gpu':True},{'gpu':2},{'max_steps':0},{'max_steps':121},
    {'max_steps':True},{'max_steps':16},{'seed':43},{'attempt':0},{'lock_mode':'none'},
    {'phase':'unknown'},{'notes':''},{'model':'train02120k'}])
def test_scope_rejected_before_any_resource_or_certificate(change):
    r=dict(request(),**change)
    with patch.object(m,'certificate',side_effect=AssertionError('unexpected access')):
        with pytest.raises(ValueError):m.prepare(BenchmarkManager(Path('/tmp')),r)


def test_exact_existing_route_and_legacy_guard_preserved(tmp_path):
    r=request()
    with patch.object(m,'prepare',return_value={'typed':True}) as call:
        assert BenchmarkManager(tmp_path).prepare(r)=={'typed':True}
        assert call.call_args.args[1]==r
    from benchmarks.b1k2026.simulation.behavior_earlier_policy import validate_request
    with pytest.raises(ValueError,match='fixed earlier8000'):
        validate_request(dict(r,mode='behavior_earlier_policy'))


def maps():
    a=dict(base=torch.arange(3),trunk=torch.arange(3,7),arm_left=torch.arange(7,14),
        gripper_left=torch.tensor([14]),arm_right=torch.arange(15,22),gripper_right=torch.tensor([22]))
    j=dict(base=torch.tensor([0,1,5]),trunk=torch.arange(6,10),
        arm_left=torch.arange(10,24,2),arm_right=torch.arange(11,24,2),
        gripper_left=torch.tensor([24,25]),gripper_right=torch.tensor([26,27]))
    return a,j


def robot_config():
    joint=dict(name='JointController',motor_type='position',use_delta_commands=False,
               command_input_limits=None,command_output_limits=None)
    return dict(action_normalize=False,controller_config=dict(
        trunk=dict(joint),arm_left=dict(joint),arm_right=dict(joint),
        base=dict(name='HolonomicBaseJointController',motor_type='velocity',
            command_input_limits=[[-1.,-1.,-1.],[1.,1.,1.]],
            command_output_limits=[[-.75,-.75,-1.],[.75,.75,1.]]),
        gripper_left=dict(name='MultiFingerGripperController',mode='smooth',
            command_input_limits='default',command_output_limits='default')))


def test_lock_preserves_right_commands_and_inputs_with_interleaved_dofs():
    a,j=maps();q=torch.arange(28,dtype=torch.float32)/100;q[24:26]=.05
    original=torch.ones(23);hi=torch.ones(28);hi[24:26]=.05
    hold=m.hold_command(q,a,j,robot_config(),original,(torch.zeros(28),hi))
    assert torch.equal(hold[3:7],q[j['trunk']])
    assert torch.equal(hold[7:14],q[j['arm_left']])
    assert torch.equal(hold[:3],torch.zeros(3)) and hold[14]==1
    model=torch.arange(23,dtype=torch.float32)/10
    before=model.clone();actual=m.execute_action(model,hold,a,True)
    assert torch.equal(actual[15:],model[15:])
    assert torch.equal(actual[:15],hold[:15]) and torch.equal(model,before)
    assert torch.equal(m.execute_action(model,hold,a,False),model)


@pytest.mark.parametrize('change',[lambda r:r.update(action_normalize=True),
    lambda r:r['controller_config']['trunk'].update(use_delta_commands=True),
    lambda r:r['controller_config']['arm_left'].update(command_input_limits='default'),
    lambda r:r['controller_config']['gripper_left'].update(inverted=True),
    lambda r:r['controller_config']['base'].update(motor_type='position')])
def test_nonphysical_hold_semantics_rejected(change):
    a,j=maps();q=torch.zeros(28);q[24:26]=.05;hi=torch.ones(28);hi[24:26]=.05
    r=robot_config();change(r)
    with pytest.raises(ValueError):m.hold_command(q,a,j,r,torch.ones(23),(torch.zeros(28),hi))


def test_nonopen_left_gripper_is_not_guessed():
    a,j=maps();q=torch.zeros(28);hi=torch.ones(28);hi[24:26]=.05
    with pytest.raises(ValueError,match='left gripper'):
        m.hold_command(q,a,j,robot_config(),torch.ones(23),(torch.zeros(28),hi))


def test_real_certificate_is_immutable():
    c=m.certificate()
    assert c['entry']['source']['start_action_index']==2012
    assert c['entry']['state_sha256']==m.SNAP_SHA


def test_failed_fixed_positive_blocks_model(tmp_path):
    receipt={'spec':request(),'success':False,'goal_hold':0}
    with patch.object(m,'completed_receipt',return_value=({'job_id':'x'},receipt)):
        with pytest.raises(ValueError,match='not established'):m.check_dependencies(BenchmarkManager(tmp_path),request('model'))


def test_prepare_freezes_source_assets_and_no_arbitrary_command(tmp_path):
    r=request();manager=BenchmarkManager(tmp_path)
    with patch.object(m,'certificate',return_value={'entry':{'state_sha256':m.SNAP_SHA}}), \
         patch.object(m,'gpu_available',return_value=({'index':1,'free_mb':40000},'GPU-test')), \
         patch.object(m,'sha',return_value='a'*64), \
         patch('benchmarks.b1k2026.simulation.behavior_capture.asset_identity',return_value={'real-asset':'h'}):
        p=manager.prepare(r)
    assert p['ready'] and p['config']['category']=='engineering_test'
    s=p['stages'][0]['spec']
    assert s['policy'] is None and s['source_sha256'] and s['simulation_gpu_uuid']=='GPU-test'
    assert p['stages'][0]['argv'][:4]==[
        'python3','-m','benchmarks.b1k2026.simulation.native_runner','single_arm_pilot']
    assert 'benchmarks/b1k2026/simulation/native_runner.py' in s['source_sha256']


def test_prepare_duplicate_attempt_rejected(tmp_path):
    manager=BenchmarkManager(tmp_path);path=manager.runs/'existing';path.mkdir(parents=True)
    (path/'single-arm-spec.json').write_text(json.dumps(request()))
    with patch.object(m,'certificate',return_value={}),patch.object(m,'gpu_available',side_effect=AssertionError):
        with pytest.raises(ValueError,match='already registered'):manager.prepare(request())
