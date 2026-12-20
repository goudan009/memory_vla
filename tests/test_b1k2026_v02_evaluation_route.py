"""CPU coverage for published V0.2 evaluation discovery and strict identity."""
import json

import pytest

from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin


def test_v02_evaluation_is_discovered_without_accepting_wrong_version(tmp_path):
    manager = B1K2026EvaluationMixin()
    manager.root = tmp_path
    reference = 'Output/B1k2026/v0/v02/train001/step002000/eval/task040/eval001'
    output = tmp_path / reference
    output.mkdir(parents=True)
    checkpoint = str(tmp_path / 'Output/B1k2026/v0/v02/train001/step002000/checkpoint')
    plan = dict(kind='b1k2026_websocket', version='V_0_2', output=str(output),
                job_id='v02-real-layout', task_id='make_microwave_popcorn',
                policy_identity=dict(checkpoint=checkpoint, host='a100',
                    training_identity=dict(run_id='b1k2026__v0__v02__train001')))
    marker = output / 'job.json'
    marker.write_text(json.dumps(plan))
    assert manager.native_run(reference) == (output, plan)
    assert manager.checkpoint_evaluations(checkpoint, 'a100',
        'b1k2026__v0__v02__train001') == [dict(folder=reference,
            id='v02-real-layout', task_id='make_microwave_popcorn')]
    marker.write_text(json.dumps(dict(plan, version='V_0_1')))
    with pytest.raises(ValueError, match='原生评估身份不匹配'):
        manager.native_run(reference)


def test_full_task_smoke_is_a_registered_single_rollout_excluded_from_research(tmp_path):
    from workbench.experiments.engineering_catalog import REGISTRY
    from workbench.experiments.evaluation_ledger import describe_registered
    manager = B1K2026EvaluationMixin()
    manager.root = tmp_path
    report = tmp_path / 'report.md'
    report.write_text('Evidence for the engineering run')
    reg = tmp_path / REGISTRY
    reg.parent.mkdir(parents=True)
    reg.write_text(json.dumps({'schema': 'b1k2026-engineering-registry-v1',
                               'records': [{'eng_id': 'eng038', 'report': 'report.md'}]}))
    parameters = dict(task='make_microwave_popcorn', rollouts=1,
                      engineering_smoke=True, engineering_id='eng038')
    scope = dict(stage_selection=None, policy_only=False, continuation=None)
    smoke = manager._full_engineering_smoke(parameters, **scope)
    assert smoke == dict(category='engineering', engineering_smoke=True,
                         engineering_id='eng038', research_denominator_eligible=False)
    row = dict(state='complete', rollouts=1, native_metrics=[{'valid': True}])
    assert describe_registered({**row, **smoke}, tmp_path/'display.json')['evaluation_category'] == 'engineering'
    assert describe_registered(row,tmp_path/'display.json')['evaluation_category'] != 'engineering'
    assert manager._full_engineering_smoke({}, **scope) is None
    for changes in ({'rollouts': 2}, {'rollouts': True}, {'policy_endpoints': []},
                    {'engineering_id': 'eng999'}, {'engineering_smoke': False}):
        with pytest.raises(ValueError):
            manager._full_engineering_smoke({**parameters, **changes}, **scope)


def test_a5_paired_queue_preserves_the_exact_4090_card():
    from workbench.jobs.auto_evaluation import validate_config
    from benchmarks.b1k2026.evaluation.auto_evaluation import matching_simulation_gpu
    req = dict(scope='full', steps=[20000], episodes=10, simulation_gpu=1,
               paired_instance_seeds={str(n): 761000+n for n in range(301, 311)})
    assert validate_config(req)['simulation_gpu'] == 1
    assert matching_simulation_gpu({'execution_device': 'local', 'gpus': [1]}, 1)
    assert not matching_simulation_gpu({'execution_device': 'local', 'gpus': [0]}, 1)
    assert not matching_simulation_gpu({'execution_device': 'a6000', 'gpus': [1]}, 1)
    assert not matching_simulation_gpu({'gpus': [1]}, 1)
    for invalid in (-1, 2, True, None):
        with pytest.raises(ValueError):
            validate_config({**req, 'simulation_gpu': invalid})
    with pytest.raises(ValueError):
        validate_config({k:v for k,v in req.items() if k != 'paired_instance_seeds'})
