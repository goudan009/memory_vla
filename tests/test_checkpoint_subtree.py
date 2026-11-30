"""Temporary artifacts only: checkpoint deletion and exact evaluation descendants."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'train'), str(ROOT/'evaluation/scripts')]
from groot_web_launch import LaunchManager
from benchmarks.b1k2026.training.workbench import V12TrainingManager
from workbench.jobs.checkpoint_cleanup import checkpoint_subtree
from workbench.api.server import Handler


@pytest.fixture
def subtree(tmp_path, monkeypatch):
    training = V12TrainingManager(tmp_path)
    evaluations = LaunchManager(tmp_path, log_root=tmp_path/'logs')
    monkeypatch.setattr(evaluations, '_native_active', lambda output: False)
    run = 'b1k2026__v0__v00__train001'
    job = tmp_path/'Output/B1k2026/v0/v00/train001'
    job.mkdir(parents=True)
    (job/'job.json').write_text(json.dumps(dict(run_id=run, benchmark='b1k2026', version='V_0_0',
        formal_training=True, optimizer_steps=6000, request=dict(notes='fixture', gpus=[0],seed=42))))
    (job/'status.json').write_text(json.dumps(dict(state='complete', step=6000)))
    for step in (2000, 6000):
        weight = job/f'step{step:06d}/checkpoint'
        weight.mkdir(parents=True)
        identity = dict(run_id=run, complete=True, optimizer_step=step, checkpoint_sha256='fixture')
        (weight/'b1k2026_training.json').write_text(json.dumps(identity))
        (weight/'weights.fixture').write_text('fixture weights')
    (job/'checkpoint_index.json').write_text(json.dumps(dict(identity,checkpoint=str(weight))))

    def add(step, number, host='a100'):
        output = job/f'step{step:06d}/eval/task040/eval{number:03d}'
        output.mkdir(parents=True)
        (output/'job.json').write_text(json.dumps(dict(kind='b1k2026_websocket', version='V_0_0',
            job_id=f'{step}-{number}', output=str(output), task='make_microwave_popcorn',
            policy_identity=dict(host=host, checkpoint={'path':str(job/f'step{step:06d}/checkpoint')},
                                 training_identity={'run_id':run}))))
        (output/'video.fixture').write_text('fixture video')
        return output

    a, b, sibling = add(2000, 1), add(2000, 3), add(6000, 1)
    request = dict(run=run, checkpoint=str(job/'step002000/checkpoint'),
                   include_evaluations=True, permanent=True)
    return training, evaluations, request, [a, b], sibling


def preview(subtree):
    training, evaluations, request, _, _ = subtree
    return checkpoint_subtree(training, [evaluations], dict(request,preview=True), 'a100')


def commit(subtree, plan):
    training, evaluations, request, _, _ = subtree
    return checkpoint_subtree(training, [evaluations], dict(request,confirm=True,
        expected_checkpoint=plan['expected_checkpoint'], expected_subtree=plan['expected_subtree']), 'a100')


def test_preview_is_readonly_and_deletes_only_exact_subtree(subtree):
    training, _, request, children, sibling = subtree
    plan = preview(subtree)
    assert plan['evaluation_count'] == 2
    assert all(p.is_dir() for p in children) and Path(request['checkpoint']).is_dir()
    result = commit(subtree, plan)
    assert result['status']=='deleted' and result['checkpoint_deleted']
    assert not Path(request['checkpoint']).exists() and not any(p.exists() for p in children)
    assert sibling.is_dir() and (sibling.parents[2]/'checkpoint').is_dir()
    assert Path(result['receipt']).is_file()


def test_changed_descendants_invalidate_whole_confirmation(subtree):
    _, _, request, children, _ = subtree
    plan = preview(subtree)
    (children[0]/'new.fixture').write_text('arrived after preview')
    with pytest.raises(ValueError, match='变化'):
        commit(subtree, plan)
    assert Path(request['checkpoint']).exists() and all(p.exists() for p in children)


def test_active_evaluation_blocks_before_any_delete(subtree, monkeypatch):
    _, evaluations, request, children, _ = subtree
    monkeypatch.setattr(evaluations, '_native_active', lambda output: output==children[1])
    with pytest.raises(ValueError, match='运行'):
        preview(subtree)
    assert Path(request['checkpoint']).exists() and all(p.exists() for p in children)


def test_wrong_host_and_training_conflict_never_expand_target(subtree):
    training, evaluations, request, children, _ = subtree
    wrong_host = checkpoint_subtree(training,[evaluations],dict(request,preview=True),'another-host')
    assert wrong_host['evaluation_count']==0
    marker = children[0]/'job.json'
    data=json.loads(marker.read_text());data['policy_identity']['training_identity']['run_id']='other-run'
    marker.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='冲突'):
        preview(subtree)


def test_partial_remote_failure_keeps_weight_and_reports_exact_deleted_evaluations(subtree,monkeypatch):
    training, _, request, children, sibling = subtree
    plan=preview(subtree)
    original=training.delete_checkpoint
    def fail_commit(value):
        if value.get('confirm'): raise ValueError('remote disconnected')
        return original(value)
    monkeypatch.setattr(training,'delete_checkpoint',fail_commit)
    result=commit(subtree,plan)
    assert result['status']=='partial' and not result['checkpoint_deleted']
    assert len(result['deleted_evaluations'])==2 and Path(request['checkpoint']).exists()
    assert sibling.is_dir() and Path(result['receipt']).is_file()


def test_shared_api_dispatch_preserves_service_guard_and_exact_subtree(subtree):
    training, evaluations, request, children, _ = subtree
    training.host = 'user@a100'
    services = [{'state':'ready','checkpoint':request['checkpoint'],'port':8041}]
    handler = Handler.__new__(Handler)
    handler.inference_devices = {}
    handler.inference_manager = None
    handler.native_inference_manager = None
    handler.native_inference_devices = {'a100':SimpleNamespace(bind_host='a100',snapshot=lambda:{'jobs':services})}
    handler.evaluation_devices = {}
    handler.launch_manager = evaluations
    with pytest.raises(ValueError,match='推理服务'):
        handler._delete_training_checkpoint(training,dict(request,preview=True))
    assert all(p.exists() for p in children)
    services[0]['state'] = 'stopped'
    plan = handler._delete_training_checkpoint(training,dict(request,preview=True))
    assert plan['evaluation_count'] == 2 and plan['expected_subtree']
    result = handler._delete_training_checkpoint(training,dict(request,confirm=True,
        expected_checkpoint=plan['expected_checkpoint'],expected_subtree=plan['expected_subtree']))
    assert result['checkpoint_deleted'] and not any(p.exists() for p in children)
