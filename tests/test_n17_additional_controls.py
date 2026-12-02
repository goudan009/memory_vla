"""Isolated additive-stage controls; no model, GPU job or live API writes."""
import copy
import hashlib
import json
import zipfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from test_n17_continuation import fixture, ROOT, RUN
from test_b1k2026_stage_training_route import StageRouteFixture
from benchmarks.b1k2026.training.continuation import prepare
from benchmarks.b1k2026.training.stage_acceptance import collect_stage_acceptance
from benchmarks.b1k2026.training.stage_submission import validate_stage_training_plan
from benchmarks.b1k2026.training.workbench import V12TrainingManager, ADAPTER_FILES


def stage_fixture(tmp_path, *, full_validation=False):
    manager, request, original, identity = fixture(tmp_path)
    data = StageRouteFixture()
    data.setUp()
    if full_validation:
        from benchmarks.b1k2026.stages.registry import StageRegistry
        template=data.payload['episodes'][-1]
        data.payload['episodes'].extend(dict(copy.deepcopy(template),source_episode_id=eid)
            for eid in range(8181,8200))
        data.registry=StageRegistry(data.payload)
        data.request['stage_selection']['registry_sha256']=data.registry.sha256
        data.manifest['views']['validation']['episodes']=list(range(8180,8200))
    manifest = Path(original['request']['data_manifest'])
    manifest.write_text(json.dumps(data.manifest))
    data.sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    stage = data.plan()
    original.update({key: value for key, value in stage.items() if key != 'request'})
    original['request']['stage_selection'] = data.request['stage_selection']
    original['request']['preflight_only'] = False
    original['request']['accept_preflight'] = RUN+'__preflight001'
    original['adapter_source_sha256'].update({name: 's'*64 for name in ADAPTER_FILES})
    parent = manager._job.return_value[0]
    previous = copy.deepcopy(original)
    previous.update(run_id=RUN+'__preflight001', formal_training=False)
    previous['request'].update(run_id=previous['run_id'], engineering_only=True,
                              preflight_only=True, pause_after_steps=2, stop_after_steps=4)
    previous['request'].pop('accept_preflight')
    preflight = tmp_path/'preflight'
    cp = preflight/'step000004/checkpoint'
    cp.mkdir(parents=True)
    (preflight/'validation').mkdir()
    checkpoint_identity = dict(complete=True, parameter_update_verified=True,
        run_id=previous['run_id'], optimizer_step=4, world_size=2, rank_update_verified=[0, 1],
        training_protocol=original['training_protocol'], checkpoint_sha256='preflight-weights',
        stage_binding_sha256=original['stage_binding']['binding_sha256'],
        data_manifest_sha256=data.sha, adapter_source_sha256=previous['adapter_source_sha256'])
    for path, value in ((preflight/'job.json', previous),
                        (preflight/'status.json', dict(state='complete', step=4)),
                        (preflight/'checkpoint_index.json', dict(checkpoint=str(cp))),
                        (cp/'b1k2026_training.json', checkpoint_identity)):
        path.write_text(json.dumps(value))
    (preflight/'resume_events.jsonl').write_text('\n'.join(json.dumps(dict(
        rank=r, step=2, optimizer_max_step=2)) for r in (0, 1)))
    from benchmarks.b1k2026.training.stage_validation import PROTOCOL
    (preflight/'validation/final.json').write_text(json.dumps(dict(passed=True,
        protocol=PROTOCOL, training_run=previous['run_id'], checkpoint=str(cp),
        checkpoint_sha256='preflight-weights', step=4,
        stage_binding_sha256=original['stage_binding']['binding_sha256'],
        stage_selection=original['request']['stage_selection'], data_manifest_sha256=data.sha,
        samples=5, selected_episodes=1, validation_loss=.01, action_mae=.02)))
    original['stage_acceptance'] = collect_stage_acceptance(original, preflight, verify_weights=False)
    (parent/'job.json').write_text(json.dumps(original))
    identity.update(data_manifest_sha256=data.sha, world_size=2,
        training_protocol=original['training_protocol'],
        stage_binding_sha256=original['stage_binding']['binding_sha256'])
    return manager, request, original, identity, data.manifest


def preview(manager, request, identity):
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint', return_value=identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'):
        return prepare(manager, request)


def test_stage_additional_uses_parent_acceptance_and_preserves_stage_route(tmp_path):
    manager, request, original, identity, manifest = stage_fixture(tmp_path)
    before = copy.deepcopy(original)
    manager.lock = nullcontext()
    manager._dispatch_lock = nullcontext
    request.update(additional_steps=6000, learning_rate=1e-5, scheduler='constant', warmup_ratio=0,
                   gpus=[2, 3], checkpoint_steps=[8000, 10000])
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint', return_value=identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'):
        plan = V12TrainingManager.resume(manager, dict(request, preview=True))['configuration']
    assert original == before
    assert plan['optimizer_steps'] == 12000
    assert plan['stage_binding'] == original['stage_binding']
    assert set(original['adapter_source_sha256']) <= set(plan['adapter_source_sha256'])
    assert plan['request']['gpus'] == plan['gpus'] == [2, 3]
    assert plan['batch'] == original.get('batch', plan['batch'])
    validate_stage_training_plan(plan, manifest)
    assert Path(plan['output']) == manager._job.return_value[0]
    assert not (Path(plan['output'])/'job-before-step006000.json').exists()
    # Phase strict resume uses the same parent proof, not the phase LR fingerprint.
    (Path(plan['continuation']['parent_checkpoint']).parents[1]/'job.json').write_text('{}')
    with pytest.raises(ValueError, match='parent'):
        validate_stage_training_plan(plan, manifest)


def test_stage_additional_rejects_missing_or_changed_acceptance_and_binding(tmp_path):
    manager, request, original, identity, manifest = stage_fixture(tmp_path)
    original.pop('stage_acceptance')
    with pytest.raises(ValueError, match='accepted'):
        preview(manager, request, identity)


def test_stage_additional_rejects_foreign_checkpoint_binding(tmp_path):
    manager, request, original, identity, manifest = stage_fixture(tmp_path)
    identity['stage_binding_sha256'] = 'foreign'
    with pytest.raises(ValueError, match='stage binding'):
        preview(manager, request, identity)


def test_changed_heldout_evidence_is_not_reused_for_stage_additional(tmp_path):
    manager, request, original, identity, manifest = stage_fixture(tmp_path)
    report = Path(original['stage_acceptance']['preflight_output'])/'validation/final.json'
    report.write_text(json.dumps(dict(passed=False)))
    with pytest.raises(ValueError, match='held-out'):
        preview(manager, request, identity)


def archive_stage_fixture(tmp_path, original, changed_file=None):
    proof=original['stage_acceptance']
    root=Path(proof['preflight_output'])
    target=tmp_path/'deployments/b1k2026_snapshots/frozen/outputs/b1k2026_test_archive'/(proof['preflight_run']+'-digest')
    target.mkdir(parents=True)
    archive=target/(proof['preflight_run']+'-evidence.zip')
    if changed_file:
        path=root/changed_file
        path.write_bytes(path.read_bytes()+b'\n')
    with zipfile.ZipFile(archive,'w') as evidence:
        for path in root.rglob('*'):
            if path.is_file(): evidence.write(path,str(path.relative_to(root)))
    (target/'cleanup_receipt.json').write_text(json.dumps(dict(state='deleted',run=proof['preflight_run'],
        expected_output=str(root),recoverable=False,evidence_archive=str(archive))))
    root.rename(root.with_name('disposed-preflight'))


def test_stage_additional_reuses_exact_archived_proof_without_new_gpu_preflight(tmp_path):
    manager, request, original, identity, manifest=stage_fixture(tmp_path/'Output/B1k2026/v0/v00')
    archive_stage_fixture(tmp_path,original)
    plan=preview(manager,request,identity)
    validate_stage_training_plan(plan,manifest)
    assert plan['stage_acceptance']==original['stage_acceptance']
    assert Path(plan['output']) == manager._job.return_value[0]
    assert not (Path(plan['output'])/'job-before-step006000.json').exists()


@pytest.mark.parametrize('changed_file',['validation/final.json','job.json','resume_events.jsonl',
    'step000004/checkpoint/b1k2026_training.json'])
def test_archived_stage_proof_rejects_any_changed_frozen_evidence(tmp_path,changed_file):
    manager, request, original, identity, manifest=stage_fixture(tmp_path/'Output/B1k2026/v0/v00')
    archive_stage_fixture(tmp_path,original,changed_file)
    with pytest.raises(ValueError,match='evidence changed'):
        preview(manager,request,identity)


def test_stage_phase_cannot_change_inherited_scientific_configuration(tmp_path):
    manager, request, original, identity, manifest = stage_fixture(tmp_path)
    plan = preview(manager, request, identity)
    plan['request']['finetune']['weight_decay'] = 1
    with pytest.raises(ValueError, match='recipe'):
        validate_stage_training_plan(plan, manifest)


@pytest.mark.parametrize('gpus', [[0,1,2], [1, 1], [True, 2], [-1, 2], '2,3', []])
def test_gpu_remapping_retains_world_size_and_valid_rank_mapping(tmp_path, gpus):
    manager, request, original, identity = fixture(tmp_path)
    with pytest.raises(ValueError, match='GPU|world size'):
        preview(manager, dict(request, gpus=gpus), identity)


def test_gpu_and_interval_reach_capacity_check_without_changing_parent(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    before = copy.deepcopy(original)
    plan = preview(manager, dict(request, gpus=[3, 2], checkpoint_interval=500), identity)
    assert original == before
    assert plan['request']['gpus'] == plan['gpus'] == [3, 2]
    assert plan['request']['finetune']['save_steps'] == 500
    assert plan['request']['training']['save_total_limit'] == 0
    assert plan['continuation']['checkpoint_policy'] == dict(mode='interval', interval=500)
    manager._capacity.assert_called_once_with(plan['request'])


def test_single_gpu_mapping_does_not_change_batch_or_sampling(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    original['request'].update(gpus=[0], microbatch=64, observation_stride=8)
    original['request']['finetune'].update(global_batch_size=64, gradient_accumulation_steps=1)
    original['batch'] = dict(world_size=1, microbatch=64, accumulation=1, effective=64)
    identity['world_size'] = 1
    plan = preview(manager, dict(request, gpus=[3], checkpoint_steps=[]), identity)
    assert plan['request']['gpus'] == [3]
    assert plan['request']['observation_stride'] == 8
    assert plan['batch'] == original['batch']
    assert plan['continuation']['checkpoint_policy'] == dict(mode='steps', steps=[15000])


def test_gpu_capacity_and_reservations_are_not_bypassed(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    manager._check_gpu_reservations = Mock(side_effect=ValueError('selected GPU already has a live job'))
    with pytest.raises(ValueError, match='live job'):
        preview(manager, dict(request, gpus=[2, 3]), identity)
    manager._capacity.assert_not_called()
    manager._check_gpu_reservations.side_effect = None
    manager._capacity.side_effect = ValueError('GPU capacity unavailable')
    with pytest.raises(ValueError, match='capacity'):
        preview(manager, dict(request, gpus=[2, 3]), identity)
    assert not (manager._job.return_value[0]/'continuations').exists()


@pytest.mark.parametrize('fields', [dict(checkpoint_interval=0), dict(checkpoint_interval=True),
    dict(checkpoint_steps=[6000]), dict(checkpoint_steps=[15001]), dict(checkpoint_steps=[True]),
    dict(checkpoint_steps=[8000, 8000]), dict(checkpoint_steps='8000'),
    dict(checkpoint_steps=[8000], checkpoint_interval=1000)])
def test_invalid_checkpoint_schedule_fails_before_any_output(tmp_path, fields):
    manager, request, original, identity = fixture(tmp_path)
    with pytest.raises(ValueError, match='checkpoint'):
        preview(manager, dict(request, **fields), identity)
    assert not (manager._job.return_value[0]/'continuations').exists()


def test_checkpoint_policy_overrides_parent_trainer_schedule_and_keeps_final(tmp_path):
    from benchmarks.b1k2026.training.continuation import checkpoint_due
    manager, request, original, identity = fixture(tmp_path)
    plan = preview(manager, dict(request, checkpoint_steps=[8100, 10000]), identity)
    phase = plan['continuation']
    assert phase['checkpoint_policy'] == dict(mode='steps', steps=[8100, 10000, 15000])
    assert [step for step in range(6001, 15001) if checkpoint_due(phase, step)] == [8100, 10000, 15000]
    plan = preview(manager, dict(request, checkpoint_interval=750), identity)
    assert checkpoint_due(plan['continuation'], 6750)
    assert not checkpoint_due(plan['continuation'], 8000)


def test_phase_stage_worker_receives_stage_sources_and_resume_checkpoint(tmp_path):
    manager, request, original, identity, manifest = stage_fixture(tmp_path)
    plan = preview(manager, request, identity)
    native = V12TrainingManager.__new__(V12TrainingManager)
    native.root, native.python, native.upstream = ROOT, Path('/native/python'), Path('/upstream')
    native.device, native.processes = {}, {}
    job = Path(plan['output'])
    assert job == manager._job.return_value[0]
    cp = Path(request['expected_checkpoint'])
    (cp/'trainer_state.json').write_text(json.dumps(dict(global_step=6000)))
    with patch('benchmarks.b1k2026.training.workbench.subprocess.Popen', return_value=Mock(pid=123)) as spawn, \
         patch('benchmarks.b1k2026.training.workbench.process_token', return_value='fixture'):
        native._spawn(job, plan, cp)
    args = spawn.call_args.args[0]
    assert str(ROOT/'benchmarks/b1k2026/training/stage_worker.py') in args
    assert args[-2:] == ['--resume-checkpoint', str(cp)]


def test_phase_checkpoint_validation_keeps_additive_stage_identity(tmp_path):
    from benchmarks.b1k2026.training.validation_workbench import prepare as validation_preview
    manager, request, original, identity, manifest=stage_fixture(tmp_path,full_validation=True)
    plan=preview(manager,request,identity)
    manager._job.return_value=(Path(plan['output']),plan)
    manager._checkpoints=Mock(return_value=[dict(path='/phase/checkpoint',sha='weights',step=8100)])
    manager.upstream=Path('/upstream')
    manager.device={}
    with patch('benchmarks.b1k2026.training.validation_workbench.subprocess.check_call'), \
         patch('workbench.jobs.benchmarks.local_gpus',return_value=[dict(index=0,free_mb=30000)]):
        result=validation_preview(SimpleNamespace(training_adapter=manager),
            dict(run=plan['workbench_job_id'],checkpoint='/phase/checkpoint',gpu=0))
    frozen=result['stages'][0]['spec']['stage_training_plan']
    validate_stage_training_plan(frozen,manifest)
    assert frozen['continuation']==plan['continuation']
    assert result['config']['training_run']==plan['workbench_job_id']


def test_stage_phase_strict_resume_keeps_new_schedule_gpu_mapping_and_save_policy(tmp_path):
    manager, request, original, identity, manifest = stage_fixture(tmp_path)
    plan = preview(manager, dict(request, gpus=[2, 3], checkpoint_steps=[8100, 10000]), identity)
    job = Path(plan['output'])
    cp = job/'step008100/checkpoint'
    cp.mkdir(parents=True)
    (job/'checkpoint_index.json').write_text(json.dumps(dict(checkpoint=str(cp))))
    (job/'metrics.jsonl').write_text(json.dumps(dict(step=8100))+'\n')
    phase_identity = dict(identity, optimizer_step=8100, recipe_sha256=plan['recipe_sha256'])
    native = V12TrainingManager(tmp_path)
    native.root = ROOT
    native._job = Mock(return_value=(job, plan))
    native.snapshot = Mock(return_value=dict(jobs=[dict(run=plan['workbench_job_id'],
        state='paused', step=8100, worker_alive=False)]))
    native._capacity = Mock()
    native._spawn = Mock(return_value=dict(state='starting'))
    (job/'status.json').write_text(json.dumps(dict(state='paused', step=8100)))
    before = copy.deepcopy(plan)
    with patch('benchmarks.b1k2026.training.workbench.inspect_training_checkpoint', return_value=phase_identity):
        check = native.resume(dict(run=plan['workbench_job_id'], preview=True))
        assert check['optimizer_step'] == 8100
        native.resume(dict(run=plan['workbench_job_id']))
    native._spawn.assert_called_once_with(job, plan, cp)
    assert plan == before
