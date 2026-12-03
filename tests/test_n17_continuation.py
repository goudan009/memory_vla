"""CPU-only phase identity, optimizer/schedule and independent output checks."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from benchmarks.b1k2026.training.continuation import prepare, start, phase_scheduler, split_job_id, checkpoint_recipe, prior_plan_path, phase_resume_view

ROOT = Path(__file__).resolve().parents[1]
RUN = 'b1k2026__v0__v00__train001'


@pytest.mark.parametrize('parent_world,rank,as_list', [(2,0,True),(2,1,True),(2,1,False),(1,0,False)])
def test_phase_rng_restores_saved_cuda_format(tmp_path, parent_world, rank, as_list):
    import random
    import numpy as np
    from benchmarks.b1k2026.training.continuation import restore_phase_rng
    cuda = [torch.tensor([10], dtype=torch.uint8), torch.tensor([11], dtype=torch.uint8)]
    state = dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                 cuda=cuda if as_list else cuda[0])
    filename = f'rng_state_{rank}.pth' if parent_world > 1 else 'rng_state.pth'
    torch.save(state, tmp_path / filename)
    with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.random.set_rng_state') as restore:
        restore_phase_rng(tmp_path, parent_world, rank)
    assert torch.equal(restore.call_args.args[0], cuda[rank] if as_list else cuda[0])


@pytest.mark.parametrize('failed_step', [0, 20000])
def test_failed_phase_initialization_retry_keeps_original_parent_and_pins_source(tmp_path, failed_step):
    from benchmarks.b1k2026.training.workbench import V12TrainingManager
    parent = tmp_path / 'step020000/checkpoint'
    parent.mkdir(parents=True)
    job = tmp_path / 'correction001'
    job.mkdir()
    manager = V12TrainingManager(tmp_path)
    plan = dict(run_id=RUN, adapter_root='/old/source', adapter_source_sha256={'old':'hash'},
        recipe_sha256='same', request=dict(notes='纠正续训'),
        continuation=dict(parent_step=20000,parent_checkpoint=str(parent),parent_checkpoint_sha256='parent-hash'))
    status = dict(state='failed',worker_alive=False,step=failed_step,error='CUDA RNG list')
    request = dict(preview=True,reason='restore saved CUDA RNG format',
        expected_checkpoint=str(parent),expected_adapter_source_sha256={})
    with patch('benchmarks.b1k2026.training.workbench.ADAPTER_FILES',()), \
         patch('benchmarks.b1k2026.training.workbench.inspect_training_checkpoint',
               return_value=dict(checkpoint_sha256='parent-hash',optimizer_step=20000)), \
         patch.object(manager,'_capacity',return_value=3), \
         patch.object(manager,'_spawn',return_value=dict(state='starting')) as spawn:
        assert manager._retry_failed(job,plan,status,request)['optimizer_step'] == 20000
        manager._retry_failed(job,plan,status,dict(request,preview=False))
        assert spawn.call_args.args[2] == parent
        assert spawn.call_args.args[1]['adapter_root'] == str(manager.root)
        assert json.loads((job/'retry_events.jsonl').read_text())['previous_state']['error'] == 'CUDA RNG list'
        with pytest.raises(ValueError,match='training state'):
            manager._retry_failed(job,plan,dict(status,step=20001),request)
        (job/'metrics.jsonl').write_text('{"step":20001}\n')
        with pytest.raises(ValueError,match='training state'):
            manager._retry_failed(job,plan,status,request)


def fixture(tmp_path):
    parent = tmp_path/'train001'
    checkpoint = parent/'step006000/checkpoint'
    checkpoint.mkdir(parents=True)
    manifest = tmp_path/'data_manifest.json'
    manifest.write_text('{}')
    request = json.loads((ROOT/'configs/b1k2026_task40_two_gpu.example.json').read_text())
    request.update(run_id=RUN, data_manifest=str(manifest), engineering_only=False,
                   formal_training_number=1)
    original = dict(run_id=RUN, version=request['version'], optimizer_steps=6000, formal_training=True, request=request,
        batch=dict(world_size=2, microbatch=8, accumulation=4, effective=64),
        gpus=[0, 1], gpu=0,
        recipe_sha256='parent-recipe', data_manifest_sha256=hashlib.sha256(b'{}').hexdigest(),
        artifact_path='Output/B1k2026/v0/v00/train001')
    identity = dict(run_id=RUN, optimizer_step=6000, world_size=2, recipe_sha256='parent-recipe',
        data_manifest_sha256=original['data_manifest_sha256'], checkpoint_sha256='weights-hash',
        training_state_sha256={'optimizer.pt':'optimizer-hash','dataset_state_rank0.json':'cursor-hash'})
    (parent/'job.json').write_text(json.dumps(original))
    (parent/'status.json').write_text(json.dumps({'state':'complete','step':6000}))
    (parent/'checkpoint_index.json').write_text(json.dumps({'checkpoint':str(checkpoint)}))
    manager = SimpleNamespace(root=ROOT, python=Path('/native/python'),
        _job=Mock(return_value=(parent,original)),
        snapshot=Mock(return_value={'jobs':[dict(run=RUN,state='complete',worker_alive=False)]}),
        _capacity=Mock())
    request = dict(run=RUN, mode='additional', expected_checkpoint=str(checkpoint),
        additional_steps=9000, learning_rate=3e-5, scheduler='cosine', warmup_ratio=.05)
    return manager, request, original, identity


def test_append_preview_keeps_parent_immutable_and_retains_scientific_recipe(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    before = copy.deepcopy(original)
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint',return_value=identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'):
        plan = prepare(manager, request)
    assert original == before
    assert plan['run_id'] == RUN and plan['workbench_job_id'] == RUN
    assert plan['optimizer_steps'] == 15000
    assert plan['output'] == str(manager._job.return_value[0])
    assert plan['formal_training'] is True
    assert plan['artifact_path'] == original['artifact_path']
    assert not prior_plan_path(plan['output'],6000).exists(), 'preview must not write history'
    assert plan['continuation']['parent_checkpoint_sha256'] == 'weights-hash'
    assert plan['continuation']['training_state_sha256'] == identity['training_state_sha256']
    assert plan['continuation']['dataset_cursor'] == plan['continuation']['optimizer'] == 'retain'
    assert plan['request'].get('observation_stride',1) == 1
    for key in ('base_checkpoint','base_sha256','seed','gpus','microbatch','effective_batch',
                'gradient_checkpointing','data_manifest'):
        assert plan['request'][key] == before['request'][key]
    changed = {k for k in before['request']['finetune']
               if before['request']['finetune'][k] != plan['request']['finetune'][k]}
    assert changed <= {'learning_rate','max_steps','warmup_ratio'}


@pytest.mark.parametrize('change,match', [
    ({'learning_rate':None},'explicit positive'), ({'scheduler':None},'choose constant'),
    ({'warmup_ratio':None},'explicit phase'), ({'additional_steps':True},'explicit and positive'),
    ({'expected_checkpoint':'/other'},'exact completed'), ({'enqueue':True},'immediately'),
    ({'scheduler':'constant','warmup_ratio':.05},'warmup_ratio=0')])
def test_append_requires_explicit_phase_choices_and_exact_parent(tmp_path, change, match):
    manager, request, original, identity = fixture(tmp_path)
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint',return_value=identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'), \
         pytest.raises(ValueError,match=match):
        prepare(manager,dict(request,**change))


def test_append_rejects_active_parent_and_changed_checkpoint_recipe(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    manager.snapshot.return_value['jobs'][0]['worker_alive'] = True
    with pytest.raises(ValueError,match='completed, exited'):
        prepare(manager,request)
    manager.snapshot.return_value['jobs'][0]['worker_alive'] = False
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint',
               return_value=dict(identity,recipe_sha256='different')), \
         pytest.raises(ValueError,match='lineage'):
        prepare(manager,request)


def update(parameter, optimizer, scheduler):
    optimizer.zero_grad()
    (parameter.square().sum()).backward()
    optimizer.step()
    scheduler.step()


@pytest.mark.parametrize('kind,warmup', [('constant',0.),('constant_with_warmup',.25),('cosine',.25)])
def test_new_schedule_retains_adam_moments_and_strict_phase_resume(kind,warmup):
    parameter = torch.nn.Parameter(torch.tensor([1.,-2.]))
    optimizer = torch.optim.AdamW([parameter],lr=1e-4)
    old = phase_scheduler(optimizer,dict(scheduler='cosine',learning_rate=1e-4,additional_steps=6,warmup_ratio=0.))
    for _ in range(6): update(parameter,optimizer,old)
    assert optimizer.param_groups[0]['lr'] == 0
    moments = copy.deepcopy(optimizer.state_dict()['state'])
    rng = torch.get_rng_state().clone()
    phase = dict(scheduler=kind,learning_rate=3e-5,additional_steps=8,warmup_ratio=warmup)
    scheduler = phase_scheduler(optimizer,phase)
    assert torch.equal(torch.get_rng_state(),rng)
    for key, values in moments.items():
        for name, value in values.items():
            assert torch.equal(optimizer.state_dict()['state'][key][name],value)
    for _ in range(3): update(parameter,optimizer,scheduler)
    saved = copy.deepcopy((parameter.detach(),optimizer.state_dict(),scheduler.state_dict()))
    expected_lrs=[]
    for _ in range(5):
        expected_lrs.append(optimizer.param_groups[0]['lr'])
        update(parameter,optimizer,scheduler)
    restored = torch.nn.Parameter(saved[0].clone())
    resumed_optimizer = torch.optim.AdamW([restored],lr=3e-5)
    resumed_scheduler = phase_scheduler(resumed_optimizer,phase)
    resumed_optimizer.load_state_dict(saved[1])
    resumed_scheduler.load_state_dict(saved[2])
    actual_lrs=[]
    for _ in range(5):
        actual_lrs.append(resumed_optimizer.param_groups[0]['lr'])
        update(restored,resumed_optimizer,resumed_scheduler)
    assert actual_lrs == expected_lrs
    assert torch.equal(parameter,restored)
    assert resumed_optimizer.state[restored]['step'].item() == 14
    assert scheduler.last_epoch == resumed_scheduler.last_epoch == 8
    assert resumed_optimizer.param_groups[0]['lr'] == (0. if kind=='cosine' else 3e-5)


def test_phase_job_identity_does_not_replace_training_identity():
    assert split_job_id(RUN+'__append001') == (RUN,'append001')
    assert split_job_id(RUN+'__correction001') == (RUN,'correction001')
    assert split_job_id(RUN) == (RUN,None)
    assert split_job_id(RUN+'__append001/else')[1] is None
    assert split_job_id(RUN+'__correction001/else')[1] is None


def test_explicit_correction_attempt_uses_archived_parent_and_separate_output(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    parent = manager._job.return_value[0]
    archived = prior_plan_path(parent, 6000)
    archived.write_text(json.dumps(original))
    later_checkpoint = parent/'step012000/checkpoint'
    later_checkpoint.mkdir(parents=True)
    current = dict(original, optimizer_steps=12000)
    (parent/'job.json').write_text(json.dumps(current))
    (parent/'status.json').write_text(json.dumps({'state':'paused','step':12000,'worker_alive':False}))
    (parent/'checkpoint_index.json').write_text(json.dumps({'checkpoint':str(later_checkpoint)}))
    manager._job.return_value = (parent,current)
    manager.snapshot.return_value = {'jobs':[dict(run=RUN,state='paused',worker_alive=False)]}
    request = dict(request, correction_id='correction001', correction_parent_step=6000,
        expected_checkpoint=str(parent/'step006000/checkpoint'), additional_steps=6000,
        learning_rate=1e-5, scheduler='constant', warmup_ratio=0,
        gpus=[2], microbatch=8, gradient_accumulation_steps=8, effective_batch=64,
        checkpoint_steps=[9000,12000], notes='从 Train006 原6k断点纠正 Batch 配置')
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint',return_value=identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'):
        plan = prepare(manager, request)
    assert plan['run_id'] == RUN
    assert plan['workbench_job_id'] == RUN+'__correction001'
    assert plan['continuation']['storage'] == 'correction-v1'
    assert plan['continuation']['parent_step'] == 6000
    assert plan['continuation']['parent_checkpoint'] == str(parent/'step006000/checkpoint')
    assert plan['output'] == str(parent/'continuations/correction001')
    assert plan['batch'] == dict(world_size=1,microbatch=8,accumulation=8,effective=64)
    assert archived.read_text() == json.dumps(original)


def test_legacy_separate_append_correction_uses_unchanged_root_parent_record(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    parent = manager._job.return_value[0]
    legacy = parent/'continuations/append001'
    legacy.mkdir(parents=True)
    (legacy/'job.json').write_text(json.dumps(dict(original,
        workbench_job_id=RUN+'__append001', optimizer_steps=12000)))
    (legacy/'status.json').write_text(json.dumps({'state':'paused','step':12000,'worker_alive':False}))
    root_record = (parent/'job.json').read_bytes()
    request = dict(request, correction_id='correction001', correction_parent_step=6000,
        expected_checkpoint=str(parent/'step006000/checkpoint'), additional_steps=6000,
        learning_rate=1e-5, scheduler='constant', warmup_ratio=0,
        gpus=[0,1], microbatch=8, gradient_accumulation_steps=4, effective_batch=64)
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint',return_value=identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'):
        plan = prepare(manager, request)
    assert plan['continuation']['storage'] == 'correction-v1'
    assert plan['continuation']['parent_job_path'] == str(parent/'job.json')
    assert plan['continuation']['parent_job_sha256'] == hashlib.sha256(root_record).hexdigest()
    assert plan['output'] == str(parent/'continuations/correction001')
    assert (parent/'job.json').read_bytes() == root_record


def test_parent_checkpoint_and_output_remain_available_to_additive_phase(tmp_path):
    from benchmarks.b1k2026.training.workbench import V12TrainingManager
    manager, request, original, identity = fixture(tmp_path)
    parent = manager._job.return_value[0]
    child = parent/'continuations/append001'
    child.mkdir(parents=True)
    (child/'job.json').write_text(json.dumps({'continuation':{'parent_checkpoint':request['expected_checkpoint']}}))
    native = V12TrainingManager(tmp_path)
    native._job = manager._job
    native.snapshot = manager.snapshot
    native._checkpoints = Mock(return_value=[dict(path=request['expected_checkpoint'],step=6000)])
    with pytest.raises(ValueError,match='retained by an additive'):
        native.delete_checkpoint(dict(run=RUN,checkpoint=request['expected_checkpoint'],preview=True))
    with pytest.raises(ValueError,match='retained by an additive'):
        native.delete(dict(run=RUN,preview=True,delete_files=True))

def test_in_place_start_and_second_addition(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    parent = manager._job.return_value[0]
    before = (parent/'job.json').read_bytes()
    (parent/'metrics.jsonl').write_text('{"step":6000}\n')
    manager._spawn = Mock(return_value={'job_id':RUN,'state':'starting'})
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint',return_value=identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'):
        assert start(manager,request)['job_id'] == RUN
    plan = json.loads((parent/'job.json').read_text())
    assert prior_plan_path(parent,6000).read_bytes() == before
    assert not (parent/'continuations').exists()
    assert (parent/'metrics.jsonl').read_text() == '{"step":6000}\n'
    assert checkpoint_recipe(plan,request['expected_checkpoint']) == original['recipe_sha256']
    assert manager._spawn.call_args.args[0] == parent
    checkpoint = parent/'step015000/checkpoint'
    checkpoint.mkdir(parents=True)
    (parent/'checkpoint_index.json').write_text(json.dumps({'checkpoint':str(checkpoint)}))
    (parent/'status.json').write_text(json.dumps({'state':'complete','step':15000}))
    manager._job.return_value = (parent,plan)
    next_identity = dict(identity,optimizer_step=15000,recipe_sha256=plan['recipe_sha256'])
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint',return_value=next_identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'):
        second = prepare(manager,dict(request,expected_checkpoint=str(checkpoint),additional_steps=2000))
    assert second['optimizer_steps'] == 17000
    assert second['output'] == str(parent)
    assert second['workbench_job_id'] == RUN


def test_phase_resume_view_rebinds_to_latest_checkpoint(tmp_path):
    for name in ('first','second'):
        ck = tmp_path/name
        ck.mkdir()
        (ck/'optimizer.pt').write_text(name)
        (ck/'trainer_state.json').write_text(json.dumps({'global_step':1}))
    view = phase_resume_view(tmp_path,tmp_path/'first',4)
    assert (view/'optimizer.pt').read_text() == 'first'
    phase_resume_view(tmp_path,tmp_path/'second',8)
    assert (view/'optimizer.pt').read_text() == 'second'
    assert json.loads((view/'trainer_state.json').read_text())['train_batch_size'] == 8


def test_explicit_paused_legacy_correction_allows_inplace_parent_without_touching_legacy(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    parent = manager._job.return_value[0]
    legacy = parent/'continuations/append001'
    legacy.mkdir(parents=True)
    legacy_plan = dict(original, workbench_job_id=RUN+'__append001', optimizer_steps=33766)
    (legacy/'job.json').write_text(json.dumps(legacy_plan))
    (legacy/'status.json').write_text(json.dumps({'state':'paused','step':33766,'worker_alive':False}))
    before = (legacy/'job.json').read_bytes()
    request = dict(request, correction_id='inplace', additional_steps=1000,
                   learning_rate=1e-5, scheduler='constant', warmup_ratio=0,
                   checkpoint_steps=[7000])
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint',return_value=identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'):
        plan = prepare(manager, request)
    assert plan['continuation']['storage'] == 'in-place-v1'
    assert plan['output'] == str(parent)
    assert (legacy/'job.json').read_bytes() == before


def test_correction_requires_exited_legacy_attempt(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    parent = manager._job.return_value[0]
    legacy = parent/'continuations/append001'
    legacy.mkdir(parents=True)
    (legacy/'job.json').write_text(json.dumps(dict(original, workbench_job_id=RUN+'__append001')))
    (legacy/'status.json').write_text(json.dumps({'state':'running','worker_alive':True}))
    request = dict(request, correction_id='inplace', learning_rate=1e-5,
                   scheduler='constant', warmup_ratio=0)
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint',return_value=identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'), \
         pytest.raises(ValueError, match='paused and exited'):
        prepare(manager, request)


def test_separate_correction_requires_all_prior_continuations_exited(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    parent = manager._job.return_value[0]
    archived = prior_plan_path(parent, 6000)
    archived.write_text(json.dumps(original))
    legacy = parent/'continuations/append001'
    legacy.mkdir(parents=True)
    (legacy/'job.json').write_text(json.dumps(dict(original,
        workbench_job_id=RUN+'__append001', optimizer_steps=33766)))
    (legacy/'status.json').write_text(json.dumps({'state':'running','worker_alive':True}))
    request = dict(request, correction_id='correction001', correction_parent_step=6000,
        expected_checkpoint=str(parent/'step006000/checkpoint'), additional_steps=10000,
        learning_rate=1e-5, scheduler='constant', warmup_ratio=0,
        gpus=[0,1], microbatch=8, gradient_accumulation_steps=4, effective_batch=64)
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint',return_value=identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'), \
         pytest.raises(ValueError, match='prior continuation must be paused and exited'):
        prepare(manager, request)


def test_normal_addition_does_not_ignore_prior_correction_attempt(tmp_path):
    manager, request, original, identity = fixture(tmp_path)
    parent = manager._job.return_value[0]
    correction = parent/'continuations/correction001'
    correction.mkdir(parents=True)
    (correction/'job.json').write_text(json.dumps(dict(original,
        workbench_job_id=RUN+'__correction001', optimizer_steps=15000)))
    (correction/'status.json').write_text(json.dumps({'state':'complete','worker_alive':False}))
    with patch('benchmarks.b1k2026.contracts.inspect_training_checkpoint',return_value=identity), \
         patch('benchmarks.b1k2026.training.continuation.subprocess.check_call'), \
         pytest.raises(ValueError, match='continuation already exists'):
        prepare(manager, request)


def test_correction_attempt_id_is_distinct_from_append_identity():
    assert split_job_id(RUN+'__correction001') == (RUN,'correction001')
    assert split_job_id(RUN+'__correction001/else')[1] is None
