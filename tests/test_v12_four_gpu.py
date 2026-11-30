"""N1.7 four-rank recipe invariants; no CUDA or model allocation."""
import copy
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'train'))
from v12_training_config import validate_four_gpu, validate_two_gpu, fingerprint


def request():
    return json.loads((ROOT/'configs/b1k2026_task40_four_gpu.example.json').read_text())


def test_batch_accumulation_is_not_counted_twice():
    value=request()
    validate_four_gpu(value)
    value['finetune']['global_batch_size']=128
    with pytest.raises(ValueError,match='batch equation'):
        validate_four_gpu(value)


def test_formal_gate_matches_scheduler_horizon_and_decoder():
    value=request()
    plan=dict(request=value,data_manifest_sha256='a'*64,source_revision='b'*40,adapter_source_sha256={'worker':'c'*64})
    formal=copy.deepcopy(plan)
    formal['request'].update(engineering_only=False,preflight_only=False,formal_training_number=1)
    formal['request'].pop('stop_after_steps')
    formal['request'].pop('pause_after_steps')
    validate_four_gpu(formal['request'])
    assert fingerprint(formal)==fingerprint(plan)
    formal['request']['finetune']['max_steps']=4
    assert fingerprint(formal)!=fingerprint(plan)
    with pytest.raises(ValueError,match='approved native'):
        validate_four_gpu(formal['request'])


def test_weights_only_checkpoint_is_not_accepted_for_four_rank_resume():
    value=request()
    value['training']['save_only_model']=True
    with pytest.raises(ValueError,match='full-state'):
        validate_four_gpu(value)


def test_archived_recipe_acceptance_survives_tensor_cleanup(tmp_path):
    from v12_acceptance import accepted_preflight, receipt_path
    value = request()
    run = 'v0_0__test04__exp01__run002__preflight001'
    value['accept_preflight'] = run
    plan = dict(request=value, data_manifest_sha256='a'*64, source_revision='b'*40,
                adapter_source_sha256={'worker': 'c'*64})
    evidence = dict(accepted=True, run_id=run, optimizer_step=4, fingerprint=fingerprint(plan),
        identity=dict(run_id=run, optimizer_step=4, complete=True, parameter_update_verified=True,
                      world_size=4, rank_update_verified=[0,1,2,3]),
        resume_events=[dict(rank=rank, step=2, optimizer_max_step=2) for rank in range(4)])
    path = receipt_path(tmp_path, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence))
    assert accepted_preflight(plan, tmp_path)['archived'] is True
    plan['request']['finetune']['learning_rate'] = .01
    with pytest.raises(ValueError, match='recipe/source/data'):
        accepted_preflight(plan, tmp_path)
    plan['request']['finetune']['learning_rate'] = 1e-4
    evidence['resume_events'].pop()
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match='evidence'):
        accepted_preflight(plan, tmp_path)


def test_acceptance_artifact_root_comes_from_canonical_job_output(tmp_path):
    from v12_acceptance import artifact_root_from_output, receipt_path
    output = tmp_path/'Output/B1k2026/v0/v00/train001'
    assert artifact_root_from_output(output) == tmp_path/'Output/B1k2026/v0/v00'
    training = tmp_path/'deployments/b1k2026_live/training/b1k2026'
    assert receipt_path(training, 'b1k2026__v0__v00__train001__preflight001',
                        project_root=tmp_path) == (
        tmp_path/'Output/B1k2026/v0/v00/preflight_evidence/'
        'b1k2026__v0__v00__train001__preflight001.json')


def test_two_gpu_recipe_uses_batch64_fused_adamw_and_keeps_scheduler_horizon():
    value = request()
    value.update(gpus=[0, 1], microbatch=8, effective_batch=64,
                 engineering_only=True, preflight_only=True,
                 stop_after_steps=100, pause_after_steps=50)
    value['finetune'].update(global_batch_size=16, gradient_accumulation_steps=4)
    value['training']['optim'] = 'adamw_torch_fused'
    validate_two_gpu(value)
    formal = copy.deepcopy(value)
    formal.update(engineering_only=False, preflight_only=False, formal_training_number=1,
                  run_id='b1k2026__v0__v00__train001',
                  supersedes_run='v0_0__test04__exp01__run002')
    formal.pop('stop_after_steps')
    validate_two_gpu(formal)
    formal['effective_batch'] = 128
    with pytest.raises(ValueError, match='batch equation'):
        validate_two_gpu(formal)


def test_two_gpu_formal_requires_explicit_supersede():
    value = request()
    value.update(gpus=[0, 1], microbatch=8, effective_batch=64,
                 engineering_only=False, preflight_only=False, formal_training_number=1,
                 run_id='b1k2026__v0__v00__train001')
    value['finetune'].update(global_batch_size=16, gradient_accumulation_steps=4)
    value['training']['optim'] = 'adamw_torch_fused'
    value.pop('stop_after_steps', None)
    with pytest.raises(ValueError, match='supersede'):
        validate_two_gpu(value)


def test_independent_lower_lr_control_preserves_recipe_and_resume_fingerprint():
    value = json.loads((ROOT/'configs/b1k2026_task40_two_gpu.example.json').read_text())
    value.update(run_id='b1k2026__v0__v00__train002__preflight001', gpus=[0, 3])
    value['finetune']['learning_rate'] = 1e-5
    validate_two_gpu(value)
    plan = dict(request=value, data_manifest_sha256='a'*64,
                source_revision='b'*40, adapter_source_sha256={'worker':'c'*64})
    formal = copy.deepcopy(plan)
    formal['request'].update(run_id='b1k2026__v0__v00__train002',
                             engineering_only=False, preflight_only=False, formal_training_number=2)
    formal['request'].pop('stop_after_steps')
    formal['request'].pop('pause_after_steps')
    validate_two_gpu(formal['request'])
    assert fingerprint(formal) == fingerprint(plan)
    formal['request']['formal_training_number'] = 1
    with pytest.raises(ValueError, match='ordinal'):
        validate_two_gpu(formal['request'])
    value['finetune']['learning_rate'] = 2e-5
    with pytest.raises(ValueError, match='learning rate'):
        validate_two_gpu(value)


def test_delegated_train003_intermediate_lr_is_single_variable_batch64_control():
    value=json.loads((ROOT/'Output/B1k2026/v0/v00/workflow/low-lr-training.json').read_text())
    value.update(run_id='b1k2026__v0__v00__train003',formal_training_number=3)
    value['finetune']['learning_rate']=3e-5
    validate_four_gpu(value)
    assert value['microbatch']==4 and value['effective_batch']==64
    assert value['finetune']['max_steps']==6000


def test_four_rank_control_keeps_batch64_and_fused_optimizer():
    value = json.loads((ROOT/'configs/b1k2026_task40_two_gpu.example.json').read_text())
    value.update(run_id='b1k2026__v0__v00__train002__preflight001', gpus=[0,1,2,3], microbatch=4)
    value['finetune']['learning_rate'] = 1e-5
    validate_four_gpu(value)
    value['finetune']['global_batch_size'] = 32
    with pytest.raises(ValueError, match='batch equation'):
        validate_four_gpu(value)


def test_constant_warmup_control_is_exact_lr1e5_recipe_and_fingerprinted():
    value = json.loads((ROOT/'Output/B1k2026/v0/v00/workflow/low-lr-training.json').read_text())
    value.update(run_id='b1k2026__v0__v00__train004', formal_training_number=4)
    original = copy.deepcopy(value)
    value['training']['lr_scheduler_type'] = 'constant_with_warmup'
    validate_four_gpu(value)
    metadata = dict(data_manifest_sha256='data', source_revision='source', adapter_source_sha256={})
    assert fingerprint(dict(metadata, request=value)) != fingerprint(dict(metadata, request=original))
    value['finetune']['learning_rate'] = 3e-5
    with pytest.raises(ValueError, match='scheduler'):
        validate_four_gpu(value)
    value['finetune']['learning_rate'] = 1e-5
    value['training']['lr_scheduler_type'] = 'constant'
    with pytest.raises(ValueError, match='scheduler'):
        validate_four_gpu(value)


def test_two_rank_preflight_receipt_accepts_both_rank_updates(tmp_path):
    from v12_acceptance import accepted_preflight, receipt_path
    value = request()
    value.update(gpus=[0, 1], microbatch=8, effective_batch=64,
                 engineering_only=True, preflight_only=True,
                 stop_after_steps=100, pause_after_steps=50)
    value['finetune'].update(global_batch_size=16, gradient_accumulation_steps=4)
    value['training']['optim'] = 'adamw_torch_fused'
    run = 'v0_0__test04__exp01__run003__preflight001'
    value['run_id'] = run
    value['accept_preflight'] = run
    plan = dict(run_id=run, request=value, data_manifest_sha256='a'*64,
                source_revision='b'*40, adapter_source_sha256={'worker': 'c'*64})
    evidence = dict(accepted=True, run_id=run, optimizer_step=100,
        fingerprint=fingerprint(plan), identity=dict(run_id=run, optimizer_step=100,
            complete=True, parameter_update_verified=True, world_size=2,
            rank_update_verified=[0, 1]),
        resume_events=[dict(rank=rank, step=50, optimizer_max_step=50) for rank in (0, 1)])
    path = receipt_path(tmp_path, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence))
    assert accepted_preflight(plan, tmp_path)['optimizer_step'] == 100


def test_archived_preflight_allows_only_non_execution_adapter_changes(tmp_path):
    from v12_acceptance import accepted_preflight, receipt_path
    value = request()
    value.update(gpus=[0, 1], microbatch=8, effective_batch=64,
                 engineering_only=True, preflight_only=True,
                 stop_after_steps=100, pause_after_steps=50)
    value['finetune'].update(global_batch_size=16, gradient_accumulation_steps=4)
    value['training']['optim'] = 'adamw_torch_fused'
    run = 'b1k2026__v0__v00__train001__preflight001'
    value.update(run_id=run, accept_preflight=run)
    from benchmarks.b1k2026.training.workbench import PREFLIGHT_EXECUTION_FILES
    old_sources = {name: 'a'*64 for name in PREFLIGHT_EXECUTION_FILES}
    old_sources.pop('benchmarks/b1k2026/training/worker.py')
    old_sources.update({'scripts/train_v12_b1k2026.py': 'a'*64,
                        'train/v12_workbench.py': 'b'*64})
    archived = dict(run_id=run, request=copy.deepcopy(value),
        data_manifest_sha256='c'*64, source_revision='d'*40,
        adapter_source_sha256=old_sources,
        output=str(tmp_path/'Output/B1k2026/v0/v00/train001'))
    evidence = dict(accepted=True, run_id=run, optimizer_step=100,
        fingerprint=fingerprint(archived), source_sha256=old_sources,
        identity=dict(run_id=run, optimizer_step=100, complete=True,
            parameter_update_verified=True, world_size=2, rank_update_verified=[0,1]),
        resume_events=[dict(rank=rank, step=50, optimizer_max_step=50) for rank in (0,1)])
    training = tmp_path/'deployments/b1k2026_live/training/b1k2026'
    path = receipt_path(training, run, project_root=tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence))
    formal = copy.deepcopy(archived)
    formal['request'].update(engineering_only=False, preflight_only=False,
                             formal_training_number=1, supersedes_run='v0_0__test04__exp01__run002')
    formal['request'].pop('stop_after_steps')
    formal['request'].pop('pause_after_steps')
    formal['request']['run_id'] = 'b1k2026__v0__v00__train001'
    formal['adapter_source_sha256'] = {**old_sources, 'train/v12_workbench.py': 'e'*64}
    assert accepted_preflight(formal, training)['archived'] is True
    formal['request']['finetune']['learning_rate'] = .002
    with pytest.raises(ValueError, match='recipe/source/data'):
        accepted_preflight(formal, training)
