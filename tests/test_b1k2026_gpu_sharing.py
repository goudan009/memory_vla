"""Opt-in independent engineering co-location; no GPU allocation."""
from unittest.mock import patch
import json
from pathlib import Path
import sys

import pytest

from benchmarks.b1k2026.training.workbench import V12TrainingManager


def manager_and_request(tmp_path):
    manager = V12TrainingManager(tmp_path)
    manager.device_id = 'a100'
    request = dict(run_id='new', gpus=[2], engineering_only=True,
                   preflight_only=True, gpu_sharing_group='efficiency-D',
                   minimum_free_mib=35000)
    return manager, request


def test_default_remains_exclusive(tmp_path):
    manager, request = manager_and_request(tmp_path)
    request.pop('gpu_sharing_group')
    row = dict(run='other', gpus=[2], state='running', worker_alive=True)
    with patch.object(manager, 'snapshot', return_value={'jobs': [row]}):
        with pytest.raises(ValueError, match='already has a live'):
            manager._check_gpu_reservations(request)


def test_two_matching_independent_preflights_may_share(tmp_path):
    manager, request = manager_and_request(tmp_path)
    peer = dict(request=dict(request, run_id='other'), formal_training=False)
    row = dict(run='other', gpus=[2], state='running', worker_alive=True)
    with patch.object(manager, 'snapshot', return_value={'jobs': [row]}), \
         patch.object(manager, '_job', return_value=(None, peer)):
        manager._check_gpu_reservations(request)


@pytest.mark.parametrize('change', [
    {'gpu_sharing_group': 'another-group'},
    {'gpu_sharing_group': None},
    {'engineering_only': False},
    {'preflight_only': False},
    {'enqueue': True},
    {'gpus': [2, 3]},
])
def test_unrelated_or_non_engineering_peer_not_shareable(tmp_path, change):
    manager, request = manager_and_request(tmp_path)
    other = dict(request, run_id='other', **change)
    peer = dict(request=other, formal_training=False)
    row = dict(run='other', gpus=[2], state='running', worker_alive=True)
    with patch.object(manager, 'snapshot', return_value={'jobs': [row]}), \
         patch.object(manager, '_job', return_value=(None, peer)):
        with pytest.raises(ValueError):
            manager._check_gpu_reservations(request)


@pytest.mark.parametrize('change', [
    {'gpu_sharing_group': ''}, {'gpu_sharing_group': True},
    {'gpu_sharing_group': '../other'}, {'gpu_sharing_group': 'a' * 65},
    {'engineering_only': False}, {'preflight_only': False},
    {'enqueue': True}, {'auto_resume_preflight': True}, {'gpus': [2, 3]},
])
def test_invalid_sharing_request_rejected_even_on_idle_card(tmp_path, change):
    manager, request = manager_and_request(tmp_path)
    request.update(change)
    with pytest.raises(ValueError, match='single-A100 direct engineering'):
        manager._validate_gpu_sharing(request)


def test_sharing_is_limited_to_two_processes(tmp_path):
    manager, request = manager_and_request(tmp_path)
    rows = [dict(run=run, gpus=[2], state='running') for run in ('one', 'two')]
    with patch.object(manager, 'snapshot', return_value={'jobs': rows}):
        with pytest.raises(ValueError, match='only two'):
            manager._check_gpu_reservations(request)


def test_other_gpus_and_exited_jobs_do_not_block(tmp_path):
    manager, request = manager_and_request(tmp_path)
    rows = [dict(run='other-gpu', gpus=[3], state='running', worker_alive=True),
            dict(run='exited', gpus=[2], state='complete', worker_alive=False)]
    with patch.object(manager, 'snapshot', return_value={'jobs': rows}):
        manager._check_gpu_reservations(request)


def test_complete_but_not_exited_worker_still_reserves_gpu(tmp_path):
    manager, request = manager_and_request(tmp_path)
    request.pop('gpu_sharing_group')
    row = dict(run='exiting', gpus=[2], state='complete', worker_alive=True)
    with patch.object(manager, 'snapshot', return_value={'jobs': [row]}):
        with pytest.raises(ValueError, match='already has a live'):
            manager._check_gpu_reservations(request)


def test_sharing_does_not_skip_memory_admission(tmp_path):
    manager, request = manager_and_request(tmp_path)
    with patch('benchmarks.b1k2026.training.workbench.gpu_info', return_value=[
            dict(index=2, total_mb=81920, used_mb=60000)]):
        with pytest.raises(ValueError, match='capacity unavailable'):
            manager._capacity(request)


def test_prepare_retains_explicit_group_in_recipe_and_admits_matching_peer(tmp_path):
    from benchmarks.b1k2026.training import workbench as native
    root = Path(__file__).resolve().parents[1]
    request = json.loads((root / 'configs/b1k2026_task40_two_gpu.example.json').read_text())
    for key in ('device', 'agent_plan'):
        request.pop(key, None)
    base = tmp_path / 'base'
    base.mkdir()
    manifest = tmp_path / 'data.json'
    native.atomic(manifest, dict(benchmark='b1k2026', schema='native-v3-split-v1',
        upstream_revision='revision', views=dict(train=dict(tasks=[40], episodes=list(range(180))),
                                               validation=dict(episodes=list(range(20))))))
    experiment = tmp_path / 'Output/B1k2026/v0/v00'
    experiment.mkdir(parents=True)
    (experiment / 'task.md').write_text('test fixture')
    request.update(run_id='b1k2026__v0__v00__train001__preflight001', gpus=[2],
        microbatch=32, effective_batch=32, base_checkpoint=str(base), base_sha256='base',
        data_manifest=str(manifest), gpu_sharing_group='efficiency-D', minimum_free_mib=35000)
    request['finetune'].update(global_batch_size=32, gradient_accumulation_steps=1)
    device = dict(device_id='a100', label='fixture', training=str(tmp_path / 'training'),
        experiment_root=str(tmp_path), identity_root=str(tmp_path), base_checkpoint=str(base),
        python=sys.executable, upstream=str(tmp_path))
    manager = native.V12TrainingManager(root, device)
    peer_request = dict(request, run_id='b1k2026__v0__v00__train002__preflight001')
    row = dict(run=peer_request['run_id'], gpus=[2], state='running', worker_alive=True)
    with patch.object(native, 'gpu_info', return_value=[dict(index=2, uuid='gpu2', total_mb=81920, used_mb=30000)]), \
         patch.object(native, 'inspect_upstream', return_value={'revision': 'revision'}), \
         patch.object(native, 'inspect_checkpoint'), \
         patch.object(native, 'checkpoint_digest', return_value='base'), \
         patch.object(native.subprocess, 'check_call'), \
         patch.object(manager, 'snapshot', return_value={'jobs': [row]}), \
         patch.object(manager, '_job', return_value=(None, dict(request=peer_request, formal_training=False))):
        plan = manager.prepare(request)
        assert plan['request']['gpu_sharing_group'] == 'efficiency-D'
        assert plan['batch'] == dict(world_size=1, microbatch=32, accumulation=1, effective=32)
        assert not plan['formal_training']
        request.pop('gpu_sharing_group')
        with pytest.raises(ValueError, match='already has a live'):
            manager.prepare(request)
