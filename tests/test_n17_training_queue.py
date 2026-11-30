"""Persistent queue/strict recovery contracts; no model or GPU allocation."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'train')]
from benchmarks.b1k2026.training import workbench as native


def fixture(tmp_path, state='paused'):
    manager = native.V12TrainingManager(tmp_path)
    run = 'b1k2026__v0__v00__train002'
    job = tmp_path / 'Output/B1k2026/v0/v00/train002'
    checkpoint = job / 'step000050/checkpoint'
    checkpoint.mkdir(parents=True)
    plan = dict(run_id=run, output=str(job), benchmark='b1k2026', formal_training=True,
        adapter_root=str(tmp_path), adapter_source_sha256={}, recipe_sha256='recipe',
        data_manifest_sha256='data', optimizer_steps=6000, request=dict(
            notes='fixture', gpus=[0,1,2,3], minimum_free_mib=40000, seed=42,
            finetune=dict(max_steps=6000, save_steps=2000)))
    native.atomic(job / 'job.json', plan)
    native.atomic(job / 'status.json', dict(state=state, step=50))
    native.atomic(job / 'checkpoint_index.json', dict(checkpoint=str(checkpoint)))
    native.atomic(checkpoint / 'b1k2026_training.json', dict(run_id=run, complete=True, optimizer_step=50))
    native.atomic(checkpoint / 'trainer_state.json', dict(global_step=50))
    (job / 'metrics.jsonl').write_text('{"step":50}\n')
    identity = dict(run_id=run, optimizer_step=50, recipe_sha256='recipe',
        data_manifest_sha256='data', training_state_sha256={'optimizer':'same'})
    return manager, job, plan, checkpoint, identity


def test_failed_complete_checkpoint_is_exposed_for_same_run_recovery(tmp_path):
    manager, job, plan, checkpoint, identity = fixture(tmp_path, 'failed')
    with patch.object(native, 'inspect_training_checkpoint', return_value=identity):
        resume = manager.detail({'run':plan['run_id']})['job']['resume']
    assert resume['available'] and resume['enqueue_editable']
    assert resume['checkpoint'] == str(checkpoint) and resume['budget_editable'] is False


def test_queued_resume_does_not_require_free_gpu_or_spawn_training(tmp_path):
    manager, job, plan, checkpoint, identity = fixture(tmp_path)
    with patch.object(native, 'ADAPTER_FILES', ()), \
         patch.object(native, 'inspect_training_checkpoint', return_value=identity), \
         patch.object(manager, '_capacity', side_effect=ValueError('busy')), \
         patch.object(manager, '_spawn') as spawn, \
         patch.object(manager, '_launch_queue', return_value={'state':'queued'}) as queue:
        preview = manager.resume({'run':plan['run_id'], 'enqueue':True, 'preview':True})
        assert preview['enqueue'] and preview['optimizer_step'] == 50
        manager.resume({'run':plan['run_id'], 'enqueue':True})
        spawn.assert_not_called()
        assert queue.call_count == 1
    assert json.loads((job / 'job.json').read_text())['recipe_sha256'] == 'recipe'


def test_queue_cancel_does_not_signal_worker_and_keeps_checkpoint(tmp_path):
    manager, job, plan, checkpoint, identity = fixture(tmp_path, 'queued')
    queue = manager.training / 'queues' / plan['run_id']
    queue.mkdir(parents=True)
    native.atomic(queue / 'status.json', dict(status='queued', created_at='2026-11-30', jobs=[]))
    with patch.object(native.os, 'kill') as kill:
        result = manager.cancel({'run':plan['run_id']})
    assert result['state'] == 'cancelled' and checkpoint.is_dir()
    kill.assert_not_called()


def test_queue_bookkeeping_is_not_a_scientific_recipe_change():
    from benchmarks.b1k2026.training.config import fingerprint
    p = dict(request={'finetune':{'learning_rate':1e-5}}, data_manifest_sha256='data',
             source_revision='source', adapter_source_sha256={})
    q = dict(p, request=dict(p['request'], enqueue=True, depends_on=['some-run'],
                             auto_resume_preflight=True, cleanup_preflight=True))
    assert fingerprint(p) == fingerprint(q)


def test_archived_preflight_reservation_can_start_without_deleted_directory(tmp_path):
    from benchmarks.b1k2026.identity import validate_training_slot
    root = tmp_path / 'Output/B1k2026/v0/v00'
    evidence = root / 'preflight_evidence'
    evidence.mkdir(parents=True)
    run = 'b1k2026__v0__v00__train002'
    (evidence / (run + '__preflight001.json')).write_text('{}')
    validate_training_slot(root, run, engineering=False, accept_preflight=run+'__preflight001')


def test_archived_receipt_cannot_hide_changed_training_execution(tmp_path):
    from benchmarks.b1k2026.training.acceptance import accepted_preflight,receipt_path
    from benchmarks.b1k2026.training.config import fingerprint
    run='b1k2026__v0__v00__train002__preflight001'
    source={name:native.digest(ROOT/name) for name in native.PREFLIGHT_EXECUTION_FILES}
    plan=dict(adapter_root=str(ROOT),request={'accept_preflight':run},
        data_manifest_sha256='data',source_revision='source',adapter_source_sha256=source)
    evidence=dict(accepted=True,run_id=run,optimizer_step=100,fingerprint=fingerprint(plan),source_sha256=source,
        identity=dict(run_id=run,optimizer_step=100,complete=True,parameter_update_verified=True,
                      world_size=4,rank_update_verified=[0,1,2,3]),
        resume_events=[dict(rank=rank,step=50,optimizer_max_step=50) for rank in range(4)])
    target=receipt_path(tmp_path/'training',run);target.parent.mkdir(parents=True)
    target.write_text(json.dumps(evidence))
    # Routing-only source changes may use the receipt's historical full map.
    plan['adapter_source_sha256']=dict(source,routing='changed')
    assert accepted_preflight(plan,tmp_path/'training')['archived']
    plan['adapter_source_sha256'][native.PREFLIGHT_EXECUTION_FILES[0]]='changed'
    with pytest.raises(ValueError,match='execution'):
        accepted_preflight(plan,tmp_path/'training')


@pytest.mark.parametrize('matching,number,world_size',[(True,2,2),(False,2,2),(True,4,2),(True,2,1)])
def test_formal_prepare_defers_only_exact_submitted_automatic_preflight(tmp_path,matching,number,world_size):
    request=json.loads((ROOT/'configs/b1k2026_task40_two_gpu.example.json').read_text())
    for key in ('device','agent_plan'):request.pop(key)
    if world_size == 1:
        request.update(gpus=[0], microbatch=64, effective_batch=64, observation_stride=8,
            sampling_phase=0, gradient_checkpointing=True, data_preparation_workers=2,
            data_prefetch_shards=2, video_decode_threads=1)
        request['finetune'].update(global_batch_size=64, gradient_accumulation_steps=1, learning_rate=1e-4)
        request['training']['use_ddp'] = False
    base=tmp_path/'base';base.mkdir()
    manifest=tmp_path/'data.json'
    native.atomic(manifest,dict(benchmark='b1k2026',schema='native-v3-split-v1',upstream_revision='revision',
        views=dict(train=dict(tasks=[40],episodes=list(range(180))),validation=dict(episodes=list(range(20))))))
    request.update(run_id=f'b1k2026__v0__v00__train{number:03d}__preflight001',enqueue=True,
        auto_resume_preflight=True,base_checkpoint=str(base),base_sha256='base',data_manifest=str(manifest))
    root=tmp_path/'Output/B1k2026/v0/v00';root.mkdir(parents=True)
    reference = 'b1k2026__v0__v00__train002' if number == 4 else 'b1k2026__v0__v00__train001'
    prior=root/('train002' if number == 4 else 'train001');prior.mkdir()
    if number == 4:
        for reserved in (1, 3):
            (root/f'train{reserved:03d}').mkdir(exist_ok=True)
    (root/'task.md').write_text('fixture')
    device=dict(device_id='a100',label='fixture',training=str(tmp_path/'training'),
        experiment_root=str(tmp_path),identity_root=str(tmp_path),base_checkpoint=str(base),
        python=sys.executable,upstream=str(tmp_path))
    manager=native.V12TrainingManager(ROOT,device)
    gpu=[dict(index=i,uuid=str(i),total_mb=81920,used_mb=80000) for i in range(2)]
    with patch.object(native,'gpu_info',return_value=gpu),patch.object(native,'inspect_upstream',return_value={'revision':'revision'}),\
         patch.object(native,'inspect_checkpoint'),patch.object(native,'checkpoint_digest',return_value='base'),\
         patch.object(native.subprocess,'check_call'),patch.object(manager,'_spawn_queue_supervisor',return_value={'state':'queued'}),\
         patch.object(manager,'_spawn') as spawn:
        pending=manager.prepare(request)
        job=Path(pending['output']);job.mkdir(parents=True)
        native.atomic(job/'job.json',pending);native.atomic(job/'status.json',dict(state='queued',step=0))
        native.atomic(prior/'job.json',dict(pending,run_id=reference,formal_training=True))
        native.atomic(prior/'status.json',dict(state='complete',step=6000))
        if number == 4:
            request['depends_on'] = [reference]
        formal=dict(request,run_id=f'b1k2026__v0__v00__train{number:03d}',engineering_only=False,
            preflight_only=False,formal_training_number=number,accept_preflight=request['run_id'])
        for key in ('pause_after_steps','stop_after_steps','auto_resume_preflight'):formal.pop(key)
        if not matching:formal['finetune']=dict(formal['finetune'],learning_rate=1e-5)
        with patch('benchmarks.b1k2026.training.acceptance.accepted_preflight',side_effect=ValueError('not finished')):
            if matching:
                assert manager.prepare(formal)['preflight_pending']
                assert manager.start(formal)['state']=='queued'
            else:
                with pytest.raises(ValueError,match='matching submitted automatic preflight'):manager.prepare(formal)
        spawn.assert_not_called()


def queued_fixture(tmp_path, action='start'):
    manager, job, plan, checkpoint, identity = fixture(tmp_path, 'queued')
    plan['request']['data_manifest'] = str(tmp_path/'data.json')
    (tmp_path/'data.json').write_text('data')
    plan['data_manifest_sha256'] = native.digest(tmp_path/'data.json')
    native.atomic(job/'job.json', plan)
    directory = manager.queue_root/'queues'/plan['run_id']
    directory.mkdir(parents=True)
    native.atomic(directory/'status.json', dict(status='queued',created_at='2026-11-30T01:00:00'))
    config = dict(run=plan['run_id'],action=action,resume_request={'run':plan['run_id']})
    native.atomic(directory/'config.json', dict(config,gpus=[0,1,2,3]))
    return manager, job, plan, directory, config, identity


def test_queue_rechecks_predecessor_and_capacity_before_dispatch(tmp_path):
    manager, job, plan, directory, config, identity = queued_fixture(tmp_path)
    prior = tmp_path/'Output/B1k2026/v0/v00/train001'
    prior.mkdir()
    old = dict(plan,run_id='b1k2026__v0__v00__train001',output=str(prior))
    native.atomic(prior/'job.json',old)
    native.atomic(prior/'status.json',dict(state='paused',step=2000))
    with patch.object(manager,'_capacity'),patch.object(manager,'_spawn') as spawn:
        assert manager.queue_tick(config) is False
        assert json.loads((directory/'status.json').read_text())['waiting_for_runs'] == [old['run_id']]
        spawn.assert_not_called()
        native.atomic(prior/'status.json',dict(state='complete',step=6000))
        with patch('benchmarks.b1k2026.training.acceptance.accepted_preflight') as acceptance:
            manager.queue_tick(config)
            acceptance.assert_called_once()
            spawn.assert_called_once()


def test_queue_ignores_terminal_housekeeping_without_dispatch_config(tmp_path):
    manager, job, plan, directory, config, identity = queued_fixture(tmp_path)
    migration = manager.queue_root/'queues/name_migration'
    migration.mkdir()
    native.atomic(migration/'status.json',dict(status='completed'))
    plan['formal_training'] = False
    native.atomic(job/'job.json',plan)
    with patch.object(manager,'_capacity'),patch.object(manager,'_spawn') as spawn:
        assert manager.queue_tick(config) is False
        spawn.assert_called_once()


def test_explicit_completed_reference_replaces_unrelated_previous_ordinal(tmp_path):
    manager, job, plan, directory, config, identity = queued_fixture(tmp_path)
    reference = 'b1k2026__v0__v00__train003'
    plan['request']['depends_on'] = [reference]
    native.atomic(job/'job.json', plan)
    rows = [dict(run=plan['run_id'], state='queued', step=0, worker_alive=False),
            dict(run=reference, state='complete', step=6000, worker_alive=False)]
    with patch.object(manager, 'snapshot', return_value={'jobs': rows}), \
         patch.object(manager, '_capacity'), patch.object(manager, '_spawn') as spawn, \
         patch('benchmarks.b1k2026.training.acceptance.accepted_preflight'):
        manager.queue_tick(config)
        spawn.assert_called_once()


@pytest.mark.parametrize('valid_receipt', [True, False])
def test_cleaned_preflight_dependency_uses_strict_archived_acceptance(tmp_path, valid_receipt):
    manager, job, plan, directory, config, identity = queued_fixture(tmp_path)
    plan['preflight_pending'] = True
    plan['request'].update(depends_on=['b1k2026__v0__v00__train001'],
                          accept_preflight=plan['run_id']+'__preflight001')
    native.atomic(job/'job.json', plan)
    rows = [dict(run=plan['run_id'], state='queued', step=50, worker_alive=False),
            dict(run='b1k2026__v0__v00__train001', state='complete', worker_alive=False)]
    error = None if valid_receipt else ValueError('archived preflight evidence invalid')
    with patch.object(manager, 'snapshot', return_value={'jobs': rows}), \
         patch.object(manager, '_capacity'), patch.object(manager, '_spawn') as spawn, \
         patch('benchmarks.b1k2026.training.acceptance.accepted_preflight', side_effect=error) as acceptance:
        if valid_receipt:
            manager.queue_tick(config)
            spawn.assert_called_once()
            assert acceptance.called
        else:
            with pytest.raises(ValueError, match='archived preflight'):
                manager.queue_tick(config)
            spawn.assert_not_called()


def test_failed_predispatch_queue_recovers_same_identity_without_gpu(tmp_path):
    manager, job, plan, directory, config, identity = queued_fixture(tmp_path)
    for name in ('metrics.jsonl','checkpoint_index.json'):
        (job/name).unlink()
    native.atomic(job/'status.json',dict(state='failed',step=0,error='old queue migration'))
    native.atomic(directory/'status.json',dict(status='failed',created_at='original'))
    import shutil
    shutil.rmtree(job/'step000050')
    with patch.object(native,'ADAPTER_FILES',()),patch.object(manager,'_capacity',side_effect=ValueError('busy')),\
         patch.object(manager,'_spawn') as spawn,\
         patch.object(manager,'_spawn_queue_supervisor',return_value={'state':'queued'}):
        request=dict(run=plan['run_id'],enqueue=True,reason='repair predispatch queue',
                     expected_adapter_source_sha256={})
        assert manager.resume(dict(request,preview=True))['queue_recovery']
        assert manager.resume(request)['state']=='queued'
        spawn.assert_not_called()
    assert json.loads((job/'job.json').read_text())['run_id']==plan['run_id']
    assert json.loads((job/'status.json').read_text())['state']=='queued'
    assert (job/'queue_recovery_events.jsonl').is_file()


def test_failed_dependency_never_dispatches_next_training(tmp_path):
    manager, job, plan, directory, config, identity = queued_fixture(tmp_path)
    prior = tmp_path/'Output/B1k2026/v0/v00/train001';prior.mkdir()
    native.atomic(prior/'job.json',dict(plan,run_id='b1k2026__v0__v00__train001'))
    native.atomic(prior/'status.json',dict(state='failed',step=15))
    with patch.object(manager,'_spawn') as spawn:
        with pytest.raises(ValueError,match='dependency failed'):manager.queue_tick(config)
        spawn.assert_not_called()


def test_queue_waits_fifo_across_backends_but_not_disjoint_gpus(tmp_path):
    manager, job, plan, directory, config, identity = queued_fixture(tmp_path)
    plan['formal_training'] = False;native.atomic(job/'job.json',plan)
    earlier = directory.parent/'legacy-earlier';earlier.mkdir()
    native.atomic(earlier/'config.json',dict(gpus=[0]))
    native.atomic(earlier/'status.json',dict(status='queued',created_at='2026-11-29'))
    with patch.object(manager,'_capacity'),patch.object(manager,'_spawn') as spawn:
        manager.queue_tick(config);spawn.assert_not_called()
        native.atomic(earlier/'config.json',dict(gpus=[7]))
        manager.queue_tick(config);spawn.assert_called_once()


def test_native_queue_respects_legacy_direct_worker_without_pid_token(tmp_path):
    manager,job,plan,directory,config,identity=queued_fixture(tmp_path)
    plan['formal_training']=False;native.atomic(job/'job.json',plan)
    root=manager.queue_root/'legacy-direct';(root/'config').mkdir(parents=True)
    native.atomic(root/'config/web_launch.json',dict(gpus=[0]))
    native.atomic(root/'config/web_process.json',dict(pid=12345))
    native.atomic(root/'status.json',dict(status='running'))
    with patch.object(native,'process_token',return_value='alive'),patch.object(manager,'_capacity'),patch.object(manager,'_spawn') as spawn:
        manager.queue_tick(config);spawn.assert_not_called()
        assert json.loads((directory/'status.json').read_text())['waiting_for_runs']==['legacy-direct']


def test_queue_rejects_changed_frozen_source_at_dispatch(tmp_path):
    manager,job,plan,directory,config,identity=queued_fixture(tmp_path)
    plan.update(formal_training=False,adapter_source_sha256={'missing-worker.py':'original'})
    native.atomic(job/'job.json',plan)
    with patch.object(manager,'_capacity'),patch.object(manager,'_spawn') as spawn:
        with pytest.raises(ValueError,match='frozen source changed'):manager.queue_tick(config)
        spawn.assert_not_called()


def test_automatic_preflight_uses_strict_resume_not_fresh_initialization(tmp_path):
    manager, job, plan, directory, config, identity = queued_fixture(tmp_path)
    plan['formal_training'] = False
    plan['request'].update(auto_resume_preflight=True,pause_after_steps=50)
    native.atomic(job/'job.json',plan)
    native.atomic(job/'status.json',dict(state='paused',step=50))
    native.atomic(directory/'status.json',dict(status='training',created_at='2026-11-29'))
    with patch.object(manager,'resume') as resume,patch.object(manager,'_spawn') as spawn:
        assert manager.queue_tick(config) is False
        assert [call.args[0].get('preview',False) for call in resume.call_args_list] == [True,False]
        spawn.assert_not_called()
    # A deliberate manual pause must never be automatically undone.
    native.atomic(job/'pause.request',dict(stop_after_step=50))
    with patch.object(manager,'resume') as resume:
        assert manager.queue_tick(config) is True
        resume.assert_not_called()


def test_cleanup_runs_only_after_verified_formal_update_and_uses_protected_delete(tmp_path):
    manager, job, plan, checkpoint, identity = fixture(tmp_path)
    preflight = plan['run_id']+'__preflight001'
    plan['request']['accept_preflight'] = preflight
    with patch.object(manager,'_job'),patch.object(manager,'snapshot',return_value={'jobs':[
            dict(run=preflight,state='complete',worker_alive=False)]}),patch.object(manager,'delete',side_effect=[
            dict(expected_output='/exact/preflight',expected_cleanup_digest='digest'),dict(state='deleted')]) as delete:
        manager._cleanup_accepted_preflight(job,plan,dict(step=0))
        delete.assert_not_called()
        manager._cleanup_accepted_preflight(job,plan,dict(step=1))
        assert len(delete.call_args_list) == 2
        assert delete.call_args_list[1].args[0] == dict(run=preflight,permanent=True,preview=False,
            confirm=True,expected_output='/exact/preflight',expected_cleanup_digest='digest')
        manager._cleanup_accepted_preflight(job,plan,dict(step=2))
        assert len(delete.call_args_list) == 2


def test_failed_unsaved_updates_need_explicit_rollback_and_are_archived(tmp_path):
    manager, job, plan, checkpoint, identity = fixture(tmp_path,'failed')
    (job/'metrics.jsonl').write_text('{"step":50}\n{"step":51}\n')
    (job/'loss.jsonl').write_text('{"step":50,"loss":0.2}\n{"step":51,"loss":0.1}\n')
    request=dict(run=plan['run_id'],expected_checkpoint=str(checkpoint),
        expected_adapter_source_sha256={},reason='recover exact last full save',preview=True)
    with patch.object(native,'inspect_training_checkpoint',return_value=identity),patch.object(manager,'_capacity'),patch.object(manager,'_spawn'):
        with pytest.raises(ValueError,match='beyond published'):manager.resume(request)
        preview=manager.resume(dict(request,discard_unsaved_steps=True))
        assert preview['discarded_unsaved_steps']==1 and not list(job.glob('unsaved-recovery-*'))
        manager.resume(dict(request,discard_unsaved_steps=True,preview=False))
    archive=next(job.glob('unsaved-recovery-*'))
    assert len((archive/'metrics.jsonl').read_text().splitlines())==2
    assert json.loads((job/'metrics.jsonl').read_text())['step']==50
    assert json.loads((archive/'recovery.json').read_text())['discarded_unsaved_steps']==1
    assert checkpoint.is_dir()


def test_dead_queue_supervisor_restarts_without_changing_fifo_or_identity(tmp_path):
    manager,job,plan,directory,config,identity=queued_fixture(tmp_path)
    before=(directory/'status.json').read_bytes()
    with patch.object(manager,'_spawn_queue_supervisor',return_value={'state':'queued'}) as launch:
        assert manager.resume({'run':plan['run_id'],'preview':True})['queue_recovery']
        launch.assert_not_called()
        manager.resume({'run':plan['run_id']})
        launch.assert_called_once()
    assert (directory/'status.json').read_bytes()==before


def test_queued_resume_dispatch_preserves_raw_worker_status(tmp_path):
    manager,job,plan,checkpoint,identity=fixture(tmp_path)
    plan['formal_training']=False
    native.atomic(job/'job.json',plan)
    with patch.object(native,'inspect_training_checkpoint',return_value=identity),patch.object(manager,'_capacity'):
        with patch.object(manager,'_spawn_queue_supervisor',return_value={'state':'queued'}):
            manager.resume({'run':plan['run_id'],'enqueue':True})
        directory=manager.queue_root/'queues'/plan['run_id']
        config=json.loads((directory/'config.json').read_text())
        manager.queue_dispatching=True
        with patch.object(manager,'_spawn') as spawn:
            manager.queue_tick(config)
            spawn.assert_called_once()
    assert json.loads((job/'status.json').read_text())==dict(state='paused',step=50)


def test_real_cpu_supervisor_waits_deduplicates_and_cancels_without_gpu_training(tmp_path):
    manager,job,plan,directory,config,identity=queued_fixture(tmp_path)
    prior=tmp_path/'Output/B1k2026/v0/v00/train001';prior.mkdir()
    native.atomic(prior/'job.json',dict(plan,run_id='b1k2026__v0__v00__train001'))
    native.atomic(prior/'status.json',dict(state='paused',step=50))
    device=dict(device_id='a100',label='CPU fixture',training=str(manager.training),
        experiment_root=str(tmp_path),python=sys.executable,upstream=str(tmp_path))
    config.update(backend='b1k2026',source=str(ROOT),device=device,output=str(job),gpus=[0,1,2,3])
    native.atomic(directory/'config.json',config)
    binaries=tmp_path/'bin';binaries.mkdir()
    smi=binaries/'nvidia-smi'
    smi.write_text('#!/bin/sh\nprintf "0, uuid0, 81920, 0\\n1, uuid1, 81920, 0\\n2, uuid2, 81920, 0\\n3, uuid3, 81920, 0\\n"\n')
    smi.chmod(0o755)
    argv=[sys.executable,str(ROOT/'workbench/jobs/training_queue.py'),'--config',str(directory/'config.json')]
    env=dict(os.environ,PATH=str(binaries)+os.pathsep+os.environ['PATH'])
    first=subprocess.Popen(argv,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            if json.loads((directory/'status.json').read_text()).get('waiting_for_runs'):break
            if first.poll() is not None:pytest.fail(first.communicate()[1])
            time.sleep(.05)
        else:pytest.fail('supervisor did not persist its pending dependency')
        second=subprocess.run(argv,env=env,capture_output=True,text=True,timeout=10)
        assert second.returncode==0,second.stderr
        assert not (job/'worker.json').exists()
        manager.cancel({'run':plan['run_id']})
        _,error=first.communicate(timeout=10)
        assert first.returncode==0,error
        assert json.loads((job/'status.json').read_text())['state']=='cancelled'
    finally:
        if first.poll() is None:first.terminate();first.communicate(timeout=10)
