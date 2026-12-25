"""Native evaluation controls use the shared API without GPU workloads."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation/scripts'))
from groot_web_launch import LaunchManager
from test_v12_workbench_route import _fixture_checkpoint, c


@pytest.fixture
def native(tmp_path, monkeypatch):
    manager = LaunchManager(tmp_path, log_root=tmp_path / 'logs')
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    _fixture_checkpoint(checkpoint)
    upstream = tmp_path / 'upstream'; upstream.mkdir()
    behavior = tmp_path / 'behavior'; behavior.mkdir()
    python = tmp_path / 'python'; python.touch()
    config = dict(python=python, upstream=upstream, behavior_python=python,
                  behavior_root=behavior, checkpoint=checkpoint,
                  checkpoint_sha256=c.checkpoint_digest(checkpoint))
    monkeypatch.setattr(c, 'inspect_upstream', lambda root: dict(root=str(root), revision=c.FORK_REVISION))
    monkeypatch.setattr(manager, '_v12_config', lambda: config)
    request = dict(version='V_0_0', benchmark='b1k2026', protocol=c.B1K2026,
                   task='turning_on_radio', instance=3, seed=42, notes='V0.0 fixture',
                   record_video=True, video_steps_per_render=48, rollouts=3)
    return manager, request


def archive(manager, plan):
    output = Path(plan['output'])
    plan.update(job_id='fixture-job', started_at='fixture')
    (output / 'job.json').write_text(json.dumps(plan))
    (output / 'runner.json').write_text(json.dumps(dict(state='complete')))
    (output / 'json').mkdir(exist_ok=True)
    (output / 'json/radio_3_0.json').write_text(json.dumps(dict(instance_id=3, success=False)))
    manager.log_root.mkdir(exist_ok=True)
    log = manager.log_root / 'fixture.log'; log.touch()
    manager.jobs.append(dict(id='fixture-job', plan=plan, process=SimpleNamespace(pid=0, poll=lambda: 0),
        gpus={'0'}, log_path=log, command='fixture', started_at='fixture', process_start=None))
    return output


def test_native_rounds_recording_and_append_preserve_originals(native):
    manager, request = native
    plan = manager.prepare(request)['plan']
    assert plan['rollouts'] == 3
    assert plan['evaluator']['num_rollouts'] == 3
    assert plan['evaluator']['video_steps_per_render'] == 48
    output = archive(manager, plan)
    original = (output / 'json/radio_3_0.json').read_bytes()
    resumed = manager.prepare(dict(benchmark='b1k2026', resume_from=str(output.relative_to(manager.root)), additional_episodes=5))['plan']
    assert resumed['output'] == str(output)
    assert resumed['rollouts'] == 6  # one completed + five additional
    assert resumed['additional_episodes'] == 5
    assert resumed['evaluator']['output'] != str(output)
    assert resumed['evaluator']['seed'] != plan['evaluator']['seed']
    assert resumed['checkpoint_sha256'] == plan['checkpoint_sha256']
    assert (output / 'json/radio_3_0.json').read_bytes() == original


def test_resume_initial_interruption_without_valid_episode_keeps_original_seed(native):
    manager, request = native
    plan = manager.prepare(request)['plan']
    output = archive(manager, plan)
    (output / 'json/radio_3_0.json').unlink()
    resumed = manager.prepare(dict(benchmark='b1k2026', resume_from=str(output.relative_to(manager.root))))['plan']
    assert resumed['recorded_episodes'] == 0
    assert resumed['evaluator']['seed'] == request['seed']
    assert resumed['resume_history'][-1]['seed_cursor'] == 0
    assert resumed['rollouts'] == plan['rollouts']
    assert resumed['output'] == str(output)


def test_bound_stage_sidecar_is_ready_without_official_results(native):
    from benchmarks.b1k2026.evaluation.stage_artifacts import write_stage_artifact
    manager, request = native
    plan = manager.prepare(request)['plan']
    unit = dict(unit_id='u1', source_episode_id=8180, state_ref='snapshot', execution='independent',
                stages=[dict(stage_id='a', occurrence_id='a')])
    stage_plan = dict(protocol='diagnostic-stage-v1', units=[unit])
    plan.update(stage_protocol=stage_plan['protocol'], stage_plan=stage_plan)
    output = archive(manager, plan)
    (output/'json/radio_3_0.json').unlink()  # This fixture is diagnostic-only.
    record = dict(unit, valid=True,
                  stages=[dict(stage_id='a', occurrence_id='a', status='success')])
    write_stage_artifact(output, stage_plan, [record])
    row = manager.snapshot()[0]
    assert row['result_ready'] is True
    assert row['stage_summary']['recorded_units'] == 1
    assert row['native_results'] == [] and row['native_metrics'] == []
    assert row['management']['append'] is False
    assert any(a['path'] == 'stage_diagnostics.json' for a in row['artifacts'])


def test_native_delete_requires_matching_preview_and_never_deletes_checkpoint(native):
    manager, request = native
    output = archive(manager, manager.prepare(request)['plan'])
    target = str(output.relative_to(manager.root))
    with pytest.raises(ValueError, match='预览|确认'):
        manager.delete(dict(run=target))
    preview = manager.delete(dict(run=target, preview=True))
    assert preview['expected_output'] == str(output)
    (output / 'changed.txt').write_text('changed since preview')
    with pytest.raises(ValueError, match='变化|预览'):
        manager.delete(dict(run=target, confirm=True, expected_output=str(output),
                            expected_cleanup_digest=preview['expected_cleanup_digest']))
    preview = manager.delete(dict(run=target, preview=True))
    result = manager.delete(dict(run=target, confirm=True, expected_output=str(output),
        expected_cleanup_digest=preview['expected_cleanup_digest']))
    assert result['state'] == 'deleted' and not output.exists()
    assert manager._v12_config()['checkpoint'].is_dir()
    assert manager.snapshot() == []
    with pytest.raises(ValueError):
        manager.delete(dict(run='Output/B1k2026/v0/v00/../../..', preview=True))


def test_completed_job_refresh_preserves_archive_and_delete_confirmation(native, monkeypatch):
    import groot_web_launch
    manager, request = native
    output = archive(manager, manager.prepare(request)['plan'])
    record = output / 'evaluation.json'
    record.write_text(json.dumps(dict(notes='keep original notes')))
    monkeypatch.setattr(groot_web_launch.time, 'strftime', lambda *_: 'first completion')
    manager.snapshot()
    original = record.read_bytes()
    original_stat = record.stat()
    target = str(output.relative_to(manager.root))
    preview = manager.delete(dict(run=target, preview=True))

    monkeypatch.setattr(groot_web_launch.time, 'strftime', lambda *_: 'later list refresh')
    for _ in range(3):
        manager.snapshot()
    assert record.read_bytes() == original
    assert record.stat().st_ino == original_stat.st_ino
    assert record.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert json.loads(original)['notes'] == 'keep original notes'
    assert manager.delete(dict(run=target, preview=True)) == preview
    result = manager.delete(dict(run=target, confirm=True,
        expected_output=preview['expected_output'],
        expected_cleanup_digest=preview['expected_cleanup_digest']))
    assert result['state'] == 'deleted' and not output.exists()
    assert manager._v12_config()['checkpoint'].is_dir()


def test_changed_episode_still_updates_archive_and_invalidates_delete_preview(native):
    manager, request = native
    output = archive(manager, manager.prepare(request)['plan'])
    record = output / 'evaluation.json'
    record.write_text('{}')
    manager.snapshot()
    target = str(output.relative_to(manager.root))
    preview = manager.delete(dict(run=target, preview=True))
    (output / 'json/radio_3_0.json').write_text(json.dumps(dict(instance_id=3, success=True)))
    manager.snapshot()
    assert json.loads(record.read_text())['metrics'][0]['success'] is True
    with pytest.raises(ValueError, match='变化|预览'):
        manager.delete(dict(run=target, confirm=True,
            expected_output=preview['expected_output'],
            expected_cleanup_digest=preview['expected_cleanup_digest']))
    assert output.is_dir()


def test_added_missing_metric_fields_do_not_rewrite_historical_archive(native):
    manager, request = native
    output = archive(manager, manager.prepare(request)['plan'])
    (output / 'evaluation.json').write_text('{}')
    manager.snapshot()
    record_path = output / 'evaluation.json'
    record = json.loads(record_path.read_text())
    # A sealed archive from before the migration has no new nullable fields.
    for metric in record['metrics']:
        for key in list(metric):
            if key.startswith('legacy_'):
                del metric[key]
    record_path.write_text(json.dumps(record))
    original = record_path.read_bytes()
    original_stat = record_path.stat()
    manager.snapshot()
    assert record_path.read_bytes() == original
    assert record_path.stat().st_mtime_ns == original_stat.st_mtime_ns


def test_native_video_sampling_keeps_policy_steps_and_seeds_distinct():
    from benchmarks.b1k2026.evaluation.evaluator import configure_recording
    frames, seeds = [], []
    class Evaluator:
        def _write_video(self, state):
            frames.append(state)
        def run(self, instances, **kw):
            for _ in range(100):
                self._write_video('camera')
            return kw
    configure_recording(Evaluator, steps_per_frame=24, seed=42, seed_stride=2, seed_everything=seeds.append)
    evaluator = Evaluator()
    a = evaluator.run([3], rollout_id=0)
    b = evaluator.run([3], rollout_id=1)
    assert a['video_fps'] == b['video_fps'] == 20
    assert len(frames) == 10  # five recorded frames each, all 200 control steps still executed
    assert seeds == [42, 44]


def test_native_result_api_keeps_progress_efficiency_and_protocol(native):
    manager, request = native
    plan = manager.prepare(request)['plan']
    assert plan['evaluation_protocol']['timeout_multiplier'] == 1.5
    assert plan['evaluator']['timeout_multiplier'] == 1.5
    output = archive(manager, plan)
    folder = output/'json'
    (folder/'episode.json').write_text(json.dumps(dict(instance_id=301,steps=150,success=False,q_score={'final':0},
        time={'simulator_time':5},agent_distance={'base':3},
        workbench={'task_progress':50,'current_task_progress':0,'evaluation_protocol':{'timeout_multiplier':1.5}})))
    row = manager.snapshot()[0]
    assert row['native_metrics'][0]['time']['simulator_time'] == 5
    assert row['native_metrics'][0]['task_progress'] == 50
    assert row['native_metrics'][0]['current_task_progress'] == 0
    assert row['evaluation_protocol']['timeout_multiplier'] == 1.5


def test_append_start_preserves_job_identity_and_survives_reload(native, monkeypatch):
    import groot_web_launch
    from view_results import restore_evaluation_jobs
    manager, request = native
    output = archive(manager, manager.prepare(request)['plan'])
    prepared = manager.prepare(dict(benchmark='b1k2026', resume_from=str(output.relative_to(manager.root)), additional_episodes=2))
    monkeypatch.setattr(manager, 'prepare', lambda request: prepared)
    monkeypatch.setattr(groot_web_launch.subprocess, 'Popen', lambda *a, **kw: SimpleNamespace(pid=0, poll=lambda: 0))
    monkeypatch.setattr('benchmarks.b1k2026.evaluation.auto_evaluation.local_gpus',
                        lambda: [dict(index=0, total_mb=49152, used_mb=1000)])
    result = manager.start({})
    assert result['id'] == 'fixture-job'
    assert len(manager.jobs) == 1
    assert result['rollouts'] == 3
    assert result['management']['append']
    assert result['native_episode_keys'] == ['json/radio_3_0.json']
    assert len(result['resume_history']) == 1
    restored = LaunchManager(manager.root, log_root=manager.log_root)
    restore_evaluation_jobs(restored, [result])
    status = restored.snapshot()[0]
    assert status['rollouts'] == 3
    assert status['id'] == 'fixture-job'
    assert status['resume_history'] == result['resume_history']


def test_native_control_http_routes_and_active_deletion(native):
    import threading
    import urllib.error
    import urllib.request
    import view_results as viewer
    manager, request = native
    output = archive(manager, manager.prepare(request)['plan'])
    class Handler(viewer.Handler):
        launch_manager = manager
        evaluation_devices = {'a6000': object()}  # must not enter the 2025 path resolver
    with viewer.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            def post(action, payload):
                req = urllib.request.Request(f'http://127.0.0.1:{server.server_port}/api/launch/{action}',
                    data=json.dumps(dict(payload, device='local')).encode(), headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req) as response:
                    return json.load(response)
            preview = post('delete', dict(run='b1k2026/fixture-job', benchmark='b1k2026', preview=True))
            assert preview['expected_output'] == str(output)
            manager.jobs[0]['process'] = SimpleNamespace(pid=0, poll=lambda: None)
            with pytest.raises(urllib.error.HTTPError) as exc:
                post('delete', dict(run=str(output.relative_to(manager.root)), preview=True))
            assert exc.value.code == 400
            assert output.is_dir()
        finally:
            server.shutdown(); thread.join(timeout=5)


def test_dual_append_one_then_more_keeps_both_environments(native):
    manager, request = native
    spec = manager._v12_prepare(request, policy_only=True)
    endpoints = [dict(host='127.0.0.1', port=p) for p in (8033, 8034)]
    services = {e['port']: dict(spec, **e, pid=0, start_ticks='fixture', state='ready',
                              serve_spec=dict(spec, **e)) for e in endpoints}
    manager.policy_resolver = lambda host, port: services[port]
    request.update(use_existing_policy=True, policy_host='127.0.0.1', policy_port=8033,
                   instances=[3, 4], policy_endpoints=endpoints, native_diagnostics=False)
    original = manager.prepare(request)['plan']
    original.pop('request')  # Existing formal evaluations predate the saved-request field.
    output = archive(manager, original)
    resume = dict(benchmark='b1k2026', resume_from=str(output.relative_to(manager.root)), additional_episodes=1)
    first = manager.prepare(resume)['plan']
    assert len(first['parallel_environments']) == 1
    (output / 'job.json').write_text(json.dumps(dict(first, job_id='fixture-job')))
    manager.jobs[0]['plan'] = first
    assert manager.snapshot()[0]['environment_count'] == 2
    second = manager.prepare(dict(resume, additional_episodes=5))['plan']
    environments = second['parallel_environments']
    assert [e['eval_spec']['num_rollouts'] for e in environments] == [3, 2]
    assert [e['instance'] for e in environments] == [3, 4]
    assert first['seed_cursor'] == original['seed_cursor'] + 1
    assert environments[0]['eval_spec']['seed'] == request['seed'] + first['seed_cursor']


def test_stage_dual_uses_each_certified_source_and_keeps_provenance(native, monkeypatch):
    from test_v12_workbench_route import _training_checkpoint
    from benchmarks.b1k2026.stages.registry import StageRegistry
    import benchmarks.b1k2026.evaluation.stage_bundle as bundles
    manager, request = native
    checkpoint = manager.root/'Output/B1k2026/v0/v00/train001/step000004/checkpoint'
    checkpoint.mkdir(parents=True)
    identity = _training_checkpoint(checkpoint)
    (checkpoint.parent.parent/'job.json').write_text(json.dumps(dict(
        run_id=identity['run_id'], data_manifest_sha256=identity['data_manifest_sha256'], request={})))
    payload = dict(schema_version=1, task_id=40, dataset_revision='fixture',
        annotation_revision='fixture', task_prompt=identity['task_prompts']['40'],
        stages=[dict(stage_id=s, label=s) for s in ('grasp', 'other')],
        episodes=[dict(source_episode_id=eid, split='validation', length=20,
            occurrences=[dict(stage_id=s, occurrence_id=s, start=i*10, end=(i+1)*10)
                         for i,s in enumerate(('grasp','other'))]) for eid in (8180,8186,8188)])
    registry = StageRegistry(payload)
    catalog = manager.root/'catalog'; catalog.mkdir()
    (catalog/'task040.json').write_text(json.dumps(payload))
    monkeypatch.setenv('B1K2026_STAGE_REGISTRY_ROOT', str(catalog))
    monkeypatch.setattr(bundles, 'selected_bundle', lambda *a, **kw: {})
    monkeypatch.setattr(manager, '_stage_gpu_preflight', lambda *a: dict(free_mb=35000))
    request.update(task='make_microwave_popcorn', model_role='self_trained', engineering_only=True,
        checkpoint=str(checkpoint), checkpoint_sha256=identity['checkpoint_sha256'],
        instance=0, rollouts=1, gpu_index=1, policy_port=8040)
    spec = manager._v12_prepare(request, policy_only=True)
    service = dict(spec, pid=0, start_ticks='fixture', state='ready', serve_spec=spec)
    manager.policy_resolver = lambda *a: service
    request.update(use_existing_policy=True,
        policy_endpoints=[dict(host='127.0.0.1', port=8040)]*2,
        instances=[0,2], environment_gpus=[1,1], native_diagnostics=False,
        stage_selection=dict(stage_ids=['grasp'], execution='independent', language='task',
                             registry_sha256=registry.sha256))
    seen = []
    def certified(project, registry, selection, eid, **kw):
        seen.append(eid)
        if eid == 8186:
            raise ValueError('source has no physical certificate')
        return dict(protocol='diagnostic-stage-v1', scene_protocol='native-scene',
            source_episode_id=eid, bundle_sha256=str(eid), bundle_job='cert-'+str(eid),
            units=[dict(unit_id=kw['environment_id'], source_episode_id=eid,
                        state_ref='state-'+str(eid), video_ref='videos/rollout.mp4')])
    monkeypatch.setattr(bundles, 'diagnostic_plan', certified)
    plan = manager.prepare(request)['plan']
    assert seen == [8180,8188]
    assert [p['eval_spec']['stage_plan']['source_episode_id']
            for p in plan['parallel_environments']] == [8180,8188]
    assert [p['eval_spec']['evaluation_data']['source_episode_id']
            for p in plan['parallel_environments']] == [8180,8188]
    assert plan['stage_plan']['source_episode_id'] is None
    assert plan['stage_plan']['source_episode_ids'] == [8180,8188]
    assert plan['evaluation_data']['source_episode_ids'] == [8180,8188]
    assert [u['source_episode_id'] for u in plan['stage_plan']['units']] == [8180,8188]
    request['instances'] = [0,1]
    with pytest.raises(ValueError, match='no physical certificate'):
        manager.prepare(request)


@pytest.mark.parametrize('state,code', [('complete', 0), ('paused', 130), ('failed', 1)])
def test_native_worker_finishes_while_http_is_restarting(tmp_path, state, code):
    from view_results import DetachedEvaluation
    (tmp_path / 'runner.json').write_text(json.dumps(dict(state=state)))
    process = DetachedEvaluation(dict(pid=0, output=str(tmp_path), kind='b1k2026_websocket'))
    assert process.poll() == code


@pytest.mark.parametrize('state', ['paused', 'failed'])
def test_terminal_native_records_restore_without_in_memory_snapshot(native, state):
    from view_results import restore_evaluation_jobs
    manager, request = native
    output = archive(manager, manager.prepare(request)['plan'])
    (output/'runner.json').write_text(json.dumps(dict(state=state, evaluator_argv=['fixture'])))
    restored = LaunchManager(manager.root, log_root=manager.log_root)
    restore_evaluation_jobs(restored, [])
    rows = restored.snapshot()
    assert len(rows) == 1
    assert rows[0]['state'] == state
    assert rows[0]['management']['append']


def test_running_native_record_restores_from_live_process_without_snapshot(native):
    import subprocess
    from view_results import restore_evaluation_jobs
    manager, request = native
    output = archive(manager, manager.prepare(request)['plan'])
    (output/'runner.json').write_text(json.dumps(dict(state='starting')))
    (manager.log_root/'fixture-job.log').touch()
    script = manager.root/'evaluation/scripts/run_v12_b1k2026.py'
    script.parent.mkdir(parents=True,exist_ok=True)
    script.write_text('import time; time.sleep(30)\n')
    with subprocess.Popen([sys.executable,'-u',str(script),'--output',str(output)]) as process:
        try:
            restored=LaunchManager(manager.root,log_root=manager.log_root)
            restore_evaluation_jobs(restored,[])
            rows=restored.snapshot()
            assert len(rows)==1
            assert rows[0]['id']=='fixture-job' and rows[0]['state']=='running'
            assert rows[0]['pid']==process.pid
            restore_evaluation_jobs(restored,[])
            assert len(restored.snapshot())==1
        finally:
            process.terminate()


def test_parallel_pause_signals_each_environment_and_records_paused(tmp_path, monkeypatch):
    import signal
    from benchmarks.b1k2026.evaluation import runner
    handler = {}
    monkeypatch.setattr(runner.signal, 'signal', lambda signum, callback: handler.update(pause=callback))
    processes = []
    class Process:
        def __init__(self, *args, **kwargs):
            self.pid = len(processes) + 100; self.signals = []; processes.append(self)
        def poll(self):
            return None
        def send_signal(self, signum):
            self.signals.append(signum)
        def wait(self):
            if not self.signals:
                handler['pause'](signal.SIGINT, None)
            return 130
    monkeypatch.setattr(runner.subprocess, 'Popen', Process)
    specs = [dict(output=str(tmp_path/f'env{i:02}'), instance=i, serve_spec={}, eval_spec={}) for i in (1, 2)]
    monkeypatch.setattr(sys, 'argv', ['runner', '--parallel-specs', json.dumps(specs), '--output', str(tmp_path)])
    assert runner.main() == 130
    assert [p.signals for p in processes] == [[signal.SIGINT], [signal.SIGINT]]
    assert json.loads((tmp_path/'runner.json').read_text())['state'] == 'paused'
