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


def reopen_attempt(output, attempt):
    plan = json.loads((output / 'job.json').read_text())
    record = output / 'evaluation.json'
    record.write_text(json.dumps(dict(schema='b1k2026-evaluation-v1',
        workbench_job_id='fixture-job', state='starting', attempt=attempt,
        task_id=0 if plan['task_id'] == 'turning_on_radio' else 40,
        checkpoint_sha256=plan['checkpoint_sha256'], metrics=[], native_episode_keys=[])))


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


def test_resume_partial_json_does_not_consume_native_episode_budget(native):
    manager, request = native
    request = dict(request, rollouts=1)
    plan = manager.prepare(request)['plan']
    output = archive(manager, plan)
    (output / 'json/radio_3_0.json').unlink()
    (output / 'json/episode.partial.json').write_text('{}')

    resumed = manager.prepare(dict(
        benchmark='b1k2026', resume_from=str(output.relative_to(manager.root))))['plan']

    assert resumed['recorded_episodes'] == 0
    assert resumed['rollouts'] == 1
    assert resumed['evaluator']['seed'] == request['seed']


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
    reopen_attempt(output, 2)
    manager.snapshot()
    target = str(output.relative_to(manager.root))
    preview = manager.delete(dict(run=target, preview=True))
    (output / 'json/radio_3_0.json').write_text(json.dumps(dict(instance_id=3, success=True)))
    reopen_attempt(output, 3)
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
    reopen_attempt(output, 2)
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


def _paired_task40_endpoint(native):
    from test_v12_workbench_route import _training_checkpoint

    manager, request = native
    checkpoint = manager.root / 'Output/B1k2026/v0/v00/train001/step000004/checkpoint'
    checkpoint.mkdir(parents=True)
    identity = _training_checkpoint(checkpoint)
    (checkpoint.parent.parent / 'job.json').write_text(json.dumps(dict(
        run_id=identity['run_id'],
        data_manifest_sha256=identity['data_manifest_sha256'],
        request={},
    )))
    request.update(
        task='make_microwave_popcorn', model_role='self_trained',
        engineering_only=True, checkpoint=str(checkpoint),
        checkpoint_sha256=identity['checkpoint_sha256'],
        instance=0, rollouts=5, gpu_index=0, policy_port=8040, seed=762301,
    )
    spec = manager._v12_prepare(request, policy_only=True)
    observed = dict(spec, serve_spec=spec, state='ready', pid=0,
                    start_ticks='fixture')
    manager.policy_resolver = lambda *args: observed
    return manager, request, spec


def _write_paired_terminal(output, mapping, env, instance, rollout_id, *,
                           success=False, valid=True, filename_instance=None,
                           terminal_seed=None):
    folder = output / env
    result_dir = folder / 'json'
    result_dir.mkdir(parents=True, exist_ok=True)
    filename_instance = instance if filename_instance is None else filename_instance
    result = dict(instance_id=instance, rollout_id=rollout_id, steps=5, success=success,
                  valid=valid)
    if terminal_seed is not None:
        result['seed'] = terminal_seed
    path = result_dir / f'make_microwave_popcorn_{filename_instance}_{rollout_id}.json'
    path.write_text(json.dumps(result))
    receipt = folder / 'initial-scene-checks.jsonl'
    with receipt.open('a') as stream:
        stream.write(json.dumps(dict(event='rollout', rollout_id=rollout_id,
            instance_ids=[instance], seed=mapping[str(instance)])) + '\n')
    return path


def _paired_resume_fixture(native, *, per_environment=True):
    manager, request, spec = _paired_task40_endpoint(native)
    mapping = {str(instance): 762000 + instance for instance in range(301, 311)}
    endpoints = [dict(host=spec['host'], port=spec['port'])] * 2
    frozen = dict(request, use_existing_policy=True, native_diagnostics=False,
        policy_endpoints=endpoints, environment_gpus=[0, 0], instances=[0, 1],
        paired_instance_seeds=mapping)
    if per_environment:
        frozen['environment_rollouts'] = [5, 5]
    plan = manager.prepare(frozen)['plan']
    output = archive(manager, plan)
    (output / 'json/radio_3_0.json').unlink()
    return manager, mapping, output


def test_paired_resume_keeps_frozen_per_environment_budget_and_runs_missing_scene_chain(native):
    manager, mapping, output = _paired_resume_fixture(native)
    for env, instances in (('env01', (301, 303, 307, 309)), ('env02', (302, 304))):
        for instance in instances:
            rollout_id = (instance - 301) // 2
            _write_paired_terminal(output, mapping, env, instance, rollout_id,
                                   success=False, valid=True)
    # A tempting but unpublished temp file must not mark scene 305 complete.
    temp = output / 'env01/json/make_microwave_popcorn_305_4.tmp.json'
    temp.write_text(json.dumps(dict(instance_id=305, rollout_id=4, steps=5,
                                    success=True, valid=True)))

    resumed = manager.prepare(dict(
        benchmark='b1k2026', resume_from=str(output.relative_to(manager.root))))['plan']
    children = resumed['parallel_environments']
    assert resumed['paired_resume_instances'] == [305, 306, 308, 310]
    assert [child['eval_spec']['paired_resume_instances'] for child in children] == [
        [305], [306, 308, 310]]
    assert [child['eval_spec']['num_rollouts'] for child in children] == [1, 3]

    from benchmarks.b1k2026.evaluation.evaluator import configure_recording
    from benchmarks.b1k2026.evaluation.evaluator import parse_wrapper_args
    from benchmarks.b1k2026.evaluation.runner import paired_seed_argv

    seen = []
    seeds = []
    def evaluator_type():
        class Evaluator:
            def __init__(self):
                self._workbench_performance = None
            def run(self, instances, **kwargs):
                seen.append((list(instances), kwargs['rollout_id']))
                return instances
            def _write_video(self, state):
                pass
            def load_batch(self, *args, **kwargs):
                pass
        return Evaluator

    for child in children:
        Evaluator = evaluator_type()
        evaluate = child['eval_spec']
        wrapper_argv = ['--b1k2026-seed', str(evaluate['seed']), *paired_seed_argv(evaluate)]
        args, _ = parse_wrapper_args(wrapper_argv)
        configure_recording(Evaluator, steps_per_frame=24, seed=evaluate['seed'],
            seed_stride=evaluate['seed_stride'], seed_everything=seeds.append,
            output=None, public_task40_ids=tuple(range(301, 311)),
            paired_instance_seeds=args.b1k2026_paired_instance_seeds,
            paired_resume_instances=args.b1k2026_paired_resume_instances)
        evaluator = Evaluator()
        for rollout_id in range(evaluate['num_rollouts']):
            evaluator.run([301 + child['instance']], rollout_id=rollout_id)
    assert [instance for instances, _ in seen for instance in instances] == [305, 306, 308, 310]
    assert seeds == [mapping[str(instance)] for instance in (305, 306, 308, 310)]


def test_paired_terminal_reader_requires_published_identity_success_and_seed(native):
    from benchmarks.b1k2026.evaluation.workbench import paired_terminal_records
    from benchmarks.b1k2026.evaluation.full_scene_protocol import paired_terminal_progress

    manager, mapping, output = _paired_resume_fixture(native, per_environment=False)
    _write_paired_terminal(output, mapping, 'env01', 301, 0, success=False, valid=False)
    only_instance = output / 'env01/json/make_microwave_popcorn_302_1.json'
    only_instance.write_text(json.dumps(dict(instance_id=302)))
    temp = output / 'env02/json/make_microwave_popcorn_303_2.tmp.json'
    temp.parent.mkdir(parents=True, exist_ok=True)
    temp.write_text(json.dumps(dict(instance_id=303, rollout_id=2, steps=5,
                                    success=True, valid=True)))
    empty = output / 'env02/json/make_microwave_popcorn_304_3.json'
    empty.write_text('')
    partial = output / 'env02/json/make_microwave_popcorn_305_4.json'
    partial.write_text('{"instance_id":305,')

    records = paired_terminal_records(output, mapping)
    progress = paired_terminal_progress(records, mapping)
    assert progress['completed_instances'] == (301,)
    assert progress['missing_instances'] == tuple(range(302, 311))
    assert progress['invalid_episodes'] == 1
    assert progress['successful_episodes'] == 0


def test_paired_terminal_reader_rejects_filename_environment_and_seed_conflicts(native):
    from benchmarks.b1k2026.evaluation.workbench import paired_terminal_records
    from benchmarks.b1k2026.evaluation.full_scene_protocol import paired_terminal_progress

    manager, mapping, output = _paired_resume_fixture(native, per_environment=False)
    mismatch = _write_paired_terminal(output, mapping, 'env01', 301, 0,
                                     filename_instance=302, success=True)
    with pytest.raises(ValueError, match='filename|identity'):
        paired_terminal_records(output, mapping)
    mismatch.unlink()
    (output / 'env01/initial-scene-checks.jsonl').unlink()
    _write_paired_terminal(output, mapping, 'env01', 301, 0, success=False,
                           terminal_seed=mapping['301'] + 1)
    with pytest.raises(ValueError, match='seed|receipt'):
        paired_terminal_records(output, mapping)

    (output / 'env01/json/make_microwave_popcorn_301_0.json').unlink()
    (output / 'env01/initial-scene-checks.jsonl').unlink()
    _write_paired_terminal(output, mapping, 'env01', 301, 0, success=False)
    _write_paired_terminal(output, mapping, 'env02', 301, 0, success=True)
    records = paired_terminal_records(output, mapping)
    with pytest.raises(ValueError, match='duplicate'):
        paired_terminal_progress(records, mapping)


def test_paired_terminal_reader_rejects_scene_in_wrong_frozen_environment(native):
    from benchmarks.b1k2026.evaluation.workbench import paired_terminal_records

    manager, mapping, output = _paired_resume_fixture(native, per_environment=False)
    _write_paired_terminal(output, mapping, 'env02', 301, 0, success=False)
    with pytest.raises(ValueError, match='environment'):
        paired_terminal_records(output, mapping, environment_count=2)


def test_paired_resume_does_not_count_instance_only_files_as_terminals(native):
    from benchmarks.b1k2026.evaluation.workbench import paired_terminal_records
    from benchmarks.b1k2026.evaluation.full_scene_protocol import paired_terminal_progress

    _, mapping, output = _paired_resume_fixture(native, per_environment=False)
    for env, instances in (('env01', range(301, 311, 2)), ('env02', range(302, 311, 2))):
        result_dir = output / env / 'json'
        result_dir.mkdir(parents=True, exist_ok=True)
        for instance in instances:
            (result_dir / f'make_microwave_popcorn_{instance}.json').write_text(
                json.dumps(dict(instance_id=instance)))

    progress = paired_terminal_progress(paired_terminal_records(output, mapping), mapping)
    assert progress['completed_instances'] == ()
    assert progress['missing_instances'] == tuple(range(301, 311))

    (output / 'env01/json/make_microwave_popcorn_301.json').write_text(json.dumps(
        dict(instance_id=301, success=False, workbench=dict(valid=True))))
    progress = paired_terminal_progress(paired_terminal_records(output, mapping), mapping)
    assert progress['completed_instances'] == (301,)
    assert progress['missing_instances'] == tuple(range(302, 311))
    assert progress['valid_episodes'] == 1
    assert progress['failed_episodes'] == 1


def test_paired_resume_runs_only_missing_scenes_and_preserves_seed_table(native):
    manager, request, spec = _paired_task40_endpoint(native)
    mapping = {str(instance): 762000 + instance for instance in range(301, 311)}
    endpoints = [dict(host=spec['host'], port=spec['port'])] * 2
    plan = manager.prepare(dict(
        request, use_existing_policy=True, native_diagnostics=False,
        policy_endpoints=endpoints, environment_gpus=[0, 0],
        instances=[0, 1], paired_instance_seeds=mapping,
    ))['plan']
    output = archive(manager, plan)
    for path in (output / 'json').glob('*.json'):
        path.unlink()
    for env, instances in (('env01', (301, 303, 305)), ('env02', (302, 304, 306))):
        folder = output / env / 'json'
        folder.mkdir(parents=True, exist_ok=True)
        for path in folder.glob('*.json'):
            path.unlink()
        for instance in instances[:2]:
            (folder / f'make_microwave_popcorn_{instance}_{instance - 301}.json').write_text(
                json.dumps(dict(instance_id=instance, success=False)))

    resumed = manager.prepare(dict(
        benchmark='b1k2026', resume_from=str(output.relative_to(manager.root)),
    ))['plan']
    assert resumed['additional_episodes'] == 6
    assert resumed['recorded_episodes'] == 4
    assert resumed['requested_episodes'] == 10
    assert resumed['valid_episodes'] == 0
    assert resumed['invalid_episodes'] == 0
    assert resumed['validity_unknown_episodes'] == 4
    assert resumed['q_unknown_episodes'] == 0
    assert resumed['failed_episodes'] == 4
    assert resumed['rollouts'] == 10
    assert resumed['seed'] == 762301
    assert resumed['seed_cursor'] == 10
    assert resumed['evaluator']['paired_instance_seeds'] == mapping
    assert resumed['paired_resume_instances'] == [305, 306, 307, 308, 309, 310]
    assert resumed['resume_history'][-1]['remaining_instances'] == [305, 306, 307, 308, 309, 310]
    children = resumed['parallel_environments']
    assert [child['eval_spec']['paired_resume_instances'] for child in children] == [
        [305, 307, 309], [306, 308, 310]]
    assert [child['eval_spec']['num_rollouts'] for child in children] == [3, 3]
    assert [child['eval_spec']['paired_instance_seeds'] for child in children] == [mapping, mapping]
    assert [child['eval_spec']['seed'] for child in children] == [762301, 762302]
    for child, quota in zip(children, (3, 3)):
        argv = child['eval_spec']['argv']
        assert argv[argv.index('--num-rollouts') + 1] == str(quota)
        assert argv[argv.index('--num-envs') + 1] == '1'
        assert argv[argv.index('--output-dir') + 1] == child['output']
    assert resumed['output'] == str(output)
    assert resumed['additional_episodes'] == 6
    repeated = manager.prepare(dict(
        benchmark='b1k2026', resume_from=str(output.relative_to(manager.root))))['plan']
    assert [child['output'] for child in repeated['parallel_environments']] == [
        child['output'] for child in children]
    assert [child['eval_spec']['paired_resume_instances'] for child in repeated['parallel_environments']] == [
        [305, 307, 309], [306, 308, 310]]


def test_paired_resume_rejects_explicit_episode_count_and_completed_batch(native):
    manager, request, spec = _paired_task40_endpoint(native)
    mapping = {str(instance): 762000 + instance for instance in range(301, 311)}
    endpoints = [dict(host=spec['host'], port=spec['port'])] * 2
    plan = manager.prepare(dict(
        request, use_existing_policy=True, native_diagnostics=False,
        policy_endpoints=endpoints, environment_gpus=[0, 0],
        instances=[0, 1], paired_instance_seeds=mapping,
    ))['plan']
    output = archive(manager, plan)
    for path in (output / 'json').glob('*.json'):
        path.unlink()
    for env, instances in (('env01', (301, 303, 305, 307, 309)),
                           ('env02', (302, 304, 306, 308, 310))):
        folder = output / env / 'json'
        folder.mkdir(parents=True, exist_ok=True)
        for path in folder.glob('*.json'):
            path.unlink()
        for instance in instances:
            (folder / f'make_microwave_popcorn_{instance}.json').write_text(
                json.dumps(dict(instance_id=instance, success=False)))

    with pytest.raises(ValueError, match='全部|完成|剩余'):
        manager.prepare(dict(
            benchmark='b1k2026', resume_from=str(output.relative_to(manager.root)),
        ))

    (output / 'env02/json/make_microwave_popcorn_310.json').unlink()
    with pytest.raises(ValueError, match='additional_episodes|追加'):
        manager.prepare(dict(
            benchmark='b1k2026', resume_from=str(output.relative_to(manager.root)),
            additional_episodes=1,
        ))


def test_paired_evaluation_status_exposes_missing_scene_resume_without_append_budget(native):
    manager, request, spec = _paired_task40_endpoint(native)
    mapping = {str(instance): 762000 + instance for instance in range(301, 311)}
    endpoints = [dict(host=spec['host'], port=spec['port'])] * 2
    plan = manager.prepare(dict(
        request, use_existing_policy=True, native_diagnostics=False,
        policy_endpoints=endpoints, environment_gpus=[0, 0],
        instances=[0, 1], paired_instance_seeds=mapping,
    ))['plan']
    output = archive(manager, plan)
    for path in (output / 'json').glob('*.json'):
        path.unlink()
    for env, instance, ordinal in (('env01', 301, 0), ('env01', 303, 1),
                                   ('env02', 302, 0), ('env02', 304, 1)):
        folder = output / env / 'json'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'make_microwave_popcorn_{instance}_{ordinal}.json').write_text(
            json.dumps(dict(instance_id=instance, success=False)))
    (output / 'env01/progress').mkdir(parents=True, exist_ok=True)
    (output / 'env02/videos').mkdir(parents=True, exist_ok=True)
    (output / 'env01/progress/305_2.jsonl').write_text('{}\n')
    (output / 'env02/videos/make_microwave_popcorn_306_2.mp4').write_bytes(b'partial')

    status = manager.snapshot()[0]
    assert status['paired_instance_evaluation'] is True
    assert len(status['native_metrics']) == 4
    assert status['management']['append'] is True
    catalog = manager.snapshot_native(catalog=True)[0]
    assert catalog['paired_instance_evaluation'] is True
    assert catalog['recorded_episodes'] == 4
    assert catalog['management']['append'] is True


def test_paired_resume_status_merges_all_terminal_scenes(native):
    manager, request, spec = _paired_task40_endpoint(native)
    mapping = {str(instance): 762000 + instance for instance in range(301, 311)}
    endpoints = [dict(host=spec['host'], port=spec['port'])] * 2
    plan = manager.prepare(dict(
        request, use_existing_policy=True, native_diagnostics=False,
        policy_endpoints=endpoints, environment_gpus=[0, 0],
        instances=[0, 1], paired_instance_seeds=mapping,
    ))['plan']
    output = archive(manager, plan)
    next((output / 'json').glob('*.json')).unlink()
    (output / 'json').rmdir()
    for env, instances in (('env01', (301, 303, 305, 307, 309)),
                           ('env02', (302, 304, 306, 308, 310))):
        folder = output / env / 'json'
        folder.mkdir(parents=True, exist_ok=True)
        for instance in instances:
            (folder / f'make_microwave_popcorn_{instance}.json').write_text(
                json.dumps(dict(instance_id=instance, success=False)))

    status = manager.snapshot()[0]
    assert len(status['native_metrics']) == 10
    catalog = manager.snapshot_native(catalog=True)[0]
    assert catalog['recorded_episodes'] == 10
    assert catalog['completed_episodes'] == 10


def test_paired_resume_keeps_original_environment_scene_partition(native):
    manager, request, spec = _paired_task40_endpoint(native)
    mapping = {str(instance): 762000 + instance for instance in range(301, 311)}
    endpoints = [dict(host=spec['host'], port=spec['port'])] * 2
    plan = manager.prepare(dict(
        request, use_existing_policy=True, native_diagnostics=False,
        policy_endpoints=endpoints, environment_gpus=[0, 0],
        instances=[0, 1], paired_instance_seeds=mapping,
    ))['plan']
    output = archive(manager, plan)
    (output / 'json/radio_3_0.json').unlink()
    for env, instances in (('env01', (303, 305, 307, 309)),
                           ('env02', (302, 308, 310))):
        folder = output / env / 'json'
        folder.mkdir(parents=True, exist_ok=True)
        for instance in instances:
            (folder / f'make_microwave_popcorn_{instance}.json').write_text(
                json.dumps(dict(instance_id=instance, success=False, valid=True)))

    resumed = manager.prepare(dict(
        benchmark='b1k2026', resume_from=str(output.relative_to(manager.root))))['plan']
    children = resumed['parallel_environments']
    assert [child['eval_spec']['paired_resume_instances'] for child in children] == [[301], [304, 306]]
    assert [child['eval_spec']['num_rollouts'] for child in children] == [1, 2]


def test_single_environment_pair_cannot_freeze_a_partial_scene_budget(native):
    manager, request, _ = _paired_task40_endpoint(native)
    mapping = {str(instance): 762000 + instance for instance in range(301, 311)}
    with pytest.raises(ValueError, match='all ten|ten frozen|十个'):
        manager.prepare(dict(request, use_existing_policy=True, native_diagnostics=False,
                            paired_instance_seeds=mapping))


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
