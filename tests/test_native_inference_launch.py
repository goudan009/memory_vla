"""Shared inference lifecycle and native evaluator ownership; no GPU processes."""
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import socket
import threading
from types import SimpleNamespace
from urllib.request import Request, urlopen

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation/scripts'))
from groot_web_launch import LaunchManager
import native_inference_launch as native
import run_v12_b1k2026 as runner
from benchmarks.b1k2026.inference.remote_workbench import RemoteNativeInferenceManager
from v1_2_groot_baseline import contracts
from test_v12_baseline_contract import checkpoint


@pytest.fixture
def setup(tmp_path, monkeypatch):
    ck = tmp_path / 'radio'
    checkpoint(ck)
    python = tmp_path / 'python'
    python.touch()
    config = dict(python=python, upstream=tmp_path, checkpoint=ck,
        checkpoint_sha256=contracts.checkpoint_digest(ck), behavior_python=python, behavior_root=tmp_path)
    monkeypatch.setattr(contracts, 'inspect_upstream', lambda p: dict(root=str(p), revision=contracts.FORK_REVISION))
    launch = LaunchManager(tmp_path)
    monkeypatch.setattr(launch, '_v12_config', lambda: config)
    monkeypatch.setattr(launch, '_v12_paths_ready', lambda: True)
    request = dict(version='V_0_0', benchmark='b1k2026', protocol=contracts.B1K2026,
        model_role='official', task='turning_on_radio', policy_host='127.0.0.1', policy_port=8033,
        language_mode='official_default', instance=1, attempt=1, gpu_index=1,
        native_diagnostics=False)
    return launch, request


def test_independent_policy_preview_does_not_allocate_an_evaluation(setup):
    launch, request = setup
    spec = launch._v12_prepare(request, policy_only=True)
    assert not launch.evaluation.exists()
    assert spec['protocol'] == contracts.B1K2026
    assert spec['task_name'] == 'turning_on_radio'


@pytest.mark.parametrize('smoke', [False, True])
def test_native_evaluation_writer_preserves_engineering_denominator(setup, monkeypatch, smoke):
    launch, request = setup
    launch.log_root = launch.root / 'cpu-logs'
    prepared = launch.prepare(request)
    plan = prepared['plan']
    if smoke:
        plan.update(stage_protocol='diagnostic-stage-v1', engineering_smoke=True,
                    engineering_only=True, research_denominator_eligible=False)

    def spawn(*args, **kwargs):
        saved = json.loads((Path(plan['output']) / 'evaluation.json').read_text())
        assert saved['engineering_smoke'] is smoke
        assert saved['research_denominator_eligible'] is not smoke
        assert saved['engineering_id'] is None
        assert saved['state'] == 'starting'
        return SimpleNamespace(pid=999999, poll=lambda: 0)

    monkeypatch.setattr('groot_web_launch.subprocess.Popen', spawn)
    monkeypatch.setattr(launch, '_status', lambda job: {'id': job['id']})
    assert launch._start_prepared(prepared, plan, 'metadata-cpu', {'1'}, False) == {'id': 'metadata-cpu'}


@pytest.mark.parametrize('mode', ['all_model', 'steady_waist', 'rate_limited_unload'])
def test_mux_inference_public_prepare_freezes_settings_and_reuses_identity(setup, monkeypatch, mode):
    launch, _ = setup
    manager = native.NativeInferenceManager(launch)
    config = launch._v12_config()
    request = dict(checkpoint=str(config['checkpoint']), gpu_index=1, port=8033,
        source_dir=str(config['upstream']), python_path=str(config['python']),
        task='turning_on_radio', language_mode='official_default')
    monkeypatch.setattr(manager, '_gpus', lambda: [{'index': 1}])
    baseline = manager.prepare(request, check_port=False)
    disabled = manager.prepare(dict(request, action_mux={'enabled': False}), check_port=False)
    assert disabled == baseline
    assert '--action-mux' not in baseline['argv']
    enabled = dict(request, action_mux=dict(enabled=True, mode=mode,
                                           thresholds={'timeout_s': .4}))
    first = manager.prepare(enabled, check_port=False)
    second = manager.prepare(enabled, check_port=False)
    assert first == second
    spec = first['serve_spec']
    assert spec['action_mux']['mode'] == mode
    assert spec['action_mux']['thresholds']['timeout_s'] == .4
    assert Path(spec['action_mux']['output']).is_absolute()
    assert not Path(spec['action_mux']['output']).exists()
    assert '--action-mux' in first['argv'] and '--action-mux-output' in first['argv']
    assert first['argv'][first['argv'].index('--action-mux-mode') + 1] == mode
    monkeypatch.setattr(native, 'process_ticks', lambda _: 123)
    job = dict(port=8033, pid=42, start_ticks=123, state='ready', serve_spec=spec)
    monkeypatch.setattr(manager, 'snapshot', lambda: {'jobs': [job]})
    assert manager._reusable_service(second)['reused'] is True


@pytest.mark.parametrize('value', [True, {}, {'enabled': 'yes'},
    {'enabled': False, 'mode': 'all_model'}, {'enabled': True},
    {'enabled': True, 'mode': 'unknown'},
    {'enabled': True, 'mode': 'all_model', 'thresholds': {'timeout_s': 1.}},
    {'enabled': True, 'mode': 'all_model', 'thresholds': {'unknown': 1.}}])
def test_mux_formal_config_rejects_ambiguous_or_invalid_settings(value):
    from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
    with pytest.raises(ValueError):
        normalize_action_mux_config(value)


def test_scheduled_perturbation_roundtrips_workbench_mcp_and_native_command(setup):
    from benchmarks.b1k2026.inference.workbench import (
        action_mux_settings_from_service, normalize_action_mux_config)
    from workbench.mcp.job_control import _request_config
    from benchmarks.b1k2026.inference.server import validate_action_mux_settings
    from benchmarks.b1k2026.inference.workbench import action_mux_service_spec
    from benchmarks.b1k2026.evaluation.runner import policy_command
    delta = [0.0] * 23
    delta[7] = 0.01
    schedule = dict(kind='delta_action', start_tick=3, duration_ticks=2,
                    delta_action=delta)
    settings = normalize_action_mux_config(dict(enabled=True, mode='scheduled_perturbation',
        thresholds=dict(engineering_only=True, scheduled_perturbation=schedule)))
    launch, request = setup
    service = action_mux_service_spec(launch._v12_prepare(request, policy_only=True),
                                      settings, launch.root)
    assert action_mux_settings_from_service(service) == settings
    command = policy_command(service)
    encoded = json.loads(command[command.index('--action-mux-thresholds') + 1])
    assert encoded['scheduled_perturbation'] == schedule and encoded['engineering_only'] is True
    assert validate_action_mux_settings('scheduled_perturbation', encoded) == {
        key: value for key, value in settings.items() if key != 'enabled'}
    mcp = _request_config('inference', dict(gpu_index=1, port=8033, action_mux=settings))
    assert mcp['action_mux'] == settings
    with pytest.raises(ValueError, match='self-trained engineering'):
        native.NativeInferenceManager(launch).prepare(dict(
            checkpoint=str(launch._v12_config()['checkpoint']), gpu_index=1, port=8033,
            source_dir=str(launch._v12_config()['upstream']),
            python_path=str(launch._v12_config()['python']), task='turning_on_radio',
            language_mode='official_default', action_mux=settings), check_port=False)
    with pytest.raises(ValueError, match='engineering_only'):
        normalize_action_mux_config(dict(enabled=True, mode='scheduled_perturbation',
            thresholds=dict(scheduled_perturbation=schedule)))


@pytest.mark.parametrize('engineering_only', [None, False])
def test_scheduled_perturbation_evaluation_requires_top_level_engineering_flag(setup, engineering_only):
    from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
    launch, request = setup
    delta = [0.0] * 23
    delta[7] = 0.01
    request['action_mux'] = normalize_action_mux_config(dict(enabled=True,
        mode='scheduled_perturbation', thresholds=dict(engineering_only=True,
        scheduled_perturbation=dict(kind='delta_action', start_tick=0,
                                    duration_ticks=1, delta_action=delta))))
    if engineering_only is not None:
        request['engineering_only'] = engineering_only
    with pytest.raises(ValueError, match='top-level engineering_only=true'):
        launch._v12_prepare(request, policy_only=True)


def test_scheduled_perturbation_engineering_evaluation_is_excluded_from_research_denominator(setup):
    from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
    launch, request = setup
    delta = [0.0] * 23
    delta[7] = 0.01
    request.update(engineering_only=True, action_mux=normalize_action_mux_config(dict(enabled=True,
        mode='scheduled_perturbation', thresholds=dict(engineering_only=True,
        scheduled_perturbation=dict(kind='delta_action', start_tick=0,
                                    duration_ticks=1, delta_action=delta)))))
    prepared = launch._v12_prepare(request)
    assert prepared['plan']['engineering_only'] is True
    assert prepared['plan']['research_denominator_eligible'] is False


@pytest.mark.parametrize('change', [{'output': ''}, {'output': 'relative'},
    {'execution_steps': 2}, {'session_isolation': None}])
def test_mux_policy_entry_rejects_missing_output_or_cached_nonisolated_execution(setup, change):
    from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
    launch, request = setup
    spec = launch._v12_prepare(request, policy_only=True)
    settings = normalize_action_mux_config({'enabled': True, 'mode': 'all_model'})
    spec['action_mux'] = dict(mode=settings['mode'], thresholds=settings['thresholds'],
                              output=str(launch.root / 'server-output'))
    for key, value in change.items():
        (spec['action_mux'] if key == 'output' else spec)[key] = value
    with pytest.raises(ValueError, match='Action Mux'):
        runner.policy_command(spec)


@pytest.mark.parametrize('mode', ['all_model', 'steady_waist', 'rate_limited_unload'])
def test_mux_evaluation_public_prepare_requires_matching_service_and_freezes_plan(setup, mode):
    from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
    launch, request = setup
    settings = normalize_action_mux_config(dict(enabled=True, mode=mode))
    spec = launch._v12_prepare(request, policy_only=True)
    spec['action_mux'] = dict(mode=mode, thresholds=settings['thresholds'],
                              output=str(launch.root / 'mux-server'))
    observed = dict(spec, serve_spec=spec, state='ready', pid=os.getpid(),
                    start_ticks=native.process_ticks(os.getpid()))
    launch.policy_resolver = lambda host, port: observed
    enabled = dict(request, use_existing_policy=True, action_mux=settings)
    plan = launch.prepare(enabled)['plan']
    assert plan['action_mux'] == settings
    assert plan['evaluator']['action_mux'] == settings
    assert plan['request']['action_mux'] == settings
    assert plan['policy_identity']['action_mux']['mode'] == mode
    assert plan['record_video'] is True
    with pytest.raises(ValueError, match='Action Mux'):
        launch.prepare(dict(enabled, action_mux=dict(enabled=True, mode='unknown')))
    with pytest.raises(ValueError, match='Action Mux'):
        launch.prepare(dict(enabled, action_mux={'enabled': False}))
    with pytest.raises(ValueError, match='Action Mux'):
        launch.prepare(dict(enabled, instances=[1, 2]))


def test_mux_pipeline_public_inference_entry_passes_normalized_evaluation_config(setup):
    from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
    launch, _ = setup
    manager = native.NativeInferenceManager(launch)
    calls = []
    manager.start = lambda request, **kwargs: calls.append((request, kwargs)) or 'ready'
    settings = normalize_action_mux_config({'enabled': True, 'mode': 'steady_waist'})
    evaluation = {'action_mux': settings}
    assert manager.start_for_evaluation({'request': {'port': 8033}, 'evaluation': evaluation}) == 'ready'
    assert calls == [({'port': 8033, 'action_mux': settings}, {'evaluation': evaluation})]
    with pytest.raises(ValueError, match='Action Mux'):
        manager.start_for_evaluation({'request': {'action_mux': {'enabled': True, 'mode': 'all_model'}},
                                      'evaluation': evaluation})
    assert len(calls) == 1


def test_mux_evaluation_owned_service_uses_the_same_formal_settings(setup):
    from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
    launch, request = setup
    settings = normalize_action_mux_config({'enabled': True, 'mode': 'all_model'})
    plan = launch.prepare(dict(request, action_mux=settings))['plan']
    assert plan['action_mux'] == plan['evaluator']['action_mux'] == settings
    service = plan['policy_identity']
    assert service['action_mux']['mode'] == settings['mode']
    assert Path(service['action_mux']['output']).is_absolute()
    assert '--action-mux' in runner.policy_command(service)


@pytest.mark.parametrize('parallel', [False, True])
def test_mux_stage_formal_prepare_preserves_protocol_and_binds_extra_sources(setup, monkeypatch, parallel):
    from test_v12_workbench_route import _training_checkpoint
    from benchmarks.b1k2026.stages.registry import StageRegistry
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.evaluation.stage_native import ACTION_MUX_SOURCES
    from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
    import benchmarks.b1k2026.evaluation.stage_bundle as bundles
    import benchmarks.b1k2026.data.manifest as manifest

    launch, request = setup
    checkpoint_path = launch.root / 'Output/B1k2026/v0/v00/train001/step000004/checkpoint'
    checkpoint_path.mkdir(parents=True)
    identity = _training_checkpoint(checkpoint_path)
    (checkpoint_path.parent.parent / 'job.json').write_text(json.dumps(dict(
        run_id=identity['run_id'], data_manifest_sha256=identity['data_manifest_sha256'], request={})))
    payload = dict(schema_version=1, task_id=40, dataset_revision='fixture',
        annotation_revision='fixture', task_prompt=identity['task_prompts']['40'],
        stages=[dict(stage_id='grasp', label='grasp')],
        episodes=[dict(source_episode_id=8180, split='validation', length=20,
            occurrences=[dict(stage_id='grasp', occurrence_id='grasp', start=0, end=20)])])
    registry = StageRegistry(payload)
    catalog = launch.root / 'catalog'
    catalog.mkdir()
    (catalog / 'task040.json').write_text(json.dumps(payload))
    monkeypatch.setenv('B1K2026_STAGE_REGISTRY_ROOT', str(catalog))
    monkeypatch.setattr(bundles, 'selected_bundle', lambda *a, **kw: {})
    monkeypatch.setattr(launch, '_stage_gpu_preflight', lambda *a: dict(free_mb=35000))
    monkeypatch.setattr(manifest, 'digest', lambda path: digest(path) if Path(path).is_file() else 'b' * 64)
    request.update(task='make_microwave_popcorn', model_role='self_trained', engineering_only=True,
        checkpoint=str(checkpoint_path), checkpoint_sha256=identity['checkpoint_sha256'],
        instance=0, rollouts=1, language_mode=identity['language_mode'], notes='stage mux CPU contract')
    spec = launch._v12_prepare(request, policy_only=True)
    settings = normalize_action_mux_config({'enabled': True, 'mode': 'steady_waist'})
    spec['action_mux'] = dict(mode=settings['mode'], thresholds=settings['thresholds'],
                              output=str(launch.root / 'server-output'))
    service = dict(spec, serve_spec=spec, pid=os.getpid(),
                   start_ticks=native.process_ticks(os.getpid()), state='ready')
    launch.policy_resolver = lambda *a: service

    def certified(*args, **kwargs):
        return dict(protocol='diagnostic-stage-v1', scene_protocol='native-scene',
            source_episode_id=8180, bundle_sha256='a' * 64, bundle_job='fixture',
            source_sha256={name: 'a' * 64 for name in bundles.EXECUTION_SOURCES},
            units=[dict(unit_id=kwargs.get('environment_id') or 'fixture', state_ref='snapshot', video_ref='videos/fixture.mp4')])

    monkeypatch.setattr(bundles, 'diagnostic_plan', certified)
    request.update(use_existing_policy=True, action_mux=settings,
        stage_selection=dict(stage_ids=['grasp'], execution='independent', language='task',
                             registry_sha256=registry.sha256))
    if parallel:
        request.update(gpu_index=0, instances=[0]*4, environment_gpus=[0,0,1,1],
                       policy_endpoints=[{'host': request['policy_host'], 'port': request['policy_port']}]*4)
    prepared = launch.prepare(request)
    plan = prepared['plan']
    stage = plan['stage_plan']
    assert plan['engineering_smoke'] is True
    assert plan['research_denominator_eligible'] is False
    assert stage['protocol'] == 'diagnostic-stage-v1'
    assert stage['action_mux'] == plan['action_mux'] == plan['evaluator']['action_mux'] == settings
    assert set(stage['source_sha256']) == set(bundles.EXECUTION_SOURCES + ACTION_MUX_SOURCES)
    assert all(stage['source_sha256'][name] == 'a' * 64 for name in bundles.EXECUTION_SOURCES)
    assert all(stage['source_sha256'][name] == 'b' * 64 for name in ACTION_MUX_SOURCES)
    if parallel:
        assert plan['rollouts'] == 4
        for slot, child in enumerate(plan['parallel_environments']):
            stage = child['eval_spec']['stage_plan']
            assert stage['action_mux'] == settings
            assert all(stage['source_sha256'][name] == 'b' * 64 for name in ACTION_MUX_SOURCES)
            assert stage == plan['stage_plan']['environments'][slot]['plan']
            assert child['eval_spec']['action_mux'] == settings
        assert len({unit['unit_id'] for unit in plan['stage_plan']['units']}) == 4
        assert len({unit['video_ref'] for unit in plan['stage_plan']['units']}) == 4
        return
    monkeypatch.setattr(sys, 'argv', prepared['argv'][2:])
    monkeypatch.setattr(runner, '_prepare_isolated_isaac_apps', lambda *a: None)
    monkeypatch.setattr(runner, '_health', lambda *a: None)
    import benchmarks.b1k2026.evaluation.stage_artifacts as artifacts
    monkeypatch.setattr(artifacts, 'read_stage_artifact', lambda *a: {'remaining_units': 0})
    calls = []

    def native_stage(argv, **kwargs):
        calls.append(argv)
        frozen = json.loads((Path(plan['output']) / 'stage-native-spec.json').read_text())
        assert frozen['action_mux'] == settings
        assert frozen['stage_plan']['source_sha256'] == stage['source_sha256']
        assert 'benchmarks.b1k2026.evaluation.stage_native' in argv
        return SimpleNamespace(returncode=0, wait=lambda: 0)

    monkeypatch.setattr(runner.subprocess, 'Popen', native_stage)
    assert runner.main() == 0
    assert len(calls) == 1


@pytest.mark.parametrize('mode', ['steady_waist', 'rate_limited_unload'])
def test_mux_mcp_preview_uses_formal_prepare_and_rejects_service_mode_drift(setup, mode):
    from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
    from workbench.mcp.job_control import JobControl, _request_config
    from workbench.mcp.workbench_client import WorkbenchError
    launch, request = setup
    thresholds = ({'arm_err_threshold_deg': 4., 'arm_release_deg': 2.,
                   'arm_sustain_ticks': 20, 'arm_max_unload_ticks': 10,
                   'arm_cooldown_ticks': 40, 'clear_te_on_return': False,
                   'monitor_only': True} if mode == 'rate_limited_unload' else {})
    settings = normalize_action_mux_config(dict(enabled=True, mode=mode, thresholds=thresholds))
    spec = launch._v12_prepare(request, policy_only=True)
    spec['action_mux'] = dict(mode=settings['mode'], thresholds=settings['thresholds'],
                              output=str(launch.root / 'mux-server'))
    observed = dict(spec, serve_spec=spec, state='ready', pid=os.getpid(),
                    start_ticks=native.process_ticks(os.getpid()))
    launch.policy_resolver = lambda host, port: observed
    control = JobControl(SimpleNamespace())

    async def rows(kind):
        assert kind == 'inference'
        return [observed]

    async def post(kind, operation, config, **kwargs):
        assert kind == 'evaluation' and operation == 'preview'
        return launch.prepare({k: v for k, v in config.items() if k != 'device'})

    control._rows, control._post = rows, post
    enabled = dict(request, use_existing_policy=True, rollouts=1, seed=42, action_mux=settings)
    preview = asyncio.run(control.preview('evaluation', enabled))
    assert preview['native_preview']['plan']['action_mux'] == settings
    for key, value in thresholds.items():
        assert settings['thresholds'][key] == value
    service = preview['native_preview']['plan']['policy_identity']
    command = runner.policy_command(service)
    assert json.loads(command[command.index('--action-mux-thresholds') + 1]) == settings['thresholds']
    assert len(preview['preview_sha256']) == 64
    if mode == 'rate_limited_unload':
        changed = dict(settings, thresholds=dict(settings['thresholds'], monitor_only=False))
        with pytest.raises(WorkbenchError, match='Action Mux'):
            asyncio.run(control.preview('evaluation', dict(enabled, action_mux=changed)))
        from benchmarks.b1k2026.inference.workbench import action_mux_settings_from_service
        old_spec = deepcopy(spec)
        old_spec['action_mux']['thresholds'] = {key: value for key, value in settings['thresholds'].items()
            if not key.startswith('arm_') and key not in ('monitor_only', 'clear_te_on_return')}
        with pytest.raises(ValueError, match='frozen arm settings'):
            action_mux_settings_from_service(old_spec)
    with pytest.raises(WorkbenchError, match='Action Mux'):
        asyncio.run(control.preview('evaluation', dict(enabled,
            action_mux={'enabled': True, 'mode': 'all_model'})))
    inference = _request_config('inference', dict(gpu_index=1, port=8033, action_mux=settings))
    assert inference['action_mux'] == settings
    with pytest.raises(WorkbenchError, match='Action Mux'):
        _request_config('inference', dict(gpu_index=1, port=8033,
            execution_steps=2, action_mux=settings))


@pytest.fixture
def local_full_three(setup, monkeypatch):
    from test_v12_workbench_route import _training_checkpoint
    from workbench.jobs.evaluation_registration import LocalFullThreeEvaluationMixin, _SOURCES
    from workbench.jobs import benchmarks
    from benchmarks.b1k2026.simulation import single_arm_pilot
    from benchmarks.b1k2026.evaluation import auto_evaluation

    class Manager(LocalFullThreeEvaluationMixin, LaunchManager):
        pass

    original, _ = setup
    launch = Manager(original.root)
    monkeypatch.setattr(launch, '_v12_config', original._v12_config)
    monkeypatch.setattr(launch, '_v12_paths_ready', original._v12_paths_ready)
    root = Path(__file__).resolve().parents[1]
    for name in _SOURCES:
        path = launch.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(root / name)
    ck = launch.root / 'Output/B1k2026/v0/v00/train001/step000004/checkpoint'
    ck.mkdir(parents=True)
    identity = _training_checkpoint(ck)
    (ck.parent.parent / 'job.json').write_text(json.dumps(dict(
        run_id=identity['run_id'], data_manifest_sha256=identity['data_manifest_sha256'], request={})))
    endpoint = dict(host='127.0.0.1', port=8033)
    baseline = dict(version='V_0_0', benchmark='b1k2026', protocol=contracts.B1K2026,
        task='make_microwave_popcorn', model_role='self_trained', checkpoint=str(ck),
        checkpoint_sha256=identity['checkpoint_sha256'], engineering_only=True,
        instance=0, gpu_index=1, seed=42, policy_host=endpoint['host'], policy_port=endpoint['port'],
        notes='Fixed paired Task40 throughput', native_diagnostics=False)
    spec = launch._v12_prepare(baseline, policy_only=True)
    launch.policy_resolver = lambda host, port: dict(spec, serve_spec=spec, pid=os.getpid(),
        start_ticks=native.process_ticks(os.getpid()), state='ready')
    device = dict(index=1, name='NVIDIA GeForce RTX 4090', total_mb=48 * 1024, free_mb=46 * 1024)
    monkeypatch.setattr(benchmarks, 'local_gpus', lambda: [device])
    monkeypatch.setattr(single_arm_pilot, 'gpu_available',
        lambda gpu, allow_shared: (device, 'GPU-00000000-0000-0000-0000-000000000001'))
    monkeypatch.setattr(auto_evaluation, 'local_gpus', lambda: [dict(
        device, used_mb=device['total_mb'] - device['free_mb'])])
    request = dict(baseline, local_full_three=True, use_existing_policy=True, rollouts=4,
        instances=[0, 1, 2], environment_rollouts=[4, 3, 3], environment_gpus=[1] * 3,
        policy_endpoints=[endpoint] * 3, paired_instance_seeds={str(i): i + 17 for i in range(301, 311)})
    return launch, request, spec, device


def test_local_full_three_registered_mcp_preview_start_and_pairing(local_full_three, monkeypatch):
    from workbench.experiments.submissions import SubmissionRegister
    from workbench.jobs.evaluation_registration import LOCAL_FULL_THREE_SHA, matching_native_plan, start_evaluation
    from workbench.mcp.job_control import JobControl
    from benchmarks.b1k2026.evaluation.full_scene_protocol import rollout_instances

    launch, request, spec, _ = local_full_three
    control = JobControl(SimpleNamespace())
    register = SubmissionRegister(launch.root / 'test-submissions.json')
    slots = []

    def spawn(self, prepared, plan, job_id, gpus, experiment):
        assert '--parallel-specs' in prepared['argv'] and gpus == {'1'} and not experiment
        assert self.lock._is_owned()
        slots.append(plan)
        return dict(id=job_id, local_full_three_sha256=plan[LOCAL_FULL_THREE_SHA])

    async def post(kind, operation, config, *, submission_key=None):
        assert kind == 'evaluation' and config['device'] == 'local'
        config = {k: v for k, v in config.items() if k != 'device'}
        if operation == 'preview':
            return launch.prepare(config)
        assert submission_key == 'cpu-local-three'
        return start_evaluation(register, launch, config, device='local', benchmark='b1k2026',
                                request_key=submission_key)

    async def rows(kind):
        assert kind == 'inference'
        return [launch.policy_resolver(spec['host'], spec['port'])]

    monkeypatch.setattr(control, '_rows', rows)
    monkeypatch.setattr(control, '_post', post)
    monkeypatch.setattr(LaunchManager, '_start_prepared', spawn)
    preview = asyncio.run(control.preview('evaluation', request))
    plan = preview['native_preview']['plan']
    assert plan['local_full_three_resource']['name'] == 'NVIDIA GeForce RTX 4090'
    mapping = request['paired_instance_seeds']

    def allocations(row):
        result = []
        for slot, child in enumerate(row['parallel_environments']):
            ev = child['eval_spec']
            assert ev['paired_instance_seeds'] == mapping
            ids = [rollout_instances(tuple(range(301, 311)), [301 + slot], i,
                   ev['seed_stride'], distinct=True)[0] for i in range(ev['num_rollouts'])]
            result.append([(i, mapping[str(i)]) for i in ids])
        return result

    assert [[i for i, _ in pairs] for pairs in allocations(plan)] == [[301, 304, 307, 310], [302, 305, 308], [303, 306, 309]]
    baseline = {k: v for k, v in request.items() if k not in ('local_full_three', 'environment_rollouts')}
    baseline.update(rollouts=5, instances=[0, 1], environment_gpus=[1, 1],
                    policy_endpoints=request['policy_endpoints'][:2])
    dual = launch.prepare(baseline)['plan']
    assert LOCAL_FULL_THREE_SHA not in dual
    assert sorted(sum(allocations(dual), [])) == sorted(sum(allocations(plan), []))
    assert launch._parallel_environment_counts(None) == (2, 4)
    assert launch._parallel_environment_counts(object()) == (2, 3, 4)
    result = asyncio.run(control.start('evaluation', request, preview['preview_sha256'],
                                      submission_request_id='cpu-local-three'))
    assert len(slots) == 1 and slots[0][LOCAL_FULL_THREE_SHA] == plan[LOCAL_FULL_THREE_SHA]
    assert result['native_receipt'][LOCAL_FULL_THREE_SHA] == plan[LOCAL_FULL_THREE_SHA]
    context = dict(benchmark='b1k2026', expected_evaluation_id=result['job_id'],
                   artifact_path=plan['artifact_path'], checkpoint_sha256=plan['checkpoint_sha256'],
                   local_full_three_sha256=plan[LOCAL_FULL_THREE_SHA])
    assert matching_native_plan(context, plan, plan['artifact_path'])
    assert not matching_native_plan(context, dual, dual['artifact_path'])
    with pytest.raises(ValueError, match='preview changed'):
        launch.prepare(dict(request, **{LOCAL_FULL_THREE_SHA: '0' * 64}))
    with pytest.raises(ValueError, match='registered start'):
        launch.start(request)


@pytest.mark.parametrize('change', [
    dict(local_full_three=False), dict(device='a6000'), dict(instances=[0, 1]),
    dict(environment_gpus=[1, 0, 1]), dict(gpu_index=2, environment_gpus=[2, 2, 2]),
    dict(policy_endpoints=[{'host': '127.0.0.1', 'port': 8033}] * 2),
    dict(policy_endpoints=[{'host': '127.0.0.1', 'port': p} for p in (8033, 8033, 8034)]),
    dict(environment_rollouts=[3, 3, 4]), dict(rollouts=10), dict(paired_instance_seeds=None),
    dict(paired_instance_seeds={'301': 42}), dict(execution_steps=4),
    dict(task='turning_on_radio'), dict(stage_selection=None), dict(diagnostic_capture=True), dict(version='V1_2'),
])
def test_local_full_three_rejects_nonmatching_requests(local_full_three, change):
    from workbench.mcp.job_control import _request_config
    from workbench.mcp.workbench_client import WorkbenchError

    launch, request, _, _ = local_full_three
    with pytest.raises(ValueError):
        launch.prepare(dict(request, **change))
    with pytest.raises(WorkbenchError, match='local_full_three|paired Task40'):
        _request_config('evaluation', dict(request, **change))


def test_local_full_three_rejects_memory_service_and_preview_changes(local_full_three):
    from workbench.mcp.job_control import _preview_digest, _request_config
    from workbench.mcp.workbench_client import WorkbenchError

    launch, request, spec, device = local_full_three
    device['free_mb'] = 45 * 1024 - 1
    with pytest.raises(ValueError, match='capacity unavailable'):
        launch.prepare(request)
    device.update(total_mb=54 * 1024, free_mb=45 * 1024)
    with pytest.raises(ValueError, match='46 GiB'):
        launch.prepare(request)
    device.update(total_mb=48 * 1024, free_mb=46 * 1024)
    for field, bad in [('session_isolation', 'legacy'), ('rtc', True), ('control_mode', 'receeding_horizon')]:
        old, spec[field] = spec[field], bad
        with pytest.raises(ValueError):
            launch.prepare(request)
        spec[field] = old
    receipt = launch.prepare(request)
    config = _request_config('evaluation', request)
    for change in (
            lambda p: p['local_full_three_sources'].update({next(iter(p['local_full_three_sources'])): '1' * 64}),
            lambda p: p['local_full_three_resource'].update(uuid='GPU-00000000-0000-0000-0000-000000000002'),
            lambda p: p['local_full_three_resource'].update(name='NVIDIA RTX A6000'),
            lambda p: p['local_full_three_resource'].pop('name', None),
            lambda p: p['parallel_environments'][0]['eval_spec'].update(num_rollouts=3),
            lambda p: p['parallel_environments'][1]['eval_spec'].update(paired_instance_seeds={'301': 42}),
    ):
        tampered = deepcopy(receipt)
        change(tampered['plan'])
        with pytest.raises(WorkbenchError, match='local_full_three'):
            _preview_digest('evaluation', config, tampered)


@pytest.mark.parametrize('override', [
    {'name': 'NVIDIA RTX A6000'}, {'name': None}, {'index': 0}, {'uuid': None},
])
def test_local_full_three_rejects_bad_gpu_telemetry(local_full_three, monkeypatch, override):
    from benchmarks.b1k2026.simulation import single_arm_pilot

    launch, request, _, device = local_full_three
    uuid = override.get('uuid', 'GPU-00000000-0000-0000-0000-000000000001')
    observation = {**device, **{k: v for k, v in override.items() if k != 'uuid'}}
    monkeypatch.setattr(single_arm_pilot, 'gpu_available', lambda gpu, allow_shared: (observation, uuid))
    with pytest.raises(ValueError, match='local_full_three.*GPU'):
        launch.prepare(request)


@pytest.mark.parametrize('phase, override, error', [
    ('start', {'uuid': 'GPU-00000000-0000-0000-0000-000000000002'}, 'preview changed'),
    ('locked', {'uuid': 'GPU-00000000-0000-0000-0000-000000000002'}, 'GPU changed'),
    ('locked', {'name': 'NVIDIA RTX A6000'}, 'GPU.*RTX 4090'),
])
def test_local_full_three_refuses_device_drift_before_spawn(local_full_three, monkeypatch, phase, override, error):
    from benchmarks.b1k2026.simulation import single_arm_pilot
    from workbench.experiments.submissions import SubmissionRegister
    from workbench.jobs.evaluation_registration import LOCAL_FULL_THREE_SHA, start_evaluation

    launch, request, _, device = local_full_three
    plan = launch.prepare(request)['plan']
    read_in_lock = []

    def observe(gpu, allow_shared):
        locked = launch.lock._is_owned()
        read_in_lock.append(locked)
        changes = override if locked or phase == 'start' else {}
        return ({**device, **{k: v for k, v in changes.items() if k != 'uuid'}},
                changes.get('uuid', plan['local_full_three_resource']['uuid']))

    monkeypatch.setattr(single_arm_pilot, 'gpu_available', observe)
    monkeypatch.setattr(LaunchManager, '_start_prepared', lambda *a: pytest.fail('GPU drift reached spawn'))
    register = SubmissionRegister(launch.root / 'test-submissions.json')
    with pytest.raises(ValueError, match=error):
        start_evaluation(register, launch, {**request, LOCAL_FULL_THREE_SHA: plan[LOCAL_FULL_THREE_SHA]},
                         device='local', benchmark='b1k2026', request_key='cpu-device-drift')
    assert read_in_lock == ([False, True] if phase == 'locked' else [False])


@pytest.mark.parametrize('attempt', ['append001','correction001'])
def test_native_options_exposes_additive_phase_checkpoints(setup, monkeypatch, tmp_path, attempt):
    launch, _ = setup
    root = launch.root / 'Output/B1k2026/v0/v00/train007/continuations'/attempt
    checkpoint_path = root / 'step009000/checkpoint'
    checkpoint_path.mkdir(parents=True)
    (root / 'job.json').write_text(json.dumps({'run_id': 'b1k2026__v0__v00__train007'}))
    (checkpoint_path / 'b1k2026_training.json').write_text(json.dumps({
        'run_id': 'b1k2026__v0__v00__train007', 'complete': True,
        'checkpoint_sha256': '9' * 64, 'tasks': [40],
        'language_mode': 'task_description', 'optimizer_step': 9000,
        'checkpoint': str(checkpoint_path)}))
    manager = native.NativeInferenceManager(launch)
    monkeypatch.setattr(manager, '_gpus', lambda: [])

    rows = manager.options()['checkpoints']
    assert any(row['path'] == str(checkpoint_path) and row['optimizer_step'] == 9000
               for row in rows)


@pytest.mark.parametrize('attempt', ['append001','correction001'])
def test_remote_native_options_merges_additive_phase_checkpoints(tmp_path, monkeypatch, attempt):
    root = tmp_path / 'Output/B1k2026/v0/v00/train007/continuations'/attempt
    checkpoint_path = root / 'step009000/checkpoint'
    checkpoint_path.mkdir(parents=True)
    (root / 'job.json').write_text(json.dumps({'run_id': 'b1k2026__v0__v00__train007'}))
    (checkpoint_path / 'b1k2026_training.json').write_text(json.dumps({
        'run_id': 'b1k2026__v0__v00__train007', 'complete': True,
        'checkpoint_sha256': 'a' * 64, 'tasks': [40],
        'language_mode': 'task_description', 'optimizer_step': 9000,
        'checkpoint': str(checkpoint_path)}))
    training = SimpleNamespace(root=tmp_path, host='a100.example')
    manager = RemoteNativeInferenceManager(SimpleNamespace(), training)
    monkeypatch.setattr(manager, '_call', lambda action: {
        'checkpoints': [], 'gpus': [], 'host': 'a100.example',
    } if action == 'options' else {})

    rows = manager.options()['checkpoints']
    assert any(row['path'] == str(checkpoint_path) and row['optimizer_step'] == 9000
               for row in rows)


def test_native_eval_binds_exact_service_and_separates_sim_gpu(setup):
    launch, request = setup
    spec = launch._v12_prepare(dict(request, gpu_index=0), policy_only=True)
    launch.policy_resolver = lambda host, port: dict(spec, serve_spec=spec,
        pid=os.getpid(), start_ticks=native.process_ticks(os.getpid()), state='ready')
    prepared = launch.prepare(dict(request, use_existing_policy=True))
    plan = prepared['plan']
    assert plan['use_existing_policy']
    assert plan['policy_identity']['external_process']['pid'] == os.getpid()
    assert plan['policy_identity']['env']['CUDA_VISIBLE_DEVICES'] == '0'
    assert plan['evaluator']['env']['CUDA_VISIBLE_DEVICES'] == '1'
    assert plan['seed'] == plan['evaluator']['seed'] == 0
    assert plan['evaluation_data']['task_id'] == 0
    assert len(plan['evaluation_data']['sha256']) == 64
    assert '/train_official/step150000/eval/task000/eval001' in plan['output']
    assert 'benchmarks/b1k2026/evaluation/runner.py' in prepared['command']


def test_native_eval_rejects_a_different_checkpoint_service(setup):
    launch, request = setup
    spec = launch._v12_prepare(request, policy_only=True)
    launch.policy_resolver = lambda host, port: dict(spec, checkpoint_sha256='wrong')
    with pytest.raises(ValueError, match='已就绪'):
        launch.prepare(dict(request, use_existing_policy=True))


def test_external_evaluation_never_starts_or_terminates_selected_service(setup, monkeypatch):
    launch, request = setup
    spec = launch._v12_prepare(request, policy_only=True)
    launch.policy_resolver = lambda host, port: dict(spec, serve_spec=spec,
        pid=os.getpid(), start_ticks=native.process_ticks(os.getpid()), state='ready')
    prepared = launch.prepare(dict(request, use_existing_policy=True))
    monkeypatch.setattr(sys, 'argv', prepared['argv'][2:])
    monkeypatch.setattr(runner, '_prepare_isolated_isaac_apps', lambda *a: None)
    monkeypatch.setattr(runner, '_health', lambda *a: None)
    monkeypatch.setattr(runner.os, 'killpg', lambda *a: pytest.fail('external service must survive evaluation'))
    output = Path(prepared['plan']['output'])
    calls = []
    def evaluate(argv, **kwargs):
        assert Path(argv[1]).name == 'evaluator.py', 'external policy service must be reused'
        calls.append(argv)
        (output / 'json').mkdir()
        (output / 'json/radio.json').write_text('{"success":false}')
        return SimpleNamespace(returncode=0, wait=lambda: 0)
    monkeypatch.setattr(runner.subprocess, 'Popen', evaluate)
    assert runner.main() == 0
    assert len(calls) == 1
    assert json.loads((output / 'runner.json').read_text())['state'] == 'complete'


def test_stop_refuses_changed_pid_or_a_service_used_by_evaluation(setup, monkeypatch):
    launch, _ = setup
    manager = native.NativeInferenceManager(launch)
    request = dict(pid=os.getpid(), start_ticks=native.process_ticks(os.getpid()), port=8033, checkpoint='/radio')
    manager.jobs = [dict(request, state='ready')]
    monkeypatch.setattr(launch, 'snapshot', lambda: [dict(state='running', policy_identity=dict(host='127.0.0.1', port=8033))])
    monkeypatch.setattr(native.os, 'killpg', lambda *a: pytest.fail('in-use service cannot be stopped'))
    with pytest.raises(ValueError, match='身份'):
        manager.stop(dict(request, start_ticks=1))
    with pytest.raises(ValueError, match='仍被评估使用'):
        manager.stop(request)


def test_shared_policy_lifecycle_persists_and_recovers_without_restarting(setup, monkeypatch):
    launch, _ = setup
    manager = native.NativeInferenceManager(launch)
    config = launch._v12_config()
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    request = dict(checkpoint=str(config['checkpoint']), gpu_index=1, port=port,
                   source_dir=str(config['upstream']), python_path=str(config['python']),
                   task='turning_on_radio', language_mode='official_default')
    monkeypatch.setattr(manager, '_gpus', lambda: [{'index': 1}])
    monkeypatch.setattr(manager, 'options', lambda: pytest.fail('start must not scan all checkpoints'))
    calls = []
    def popen(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(pid=os.getpid(), poll=lambda: None)
    monkeypatch.setattr(native.subprocess, 'Popen', popen)
    class Health:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(native, 'urlopen', lambda *args, **kwargs: Health())
    prepare = manager.prepare
    prepared = []
    def counted(request, **kwargs):
        prepared.append(request)
        return prepare(request, **kwargs)
    monkeypatch.setattr(manager, 'prepare', counted)
    evaluation = dict(task='turning_on_radio', model_role='official', language_mode='official_default',
                      checkpoint_sha256=config['checkpoint_sha256'])
    with pytest.raises(ValueError, match='权重身份'):
        manager.start_for_evaluation(dict(request=request, evaluation=dict(evaluation, checkpoint_sha256='wrong')))
    assert not calls
    prepared.clear()
    job = manager.start_for_evaluation(dict(request=request, evaluation=evaluation))
    assert len(prepared) == 1
    assert job['state'] == 'loading'
    assert calls[0][1]['env']['CUDA_VISIBLE_DEVICES'] == '1'
    assert calls[0][1]['start_new_session'] is True
    assert not launch.evaluation.exists()
    restored = native.NativeInferenceManager(launch)
    assert restored.snapshot()['jobs'][0]['state'] == 'ready'
    assert restored.resolve('127.0.0.1', port)['pid'] == os.getpid()
    assert len(calls) == 1
    monkeypatch.setattr(launch, 'snapshot', lambda: [])
    stopped = []
    monkeypatch.setattr(native.os, 'killpg', lambda *args: stopped.append(args))
    restored.stop({k: job[k] for k in ('pid', 'start_ticks', 'port', 'checkpoint')})
    assert stopped == [(os.getpid(), native.signal.SIGTERM)]
    assert restored.jobs[0]['state'] == 'stopping'


def test_shared_inference_http_routes_by_benchmark():
    import view_results as viewer
    class Manager:
        def __init__(self, name): self.name = name
        def options(self): return {'backend': self.name}
        def snapshot(self): return {'jobs': [{'backend': self.name}]}
        def prepare(self, request): return {'backend': self.name, 'request': request}
    class Handler(viewer.Handler):
        inference_manager = Manager('2025')
        inference_devices = {'a100': inference_manager}
        native_inference_manager = Manager('2026')
        native_inference_devices = {'a100': Manager('2026-a100')}
    with viewer.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f'http://127.0.0.1:{server.server_port}'
            for benchmark, device, expected in [('b1k', 'a100', '2025'), ('b1k2026', 'local', '2026'),
                                                 ('b1k2026', 'a100', '2026-a100')]:
                with urlopen(base + f'/api/inference/options?device={device}&benchmark={benchmark}') as response:
                    assert json.load(response)['backend'] == expected
                with urlopen(base + f'/api/inference/jobs?device={device}&benchmark={benchmark}') as response:
                    assert json.load(response)['jobs'][0]['backend'] == expected
                payload = dict(device=device, benchmark=benchmark, checkpoint='/exact/checkpoint')
                request = Request(base + '/api/inference/preview', data=json.dumps(payload).encode(),
                                  headers={'Content-Type': 'application/json'})
                with urlopen(request) as response:
                    assert json.load(response) == dict(backend=expected, request={'checkpoint': '/exact/checkpoint'})
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_two_environment_preview_isolates_sessions_outputs_and_seeds(setup):
    launch, request = setup
    spec = launch._v12_prepare(request, policy_only=True)
    def resolve(host, port):
        service = dict(spec, host=host, port=port)
        return dict(service, serve_spec=service, state='ready', pid=os.getpid(),
                    start_ticks=native.process_ticks(os.getpid()))
    launch.policy_resolver = resolve
    payload = dict(request, use_existing_policy=True, instances=[1, 2],
        policy_endpoints=[dict(host='127.0.0.1', port=8033), dict(host='127.0.0.1', port=8034)])
    prepared = launch.prepare(payload)
    plan = prepared['plan']
    children = plan['parallel_environments']
    assert plan['rollouts'] == 2 and plan['instances'] == {'1': [1, 2]}
    assert [c['eval_spec']['seed'] for c in children] == [0, 1]
    assert [c['serve_spec']['port'] for c in children] == [8033, 8034]
    assert [c['eval_spec']['instance_indices'] for c in children] == [[1], [2]]
    assert all(c['eval_spec']['env']['CUDA_VISIBLE_DEVICES'] == '1' for c in children)
    assert all(not Path(c['output']).exists() for c in children)
    assert [Path(c['output']).name for c in children] == ['env01', 'env02']
    shared = launch.prepare(dict(payload, policy_endpoints=[payload['policy_endpoints'][0]] * 2))['plan']
    assert len(shared['parallel_environments']) == 2
    assert len({c['serve_spec']['external_process']['pid'] for c in shared['parallel_environments']}) == 1
    legacy = dict(spec, max_envs_per_service=1)
    legacy.pop('session_isolation', None)
    launch.policy_resolver = lambda host, port: dict(legacy, serve_spec=legacy, state='ready',
        pid=os.getpid(), start_ticks=native.process_ticks(os.getpid()))
    with pytest.raises(ValueError, match='容量|单环境'):
        launch.prepare(dict(payload, policy_endpoints=[payload['policy_endpoints'][0]] * 2))
    launch.policy_resolver = lambda host, port: dict(resolve(host, port), checkpoint_sha256='wrong')
    with pytest.raises(ValueError, match='已就绪'):
        launch.prepare(payload)


def test_one_policy_four_environments_distributes_gpus_and_independent_budgets(setup):
    launch, request = setup
    spec = launch._v12_prepare(request, policy_only=True)
    observed = dict(spec, serve_spec=spec, state='ready', pid=os.getpid(),
                    start_ticks=native.process_ticks(os.getpid()))
    launch.policy_resolver = lambda host, port: observed
    payload = dict(request, use_existing_policy=True, instances=[1, 2, 3, 4], rollouts=3,
        environment_gpus=[0, 0, 1, 1], policy_endpoints=[dict(host=spec['host'], port=spec['port'])] * 4)
    plan = launch.prepare(payload)['plan']
    children = plan['parallel_environments']
    assert plan['gpus'] == [0, 1] and plan['rollouts'] == 12
    assert plan['instances'] == {'0': [1, 2], '1': [3, 4]}
    assert [c['eval_spec']['env']['CUDA_VISIBLE_DEVICES'] for c in children] == ['0', '0', '1', '1']
    seeds = [c['eval_spec']['seed'] + i * c['eval_spec']['seed_stride'] for c in children for i in range(3)]
    assert sorted(seeds) == list(range(12))
    assert len({c['output'] for c in children}) == 4
    plan.update(job_id='four', seed_cursor=12)
    output = Path(plan['output'])
    (output / 'job.json').write_text(json.dumps(plan))
    resumed = launch.prepare(dict(benchmark='b1k2026', resume_from=str(output.relative_to(launch.root)),
                                 additional_episodes=5))['plan']
    assert [c['eval_spec']['num_rollouts'] for c in resumed['parallel_environments']] == [2, 1, 1, 1]
    assert [c['eval_spec']['seed'] for c in resumed['parallel_environments']] == [12, 13, 14, 15]


def test_shared_policy_capacity_counts_other_evaluations(setup, monkeypatch):
    launch, request = setup
    spec = launch._v12_prepare(request, policy_only=True)
    observed = dict(spec, serve_spec=spec, state='ready', pid=os.getpid(),
                    start_ticks=native.process_ticks(os.getpid()))
    launch.policy_resolver = lambda host, port: observed
    monkeypatch.setattr(launch, 'snapshot', lambda: [dict(state='running', policy_identities=[spec] * 3)])
    launch.prepare(dict(request, use_existing_policy=True))
    with pytest.raises(ValueError, match='容量'):
        launch.prepare(dict(request, use_existing_policy=True, instances=[1, 2],
            policy_endpoints=[dict(host=spec['host'], port=spec['port'])] * 2))


def test_parallel_runner_keeps_children_in_managed_group_and_writes_recoverable_summary(tmp_path, monkeypatch):
    children = [dict(instance=i, output=str(tmp_path / f'env{i+1:02d}'),
                     serve_spec={}, eval_spec={}) for i in range(2)]
    monkeypatch.setattr(sys, 'argv', ['runner', '--parallel-specs', json.dumps(children), '--output', str(tmp_path)])
    calls = []
    def start(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(pid=100 + len(calls), wait=lambda: 0)
    monkeypatch.setattr(runner.subprocess, 'Popen', start)
    assert runner.main() == 0
    summary = json.loads((tmp_path / 'runner.json').read_text())
    assert summary['state'] == 'complete' and len(summary['parallel_environments']) == 2
    assert '--parallel-specs' in summary['evaluator_argv']
    assert all(not kwargs.get('start_new_session') for _, kwargs in calls)


def test_stop_checks_secondary_environment_policy(setup, monkeypatch):
    launch, _ = setup
    manager = native.NativeInferenceManager(launch)
    request = dict(pid=os.getpid(), start_ticks=native.process_ticks(os.getpid()), port=8034, checkpoint='/radio')
    manager.jobs = [dict(request, state='ready')]
    monkeypatch.setattr(launch, 'snapshot', lambda: [dict(state='running', policy_identities=[
        dict(host='127.0.0.1', port=8033), dict(host='127.0.0.1', port=8034)])])
    monkeypatch.setattr(native.os, 'killpg', lambda *a: pytest.fail('secondary service still in use'))
    with pytest.raises(ValueError, match='仍被评估使用'):
        manager.stop(request)


def test_mux_control_plane_does_not_import_numpy():
    """The MCP service interpreter has no NumPy; preview must stay usable."""
    import subprocess
    code = """
import builtins, sys
real = builtins.__import__
def guard(name, *args, **kwargs):
    if name == 'numpy' or name.startswith('numpy.'):
        raise ModuleNotFoundError("No module named 'numpy'")
    return real(name, *args, **kwargs)
builtins.__import__ = guard
from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
value = normalize_action_mux_config({'enabled': True, 'mode': 'rate_limited_unload',
                                     'thresholds': {'monitor_only': True}})
assert value['thresholds']['arm_sustain_ticks'] == 15
try:
    normalize_action_mux_config({'enabled': True, 'mode': 'rate_limited_unload',
                                 'thresholds': {'arm_sustain_ticks': True}})
except ValueError:
    pass
else:
    raise AssertionError('invalid integer threshold accepted')
"""
    subprocess.run([sys.executable, '-c', code],
                   cwd=Path(__file__).resolve().parents[1], check=True)


@pytest.fixture
def mux_four(local_full_three, monkeypatch):
    from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
    from benchmarks.b1k2026.evaluation import auto_evaluation
    launch, request, spec, device = local_full_three
    settings = normalize_action_mux_config(dict(enabled=True, mode='rate_limited_unload',
                                               thresholds={'monitor_only': True}))
    spec['action_mux'] = dict(mode=settings['mode'], thresholds=settings['thresholds'],
                              output=str(launch.root / 'mux-server'))
    request = {k: v for k, v in request.items() if k != 'local_full_three'}
    request.update(gpu_index=0, instance=0, environment_gpus=[0,0,1,1],
                   instances=[0,1,2,3], environment_rollouts=[3,3,2,2],
                   rollouts=3, action_mux=settings,
                   policy_endpoints=[request['policy_endpoints'][0]] * 4)
    monkeypatch.setattr(auto_evaluation, 'local_gpus', lambda: [
        dict(index=i, total_mb=49140, used_mb=2048) for i in (0,1)])
    return launch, request, spec


def test_mux_four_formal_mcp_preview_start_and_paired_engineering_receipt(mux_four, monkeypatch):
    from workbench.experiments.submissions import SubmissionRegister
    from workbench.jobs.evaluation_registration import start_evaluation
    from workbench.mcp.job_control import JobControl
    from benchmarks.b1k2026.evaluation.full_scene_protocol import rollout_instances, paired_rollout_seed
    launch, request, spec = mux_four
    register = SubmissionRegister(launch.root / 'mux-submissions.json')
    control = JobControl(SimpleNamespace())
    submitted = []

    def spawn(self, prepared, plan, job_id, gpus, experiment):
        assert '--parallel-specs' in prepared['argv'] and gpus == {'0', '1'}
        assert self.lock._is_owned()
        submitted.append(plan)
        return dict(id=job_id)

    async def post(kind, operation, config, *, submission_key=None):
        assert kind == 'evaluation' and config['device'] == 'local'
        config = {k: v for k, v in config.items() if k != 'device'}
        if operation == 'preview':
            return launch.prepare(config)
        return start_evaluation(register, launch, config, device='local', benchmark='b1k2026',
                                request_key=submission_key)

    async def rows(kind):
        assert kind == 'inference'
        return [launch.policy_resolver(spec['host'], spec['port'])]

    monkeypatch.setattr(control, '_rows', rows)
    monkeypatch.setattr(control, '_post', post)
    monkeypatch.setattr(LaunchManager, '_start_prepared', spawn)
    preview = asyncio.run(control.preview('evaluation', request))
    plan = preview['native_preview']['plan']
    assert plan['engineering_only'] is True and plan['research_denominator_eligible'] is False
    assert plan['rollouts'] == 10
    mapping = request['paired_instance_seeds']
    allocations = []
    for slot, child in enumerate(plan['parallel_environments']):
        ev = child['eval_spec']
        assert ev['paired_instance_seeds'] == mapping
        assert child['serve_spec']['action_mux'] == spec['action_mux']
        assert ev['action_mux'] == request['action_mux']
        assert ev['env']['CUDA_VISIBLE_DEVICES'] == str([0,0,1,1][slot])
        instances = [rollout_instances(tuple(range(301,311)), [301+slot], i, ev['seed_stride'],
                                       distinct=True) for i in range(ev['num_rollouts'])]
        allocations.append([(ids[0], paired_rollout_seed(ids, mapping)) for ids in instances])
    assert [[i for i, _ in row] for row in allocations] == [
        [301,305,309], [302,306,310], [303,307], [304,308]]
    assert sorted(sum(allocations, [])) == [(i, mapping[str(i)]) for i in range(301,311)]
    assert len({child['output'] for child in plan['parallel_environments']}) == 4
    result = asyncio.run(control.start('evaluation', request, preview['preview_sha256'],
                                      submission_request_id='cpu-mux-four'))
    assert len(submitted) == 1 and result['job_id']
    assert submitted[0]['parallel_environments'] == plan['parallel_environments']


@pytest.mark.parametrize('change', [
    {'instances': [0,1,3,2]},
    {'environment_rollouts': [3,2,3,2]},
    {'environment_gpus': [0,0,0,1]},
    {'engineering_only': False},
    {'paired_instance_seeds': {str(i): i for i in range(301,310)}},
    {'policy_endpoints': [{'host':'127.0.0.1','port':8033}]*3 +
                         [{'host':'127.0.0.1','port':8044}]},
])
def test_mux_four_rejects_nonpaired_or_unsafe_layout(mux_four, change):
    from workbench.mcp.job_control import _request_config
    from workbench.mcp.workbench_client import WorkbenchError
    launch, request, _ = mux_four
    with pytest.raises(WorkbenchError):
        _request_config('evaluation', dict(request, **change))
    with pytest.raises(ValueError):
        launch.prepare(dict(request, **change))


def test_mux_four_preserves_resources_and_single_fixed_control_gate(mux_four, monkeypatch):
    from benchmarks.b1k2026.evaluation import auto_evaluation
    launch, request, spec = mux_four
    monkeypatch.setattr(launch, '_evaluation_consumers_for_capacity', lambda: [
        dict(state='running', policy_identities=[dict(spec)])], raising=False)
    with pytest.raises(ValueError, match='会话容量'):
        launch.prepare(request)
    monkeypatch.setattr(launch, '_evaluation_consumers_for_capacity', lambda: [])
    spec['action_mux']['control_port'] = 8201
    with pytest.raises(ValueError, match='fixed control port'):
        launch.prepare(request)
    spec['action_mux'].pop('control_port')
    monkeypatch.setattr(auto_evaluation, 'local_gpus', lambda: [
        dict(index=0, total_mb=49140, used_mb=2048),
        dict(index=1, total_mb=49140, used_mb=25000)])
    with pytest.raises(ValueError, match='memory budget'):
        launch.prepare(request)
