"""Shared inference lifecycle and native evaluator ownership; no GPU processes."""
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
