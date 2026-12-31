"""CPU contracts for the frozen, no-intervention Task40 pairing path."""
import asyncio
import hashlib
import os
from pathlib import Path
from uuid import uuid4
from copy import deepcopy
import json
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from benchmarks.b1k2026.evaluation import action_mux_client, evaluator
from benchmarks.b1k2026.evaluation.runner import aa_trace_hashes, evaluator_command, policy_command
from benchmarks.b1k2026.inference import server
from benchmarks.b1k2026.evaluation import full_scene_protocol as protocol
from benchmarks.b1k2026.inference.workbench import process_ticks
from benchmarks.b1k2026.evaluation.progress import TaskProgressMetric


SHA = '7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6'
RUN = 'b1k2026__v0__v02__train001'
PATH = '/native/Output/B1k2026/v0/v02/train001/step020000/checkpoint'
MAPPING = {str(i): 760000 + i for i in range(301, 311)}


def service_spec():
    return dict(version='V_0_2', cwd='/native', gpu_index=0, port=5591,
        argv=['/python', '-u', '/native/scripts/b1k/serve_b1k.py', '--model-path', PATH,
              '--control-mode', 'temporal_ensemble', '--port', '5591'],
        env={'CUDA_VISIBLE_DEVICES': '0'}, session_isolation='connection-v1',
        method='self_trained', task_name='make_microwave_popcorn',
        language=dict(mode='task_description', text_prompt='original task'),
        control_mode='temporal_ensemble', rtc=False, checkpoint_sha256=SHA,
        training_identity=dict(run_id=RUN, optimizer_step=20000, checkpoint_sha256=SHA),
        behavior_seed=42, behavior_seed_output='/native/noise',
        action_mux=dict(output='/native/mux', **server.validate_action_mux_settings()))


def test_only_explicit_v02_paired_engineering_service_gets_seed():
    spec = service_spec()
    argv = policy_command(spec)
    assert argv[argv.index('--behavior-seed') + 1] == '42'
    assert argv[argv.index('--action-mux-mode') + 1] == 'all_model'
    for change in (dict(gpu_index=1, env={'CUDA_VISIBLE_DEVICES':'1'}), dict(port=5586),
                   dict(checkpoint_sha256='7'*64), dict(version='V_0_1'), dict(rtc=True),
                   dict(behavior_seed=41), dict(training_identity={}), dict(action_mux=None),
                   dict(action_mux=dict(spec['action_mux'], mode='steady_waist')),
                   dict(action_mux=dict(spec['action_mux'], control_port=5555)),
                   dict(action_mux=dict(spec['action_mux'], thresholds={'gripper_open_confirm_ticks':2}))):
        with pytest.raises(ValueError):
            policy_command(dict(spec, **change))
    del spec['behavior_seed'], spec['behavior_seed_output']
    assert '--behavior-seed' not in policy_command(spec)


def test_aa_command_reaches_session_without_touching_model_or_gpu(monkeypatch):
    from contextlib import nullcontext
    from inspect import signature
    captured = []
    args = signature(server.isolated_sessions)
    def isolate(*a, **kw):
        captured.append(args.bind(*a, **kw).arguments)
        return nullcontext()
    monkeypatch.setattr(server, 'isolated_sessions', isolate)
    monkeypatch.setattr(server.runpy, 'run_path', lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, 'gr00t.eval', SimpleNamespace(eval_b1k_wrapper=SimpleNamespace(B1KPolicyWrapper=Policy)))
    monkeypatch.setitem(sys.modules, 'gr00t.policy', SimpleNamespace(websocket_b1k_server=object()))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    argv = policy_command(service_spec())[2:]
    monkeypatch.setattr(sys, 'argv', argv)
    server.main()
    assert captured[0]['behavior']['checkpoint_sha256'] == SHA
    assert captured[0]['behavior']['seed'] == 42
    assert captured[0]['action_mux']['mode'] == 'all_model'
    for extra in (['--model-path', '/wrong'], ['--action-mux-control-port', '5555'], ['--port', '5586']):
        monkeypatch.setattr(sys, 'argv', argv + extra)
        with pytest.raises(ValueError):
            server.main()


def test_pairing_requires_all_ten_scenes_and_full_engineering():
    from benchmarks.b1k2026.evaluation import full_scene_protocol as protocol
    req = dict(task='make_microwave_popcorn', model_role='self_trained',
               use_existing_policy=True, gpu_index=0, rollouts=10, instance=0,
               paired_instance_seeds=MAPPING, engineering_only=True,
               action_mux=dict(enabled=True, mode='all_model'))
    protocol.validate_aa_evaluation(req, service_spec(), stage=False, continuation=None)
    for n, quotas in ((2, [5,5]), (4, [3,3,2,2])):
        endpoint = {'host': 'policy', 'port': 5591}
        multi = dict(req, policy_host='policy', policy_port=5591, policy_endpoints=[endpoint]*n,
                     instances=list(range(n)), rollouts=quotas[0], environment_rollouts=quotas,
                     environment_gpus=[i//2 for i in range(n)])
        protocol.validate_aa_evaluation(multi, service_spec(), stage=False, continuation=None)
        with pytest.raises(ValueError):
            protocol.validate_aa_evaluation(dict(multi, environment_rollouts=[1]*n), service_spec(),
                                            stage=False, continuation=None)
    for change in (dict(rollouts=1), dict(instance=1), dict(paired_instance_seeds=None),
                   dict(action_mux=None), dict(action_mux=dict(enabled=True, mode='steady_waist')),
                   dict(engineering_only=False), dict(native_diagnostics=True)):
        with pytest.raises(ValueError):
            protocol.validate_aa_evaluation(dict(req, **change), service_spec(), stage=False, continuation=None)
    for stage, continuation in ((True, None), (False, {'count': 10})):
        with pytest.raises(ValueError):
            protocol.validate_aa_evaluation(req, service_spec(), stage=stage, continuation=continuation)


class Policy:
    """Tiny simulated native wrapper, real torch noise, synthetic cache and action."""
    robot_obs = {'name': 'robot'}
    temporal_ensemble_max = 5

    def __init__(self, **kw):
        self.__dict__.update(kw)
        self.reset()

    def reset(self):
        self.batch_size, self.step_counter = 1, 0
        self.action_buffer = np.zeros((1, 5, 50, 23), dtype=np.float32)
        self.sequence_indices = np.zeros((1, 5), dtype=np.int32)
        self.sequence_lengths = np.zeros((1, 5), dtype=np.int32)
        self.num_active_sequences = np.zeros(1, dtype=np.int32)

    def act(self, obs):
        draw = torch.randn(1, 40, 132, dtype=torch.bfloat16)
        block = draw[0, :16, :23].float().numpy()
        if getattr(self.policy, 'native_dtype', torch.float32) == torch.float64:
            block *= .01  # first single-slot target is exactly representable as float32
        else:
            block[0, 3] = 3.0  # legitimate canonical float32 clipping
        n = min(5, self.step_counter + 1)
        if self.step_counter >= 5:
            for array in (self.action_buffer, self.sequence_indices, self.sequence_lengths):
                array[:, :-1] = array[:, 1:].copy()
        self.action_buffer[0, n-1, :16] = block
        self.sequence_indices[0, n-1] = 0
        self.sequence_lengths[0, n-1] = 16
        self.num_active_sequences[0] = n
        current = self.action_buffer[0, np.arange(n), self.sequence_indices[0, :n]]
        weights = np.exp(.005 * np.arange(n))
        result = np.average(current, axis=0, weights=weights)
        result[[14, 22]] = block[0, [14, 22]]
        self.step_counter += 1
        self.sequence_indices += 1
        return torch.tensor(result, dtype=getattr(self.policy, 'native_dtype', torch.float32))[None]


def ready_spec(root):
    spec = service_spec()
    spec['action_mux']['output'] = str(root/'mux')
    spec.update(source=dict(revision='simulated-source'), adapter_source='/native', host='localhost',
                checkpoint=dict(path=PATH, model_horizon=40, max_action_dim=132,
                                valid_action_steps=16, physical_action_dim=23, raw_state_dim=61),
                behavior_seed_output=str(root/'noise'),
                behavior_seed_schedule=server.BEHAVIOR_SEED_SCHEDULE,
                external_process=dict(pid=os.getpid(), start_ticks=process_ticks(os.getpid()),
                                      host='localhost', port=5591))
    return spec


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value))


def rows(path):
    return [json.loads(v) for v in path.read_text().splitlines()]


def capture(root, monkeypatch, *, stride=1, perturb=None, remote=False, before_seal=None,
            raw_receipt=False, slot_steps=(6, 7),
            precision=(torch.float32, torch.float32, torch.float32)):
    """Only the transport, scheduler registry, robot, network and scene are fixtures."""
    import groot_web_launch
    from workbench.experiments.evaluation_ledger import describe
    codec = SimpleNamespace(Packer=lambda: SimpleNamespace(pack=json.dumps), unpackb=json.loads)
    monkeypatch.setitem(sys.modules, 'gr00t.policy.websocket_b1k_server', codec)
    from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS
    def inspect(self, i, scene):
        objects = {}
        for j, kind in enumerate(('microwave', 'bag')):
            target = [j, 0., 1.]
            observed = [j, .04 if perturb == 'object' and j else -.04, 1.]
            objects[OBJECTS[kind]] = dict(expected=target, observed=observed,
                                           position_error_m=protocol.position_error(target, observed))
        return dict(passed=True, instance_id=scene, env_index=i, objects=objects)
    monkeypatch.setattr(protocol, 'restore_clean_kitchens', lambda *_: None)  # fake scene, real A/A path
    monkeypatch.setattr(protocol, 'inspect_initial_scene', inspect)
    monkeypatch.setattr(evaluator, 'record_action_mux_robot_settings', lambda *_: None)
    spec = ready_spec(root.parent)
    local_mux, local_noise = spec['action_mux'].copy(), spec['behavior_seed_output']
    if remote:
        spec.update(external_verifier=dict(ssh_host='fixture@localhost', source='/native', project='/fixture/project'),
                    behavior_seed_output='/fixture/project/noise')
        spec['action_mux']['output'] = '/fixture/project/mux'
    process = spec['external_process']
    task = spec['task_name']
    req = dict(task=task, model_role='self_trained', use_existing_policy=True, gpu_index=0,
               policy_host='localhost', policy_port=5591, seed=13, rollouts=10//stride,
               checkpoint=PATH, checkpoint_sha256=SHA,
               instance=0, paired_instance_seeds=MAPPING, engineering_only=True,
               action_mux=dict(enabled=True, mode='all_model'))
    if stride == 2:
        req.update(instances=[0, 1], environment_gpus=[0, 0], environment_rollouts=[5, 5],
                   policy_endpoints=[dict(host='localhost', port=5591)]*2)
    job_id = uuid4().hex[:12]
    binding = protocol.aa_service_binding(spec)
    plan = dict(kind='b1k2026_websocket', protocol='b1k2026_websocket', job_id=job_id, output=str(root),
                task_id=task, version='V_0_2', engineering_only=True, research_denominator_eligible=False,
                request=req, rollouts=10, checkpoint_sha256=SHA, policy_identity=spec,
                evaluation_protocol=dict(timeout_multiplier=1.5, timeout_basis='human_demo_mean'),
                control_mode='temporal_ensemble', rtc=False, aa_service_sha256=binding, seed=13)
    environments = []
    for slot in range(stride):
        directory = root if stride == 1 else root/f'env{slot+1:02d}'
        data = dict(instance_index=slot, task_id=40, protocol='public_test')
        data['sha256'] = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        ev = dict(output=str(directory), instance_indices=[slot], num_rollouts=10//stride,
                  seed=13+slot, seed_stride=stride, paired_instance_seeds=MAPPING,
                  evaluation_data=data, video_steps_per_render=24,
                  env={'CUDA_VISIBLE_DEVICES': '0'}, argv=['python', '-m', 'omnigibson.eval.eval',
                  '--mode', 'public_test', '--task-name', task, '--num-envs', '1', '--num-rollouts', str(10//stride),
                  '--instance-indices', str(slot), '--output-dir', str(directory), '--host', 'localhost', '--port', '5591'])
        environments.append(dict(instance=slot, output=str(directory), serve_spec=spec, eval_spec=ev))
    plan['evaluator'] = environments[0]['eval_spec']
    if stride > 1:
        plan['parallel_environments'] = environments
    write(root/'job.json', plan)
    frozen = action_mux_client.AARun(root, job_id, hashlib.sha256((root/'job.json').read_bytes()).hexdigest())
    write(root/'evaluation.json', dict(schema='b1k2026-evaluation-v1', benchmark='b1k2026',
          protocol=plan['protocol'], workbench_job_id=job_id, checkpoint_sha256=SHA, task=task,
          task_id=40, checkpoint_id=RUN+'__step020000', state='starting', job_sha256=frozen.job_sha256))

    manager = groot_web_launch.LaunchManager(root.parent)
    job = dict(id=job_id, process=SimpleNamespace(pid=os.getpid(), poll=lambda: None), plan=plan, gpus=[0],
               command='simulated', log_path=root/'job.json', started_at='simulated')
    launch = manager._status(job)
    assert launch['state'] == 'running' and not launch['native_episode_keys']

    class Upstream:
        def __init__(self, policy, host, port, metadata):
            self._policy, self._host, self._port, self._metadata = policy, host, port, metadata

        async def _handler(self, ws):
            ws.client.peer = ws
            ws.client.native = self._policy
            ws.client.loop = asyncio.get_running_loop()
            for r in range(10//stride):
                await asyncio.to_thread(ws.env.run, [301+ws.slot], rollout_id=r)

    class Socket:
        async def send(self, payload):
            self.message = payload.encode()

        async def recv(self):
            msg, self.ack = self.ack, '{}'
            return msg

    class Transport:
        def __init__(self, socket):
            self.socket = socket

        def send(self, ack):
            env = self.socket.env
            assert env.env.steps == env.metric.steps > 0
            self.socket.ack = ack
            client = self.socket.client
            asyncio.run_coroutine_threadsafe(client.peer.recv(), client.loop).result(5)

        def recv(self):
            return self.socket.message

    class Client:
        _action_mux_unpackb = staticmethod(json.loads)
        _packer = codec.Packer()
        def _wait_for_server(self):
            return Transport(self.socket), service._metadata

        def act(self, obs):
            async def dispatch():
                # The native server serializes synchronous act in one event loop.
                order.append(self.socket.slot)
                if len(order) <= stride:
                    if len(order) == stride:
                        all_started.set()
                    await asyncio.wait_for(all_started.wait(), 3)
                action = self.native.act(obs)
                await self.peer.send(json.dumps({'action': action.tolist()}))
            asyncio.run_coroutine_threadsafe(dispatch(), self.loop).result(5)
            return torch.tensor(json.loads(self._ws.recv())['action'], dtype=precision[1])[0]

    class WebPolicy:
        def reset(self):
            self.policy.native.reset()

        def forward(self, obs):
            raise AssertionError('expected native per-step policy contract')

    class Robot:
        def reset(self):
            self.steps = 0

        def step(self, action):
            if perturb == 'failed_step':
                raise RuntimeError('simulated env.step failed')
            self.steps += 1

        arm_names = ('left', 'right')

        def get_position_orientation(self):
            if perturb == 'missing pose' and self.steps == 2:
                raise AttributeError('pose unavailable')
            return [.25 if perturb == 'pose' and self.steps == 2 else 0., 0., 0.], [0., 0., 0., 1.]

        def get_eef_position(self, arm):
            return [.01 if perturb == 'eef' and self.steps == 2 else 0., .12 if arm == 'right' else -.12, 1.]

        def get_joint_positions(self):
            return torch.full((28,), float(self.steps) + (perturb == 'joint' and self.steps == 2))

        def get_joint_velocities(self):
            return torch.zeros(28)

        def get_proprioception(self):
            return torch.full((61,), float(self.steps) + (perturb == 'state' and self.steps == 2)), None

    class Env:
        def _write_video(self, state): pass
        def load_batch(self, instances): self.env.reset()

        def _apply_actions(self, actions, active_env_indices):
            self.env.step(actions[0])
            self.metric.step(action=actions[0], truncated=self.env.steps == self.budget)

        def run(self, instances, *, rollout_id, **kwargs):
            metric, robot, directory = self.metric, self.env, self.metric.output
            self.instance_eval_states[0].instance_id = instances[0]
            self.load_batch({0: instances[0]})
            self.policy.reset()
            metric.reset()
            for t in range(self.budget):
                q, _ = robot.get_proprioception()
                action = self.policy.forward({'robot::proprio': q.numpy()[None]})
                self._apply_actions([action.to(precision[2])], [0])
            native = dict(instance_id=instances[0], rollout_id=rollout_id, steps=metric.steps,
                          success=False, **metric.aggregate())
            write(directory/'json'/f'episode-{rollout_id}.json', native)

    evaluator.install_action_mux_client_contract(WebPolicy)
    model = SimpleNamespace(config=SimpleNamespace(action_horizon=40, max_action_dim=132))
    template = SimpleNamespace(policy=SimpleNamespace(embodiment_tag='mock', model=model, native_dtype=precision[0]), modality_config={},
                               text_prompt='original task', control_mode='temporal_ensemble',
                               obs_size=1, action_horizon=16)
    service = server.session_server_class(Upstream, Policy, behavior=dict(seed=42, checkpoint_sha256=SHA,
        output=local_noise), action_mux=local_mux)(template)
    order = []
    async def run_slot(slot, child):
        socket, robot, client = Socket(), Robot(), Client()
        client.socket = socket
        socket.client, socket.slot = client, slot
        directory = Path(child['output'])
        client._ws, client._server_metadata = client._wait_for_server()
        web = WebPolicy()
        web.policy = client
        seeds = []
        class SlotEnv(Env):
            pass
        evaluator.configure_recording(SlotEnv, steps_per_frame=1, seed=13+slot, seed_stride=stride,
            seed_everything=seeds.append, output=directory, public_task40_ids=tuple(range(301, 311)),
            paired_instance_seeds=MAPPING, aa_process=service._metadata['aa_process'])
        env = SlotEnv()
        env.env, env.policy = robot, web
        robot.task = SimpleNamespace(activity_natural_language_goal_conditions=[], _termination_config={})
        accessor = SimpleNamespace(robot=robot, shared_env=robot, object_scope={})
        state = SimpleNamespace(env_accessor=accessor)
        metric = TaskProgressMetric(accessor, state, directory, lambda: env._workbench_rollout, 4,
                                    capture_motion=True, initial_scene_valid=lambda: env._workbench_initial_scene_valid[0])
        state.metrics = [metric]
        env.instance_eval_states = [state]
        env.metric, env.budget = metric, slot_steps[slot]
        socket.env = env
        await service._handler(socket)
        assert seeds == list(range(760301+slot, 760311, stride))
        if before_seal:
            before_seal(directory)
        write(directory/'runner.json', dict(state='complete', evaluator_returncode=0, server_pid=process['pid'],
              server_start_ticks=process['start_ticks'], aa_service_sha256=binding, server_argv=policy_command(spec),
              instance_indices=[slot], num_rollouts=10//stride, evaluation_seed=13+slot,
              evaluator_argv=evaluator_command(child['eval_spec']), aa_trace_sha256=aa_trace_hashes(directory),
              source_revision=spec['source']['revision'], language=spec['language'], checkpoint_sha256=SHA,
              evaluation_data_sha256=child['eval_spec']['evaluation_data']['sha256'],
              native_json=[str(p.relative_to(directory)) for p in (directory/'json').glob('*.json')]))
    all_started = asyncio.Event()
    async def run_all():
        await asyncio.gather(*(run_slot(i, child) for i, child in enumerate(environments)))
    asyncio.run(run_all())
    if stride > 1:
        assert len(set(order[:10])) == stride
        write(root/'runner.json', dict(state='complete', parallel_environments=[
              dict(instance=j, output=c['output'], returncode=0) for j,c in enumerate(environments)]))
    job['process'].poll = lambda: 0
    status = manager._status(job)
    assert status['job_sha256'] == frozen.job_sha256
    assert describe(status)['evaluation_category'] == 'engineering'
    assert status['management']['append'] is False
    catalog = manager._native_catalog_entry(job, include_pairing=True)
    assert describe(catalog)['evaluation_category'] == 'engineering'
    assert catalog['paper_evaluation_scope'] is None
    assert not catalog['paper_terminal_records_complete'] and catalog['management']['append'] is False
    return launch if raw_receipt else frozen


def compare(a, b, instance=301, **kw):
    return action_mux_client.compare_aa_prefix(a, b, instance_id=instance, **(kw or {'through_tick': 6}))


def test_simulated_aa_with_native_receipts(tmp_path, monkeypatch):
    rng = torch.random.get_rng_state()
    a, b = (capture(tmp_path/name, monkeypatch) for name in ('a', 'b'))
    assert torch.equal(rng, torch.random.get_rng_state())
    cutoffs = dict.fromkeys(range(301, 311), 6)
    assert action_mux_client.compare_aa_prefixes(a, b, through_ticks=cutoffs) == cutoffs
    assert compare(a, b, 310, trigger_tick=4) == 3
    with pytest.raises(ValueError, match='frozen job SHA'):
        compare(a, action_mux_client.AARun(b.output, b.job_id, a.job_sha256))
    with pytest.raises(ValueError, match='terminal registry'):
        compare(a, action_mux_client.AARun(b.output, a.job_id, b.job_sha256))
    with pytest.raises(ValueError, match='independent'):
        compare(a, a)
    stream = rows(a.output/'action_mux_server/301_r0.jsonl')
    expected = torch.randn(1, 40, 132, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(42))
    assert stream[0]['aa_prefix']['noise'][0]['sha256'] == hashlib.sha256(expected.view(torch.uint8).numpy().tobytes()).hexdigest()
    assert stream[0]['observation_source_time'] is None
    assert stream[0]['a_vla'][3] == 3 and stream[0]['a_final'][3] < 2
    with pytest.raises(ValueError, match='independent'):
        compare((stream, stream), (stream, stream))
    for kw in [dict(through_tick=7), dict(through_tick=False), dict(trigger_tick=1),
               dict(through_tick=1, trigger_tick=2)]:
        with pytest.raises(ValueError):
            compare(a, b, **kw)


def test_interleaved_slots_reset_and_commit_independently(tmp_path, monkeypatch):
    a, b = (capture(tmp_path/name, monkeypatch, stride=2) for name in ('a', 'b'))
    limits = {scene: 6+(scene-301)%2 for scene in range(301, 311)}
    assert action_mux_client.compare_aa_prefixes(a, b, through_ticks=limits) == limits
    connections = set()
    for run in (a, b):
        for slot in (0, 1):
            budget = 6 + slot
            env = run.output / f'env{slot+1:02d}'
            acks = [row for r in range(5) for row in
                    rows(env/'action_mux_server'/f'{301+slot+2*r}_r{r}.jsonl')]
            applied = [row for r in range(5) for row in
                       rows(env/'action_mux_applied'/f'{301+slot+2*r}_r{r}.jsonl')]
            connection = acks[0]['connection_id']
            assert connection not in connections
            connections.add(connection)
            noise = rows(tmp_path/'noise'/f'{connection}.jsonl')
            mux = rows(tmp_path/'mux'/f'{connection}.jsonl')
            assert len(noise) == len(mux) == len(acks) == len(applied) == budget*5
            for kind in ('noise', 'mux'):
                name = f'{connection}.jsonl'
                assert (env/'action_mux_source'/kind/name).read_bytes() == (tmp_path/kind/name).read_bytes()
            for j, (n, m, ack, app) in enumerate(zip(noise, mux, acks, applied)):
                assert n['connection_id'] == m['connection_id'] == ack['connection_id'] == app['connection_id'] == connection
                assert n['request_seed'] == 42+j%budget
                assert n['reset_index'] == j//budget+1
                assert n['noise'] == ack['aa_prefix']['noise']
                assert m['dispatch_status'] == 'client_application_acknowledged'
                assert m['tick'] == app['applied_tick'] == j+1
                assert app['control_tick'] == j%budget+1
                assert m['a_final'] == app['applied_action']
    for run in (a, b):
        dest = run.output/'env01/action_mux_applied/301_r0.jsonl'
        rewrite(dest, lambda v: [r['aa_episode'].update(instance_id=302, actual_seed=MAPPING['302']) for r in v])
    with pytest.raises(ValueError, match='run 1: tick 1.*episode'):
        compare(a, b)


def rewrite(path, change):
    data = rows(path)
    change(data)
    path.write_text(''.join(json.dumps(v)+'\n' for v in data))


def test_identical_errors_do_not_validate_each_other(tmp_path, monkeypatch):
    a, b = (capture(tmp_path/name, monkeypatch) for name in ('a', 'b'))
    def corrupt(run, case):
        server_path = run.output/'action_mux_server/301_r0.jsonl'
        app_path = run.output/'action_mux_applied/301_r0.jsonl'
        def change(items, sent):
            if case == 'missing':
                del items[1]
            if case == 'duplicate':
                items.insert(3, items[2])
            for j, row in enumerate(items):
                proof = row.get('aa_prefix') or {}
                episode = row.get('aa_episode') or {}
                if case == 'relabel':
                    row['connection_id'] = 'connection-'+'1'*32
                if case == 'seed swap' and not sent:
                    episode['paired_instance_seeds'].update({'301':760302, '302':760301})
                    episode['actual_seed'] = 760302
                if case == 'reset':
                    proof['reset_index'] = 999
                if case == 'noise' and sent:
                    proof['noise'][0]['sha256'] = 'a'*64
                if case == 'TE empty' and sent:
                    proof['te_after']['slots'] = []
                if case == 'TE constant' and sent:
                    proof['te_before']['sha256'] = proof['te_after']['sha256'] = 'f'*64
                if j != 1:
                    continue
                if case == 'chain' and not sent:
                    row['measured_q_actual'][1] += .125
                if case == 'boundary':
                    row['a_final'][3] = 999
                    if not sent:
                        row['applied_action'][3] = 999
                if case == 'ack' and sent:
                    row['dispatch_status'] = 'server_sent_client_execution_unconfirmed'
                if case == 'bad noise' and sent:
                    proof['noise'][0]['shape'] = [1]
                if case == 'dtype' and sent:
                    proof['noise'][0]['dtype'] = 'torch.int32'
                if case == 'seed' and sent:
                    proof['request_seed'] = 42
                if case == 'clock' and not sent:
                    row.pop('measured_at_monotonic_ns')
                if case == 'wrong service' and sent:
                    proof['server_process']['start_ticks'] += 1
                if case == 'wrong application' and not sent:
                    row['applied_action'][0] += .125
                if case == 'wrong TE length' and sent:
                    proof['te_after']['slots'][1]['length'] = 50
                if case == 'wrong TE index' and sent:
                    proof['te_after']['slots'][1]['index'] = 0
                if case == 'clear':
                    row['clear_te'] = True
                if case == 'policy' and sent:
                    proof['checkpoint_sha256'] = 'a'*64
                if case == 'source':
                    row['source']['base'] = 'CODE'
                if case == 'prompt' and sent:
                    proof['prompt_sha256'] = 'f'*64
                if case in ('q_actual', 'a_vla', 'a_final'):
                    row[case][15] = 0
        rewrite(server_path, lambda v: change(v, True))
        rewrite(app_path, lambda v: change(v, False))
    originals = {p:p.read_bytes() for run in (a,b) for p in run.output.glob('action_mux_*/301_r0.jsonl')}
    for case, error in [('relabel', 'tick 1'), ('seed swap', 'tick 1.*episode'), ('reset', 'tick 1.*reset'),
                        ('missing', 'tick 2'), ('duplicate', 'tick 3.*duplicate'), ('chain', 'tick 3.*q_actual'),
                        ('boundary', 'tick 2.*safety'), ('ack', 'tick 2.*ACK'), ('noise', 'tick 1.*noise'),
                        ('bad noise', 'tick 2.*noise'), ('dtype', 'tick 2.*noise'), ('seed', 'tick 2.*request_seed'),
                        ('TE empty', 'tick 1.*te_after'), ('TE constant', 'tick 1.*progression'),
                        ('wrong TE length', 'tick 2.*te_after'), ('wrong TE index', 'tick 2.*te_after'),
                        ('clock', 'tick 2.*clock'), ('wrong service', 'tick 2.*server process'),
                        ('wrong application', 'tick 2.*applied_action'), ('clear', 'tick 2.*clear_te'),
                        ('source', 'tick 2.*source'), ('policy', 'tick 2.*policy'), ('prompt', 'tick 2.*prompt'),
                        ('q_actual', 'tick 2.*q_actual'), ('a_vla', 'tick 2'), ('a_final', 'tick 2')]:
        for run in (a, b):
            corrupt(run, case)
        with pytest.raises(ValueError, match='run 1: '+error):
            compare(a, b, through_tick=3)
        for path, data in originals.items():
            path.write_bytes(data)
    # Reuse the other run's actual connection id, not just an invented missing id.
    for kind in ('action_mux_server', 'action_mux_applied'):
        target = b.output/kind/'301_r0.jsonl'
        copied = rows(a.output/kind/'301_r0.jsonl')
        for item, original in zip(copied, rows(target)):
            item['connection_id'] = original['connection_id']
            if kind == 'action_mux_applied':
                item['common_motion'] = original['common_motion']
        target.write_text(''.join(json.dumps(v)+'\n' for v in copied))
    with pytest.raises(ValueError, match='run 2: tick 1.*service'):
        compare(a, b)
    for path, data in originals.items():
        path.write_bytes(data)
    for run in (a, b):
        receipt = json.loads((run.output/'json/episode-0.json').read_text())['workbench']['common_motion']
        rewrite(run.output/receipt['relative'], lambda v: v[2]['action'].__setitem__(0, 123))
    with pytest.raises(ValueError, match='common motion content'):
        compare(a, b)


@pytest.mark.parametrize('perturb,field', [('joint', 'joint_positions'), ('state', 'measured_q_actual')])
def test_first_real_difference_after_individual_checks(tmp_path, monkeypatch, perturb, field):
    a = capture(tmp_path/'a', monkeypatch)
    b = capture(tmp_path/'b', monkeypatch, perturb=perturb)
    assert compare(a, b, trigger_tick=2) == 1
    with pytest.raises(ValueError, match=f'tick 2: first difference in {field}'):
        compare(a, b)
    path = b.output/'action_mux_server/301_r0.jsonl'
    rewrite(path, lambda v: v.pop(4))
    with pytest.raises(ValueError, match='run 2: tick 5'):
        compare(a, b)


def test_failed_env_step_has_no_ack_or_application(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match='env.step failed'):
        capture(tmp_path/'a', monkeypatch, perturb='failed_step')
    assert not list((tmp_path/'a').glob('action_mux_*/*.jsonl'))
    assert not next((tmp_path/'mux').glob('*.jsonl')).read_bytes()
    assert not list((tmp_path/'a').glob('action_mux_source/*/*.jsonl'))


@pytest.mark.parametrize('fault', ['dirty', 'stall', 'wrong noise', 'wrong length', 'wrong index', 'wrong count', 'reseed'])
def test_invalid_runtime_never_records_successful_flow(fault):
    from benchmarks.b1k2026.inference.behavior_seed import install
    model = SimpleNamespace(config=SimpleNamespace(action_horizon=40, max_action_dim=132))
    wrapper = Policy(control_mode='temporal_ensemble', text_prompt='task', policy=SimpleNamespace(model=model))
    with pytest.raises(ValueError):
        install(wrapper, SHA, lambda _: None)
    original = wrapper.act
    def act(obs):
        if wrapper.step_counter == 0:
            return original(obs)
        if fault == 'stall':
            torch.randn(1)
            return torch.zeros(23)
        if fault == 'reseed':
            torch.manual_seed(5)
        if fault == 'wrong noise':
            torch.randn(1)
        result = original(obs)
        if fault == 'wrong length':
            wrapper.sequence_lengths[0, 0] = 17
        if fault == 'wrong index':
            wrapper.sequence_indices[0, 0] = 1
        if fault == 'wrong count':
            wrapper.num_active_sequences[0] = 1
        return result
    recorded = []
    wrapper.act = act
    install(wrapper, SHA, recorded.append, aa_prefix=True)
    wrapper.reset()
    obs = {'robot::proprio': np.zeros((1, 61), dtype=np.float32)}
    wrapper.act(obs)
    if fault == 'dirty':
        wrapper.reset()
        wrapper.num_active_sequences[0] = 1
    with pytest.raises(ValueError, match='TE|noise'):
        wrapper.act(obs)
    assert len(recorded) == 1


def test_service_reuse_and_same_port_replacement(tmp_path):
    from workbench.mcp.job_control import JobControl, _request_config, _preview_digest
    from workbench.mcp.workbench_client import WorkbenchError
    from benchmarks.b1k2026.inference.workbench import NativeInferenceManager
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    spec = ready_spec(tmp_path)
    process = spec['external_process']
    binding = protocol.aa_service_binding(spec)
    config = _request_config('evaluation', dict(protocol='b1k2026_websocket', task=spec['task_name'],
        policy_host=process['host'], policy_port=process['port'], gpu_index=0, model_role='self_trained',
        version='V_0_2', engineering_only=True, native_diagnostics=False, checkpoint_sha256=SHA, seed=13,
        checkpoint=PATH, instance=0, rollouts=10, use_existing_policy=True, paired_instance_seeds=MAPPING,
        action_mux=dict(enabled=True, mode='all_model')))
    with pytest.raises(WorkbenchError):
        _request_config('evaluation', dict(config, expected_aa_service_sha256=binding))

    class Inventory(JobControl):
        def __init__(self):
            self.row = dict(process, serve_spec=spec, state='ready')
        async def _rows(self, kind):
            assert kind == 'inference'
            return [self.row]

    inventory = Inventory()
    assert asyncio.run(inventory._check_policy(config)) == protocol.aa_policy_identity(spec)
    manager = SimpleNamespace(snapshot=lambda: dict(jobs=[inventory.row]))
    assert NativeInferenceManager._reusable_service(manager, dict(serve_spec=spec))['reused']
    prepared = dict(checkpoint_sha256=SHA, policy_identity=spec, aa_service_sha256=binding,
                    research_denominator_eligible=False, engineering_only=True, rollouts=10, request=config)
    def digest(plan):
        return _preview_digest('evaluation', config, dict(plan=plan))
    original = digest(prepared)
    assert digest(deepcopy(prepared)) == original
    with pytest.raises(WorkbenchError, match='engineering'):
        digest(dict(prepared, research_denominator_eligible=True))
    other = dict(process, start_ticks=process['start_ticks']+1)
    replacement = dict(spec, external_process=other)
    inventory.row = dict(other, serve_spec=replacement, state='ready')
    assert asyncio.run(inventory._check_policy(config)) == protocol.aa_policy_identity(replacement)
    replacement_binding = protocol.aa_service_binding(replacement)
    assert replacement_binding and replacement_binding != binding
    assert original != digest(dict(prepared, policy_identity=replacement, aa_service_sha256=replacement_binding))
    with pytest.raises(WorkbenchError, match='identity'):
        digest(dict(prepared, policy_identity=replacement))
    unseeded = dict(spec)
    for key in ('behavior_seed', 'behavior_seed_output', 'behavior_seed_schedule'):
        del unseeded[key]
    inventory.row = dict(other, serve_spec=unseeded, state='ready')
    assert asyncio.run(inventory._check_policy(config)) is None
    assert original != digest(dict(prepared, policy_identity=unseeded, aa_service_sha256=None))
    with pytest.raises(WorkbenchError, match='identity'):
        digest(dict(prepared, policy_identity=unseeded))

    # Exercise the real inventory check and preview against independently resolved plans.
    def preview(ready, resolved):
        from unittest.mock import AsyncMock
        control = Inventory()
        control.row = dict(ready['external_process'], serve_spec=ready, state='ready')
        plan = dict(prepared, policy_identity=resolved, aa_service_sha256=protocol.aa_service_binding(resolved))
        control._post = AsyncMock(return_value=dict(plan=plan))
        return asyncio.run(control.preview('evaluation', config))['preview_sha256']

    assert preview(spec, spec) == original
    assert preview(unseeded, unseeded) == digest(dict(prepared, policy_identity=unseeded, aa_service_sha256=None))
    for ready, resolved in ((spec, unseeded), (unseeded, spec), (spec, replacement)):
        with pytest.raises(WorkbenchError, match='A/A service changed during policy selection'):
            preview(ready, resolved)

    old = dict(policy_identity=spec)
    manager = SimpleNamespace(native_run=lambda _: (tmp_path, old), policy_resolver=lambda *_: inventory.row)
    with pytest.raises(ValueError, match='no resume'):
        B1K2026EvaluationMixin._native_resume(manager, dict(resume_from='prior', policy_port=5591))
    meta = dict(aa_prefix=True, aa_process={k: process[k] for k in ('pid','start_ticks')},
        behavior_seed=42, behavior_seed_schedule=server.BEHAVIOR_SEED_SCHEDULE,
        action_mux_settings=server.validate_action_mux_settings('all_model'),
        action_mux_per_step_required=True, action_mux_application_ack_required=True)
    evaluator._check_aa_process(meta, meta['aa_process'])
    for changed in ({}, dict(meta, aa_process=other), dict(meta, behavior_seed=43)):
        with pytest.raises(RuntimeError, match='process'):
            evaluator._check_aa_process(changed, meta['aa_process'])
    with pytest.raises(RuntimeError):
        evaluator._check_aa_process(meta, None)


@pytest.mark.parametrize('client,applied', [(torch.float32, torch.float32), (torch.float64, torch.float64),
                                             (torch.float32, torch.float64)])
def test_exact_native_client_and_applied_precision(tmp_path, monkeypatch, client, applied):
    a, b = (capture(tmp_path/name, monkeypatch, precision=(torch.float64, client, applied)) for name in ('a', 'b'))
    assert compare(a, b) == 6
    for run in (a, b):
        path = run.output/'action_mux_applied/301_r0.jsonl'
        second = rows(path)[1]
        assert second['applied_action'] == torch.tensor(second['a_final'], dtype=client).to(applied).tolist()
        if client == torch.float32:
            assert second['applied_action'] != second['a_final']
        def change(steps):
            value = torch.tensor(steps[1]['applied_action'][0], dtype=applied)
            steps[1]['applied_action'][0] = torch.nextafter(value, torch.ones_like(value)).item()
        rewrite(path, change)
    with pytest.raises(ValueError, match='tick 2.*applied_action'):
        compare(a, b)


def test_remote_process_is_verified_and_bound_without_a_live_host(tmp_path, monkeypatch):
    spec = ready_spec(tmp_path)
    verifier = dict(ssh_host='fixture@localhost', source=spec['adapter_source'], project=str(tmp_path))
    remote = dict(spec, external_verifier=verifier)
    assert protocol.aa_policy_identity(remote) == protocol.aa_policy_identity(spec)
    assert protocol.aa_service_binding(remote) != protocol.aa_service_binding(spec)
    assert protocol.aa_policy_identity(remote)['policy']['behavior_seed'] == 42
    assert protocol.aa_policy_identity(remote)['external'] == spec['external_process']
    with pytest.raises(ValueError):
        protocol.aa_service_binding(dict(remote, external_verifier=dict(verifier, source='/changed')))
    a, b = (capture(tmp_path/name, monkeypatch, remote=True,
                    precision=(torch.float64, torch.float32, torch.float32)) for name in ('a','b'))
    assert compare(a, b) == 6
    connection = rows(b.output/'action_mux_server/301_r0.jsonl')[0]['connection_id']
    for directory in ('noise', 'mux'):
        original = tmp_path/directory/f'{connection}.jsonl'
        archived = b.output/'action_mux_source'/directory/original.name
        assert archived.read_bytes() == original.read_bytes()
    rewrite(b.output/'action_mux_source/noise'/f'{connection}.jsonl',
            lambda data: data[1]['noise'][0].update(sha256='f'*64))
    with pytest.raises(ValueError, match='run 2: tick 2.*service noise'):
        compare(a, b)


def test_missing_ack_original_and_corrupt_offset_are_unverifiable(tmp_path, monkeypatch):
    a, b = (capture(tmp_path/name, monkeypatch) for name in ('a', 'b'))
    wire = rows(b.output/'action_mux_applied/301_r0.jsonl')[0]
    committed = rows(b.output/'action_mux_server/301_r0.jsonl')[0]
    source = b.output/'action_mux_source'
    name = wire['connection_id']+'.jsonl'
    def packet(kind):
        line = (source/kind/name).read_bytes().splitlines(keepends=True)[0]
        return dict(line=line.decode(), offset=0, sha256=hashlib.sha256(line).hexdigest())
    packets = dict(noise=packet('noise'), mux=packet('mux'))
    packets['noise']['offset'] = 1
    with pytest.raises(ValueError, match='offset'):
        action_mux_client.archive_aa_records(tmp_path/'invalid-offset', dict(committed, aa_records=packets), wire)
    packets['noise'].update(offset=0, sha256='a'*64)
    with pytest.raises(ValueError, match='identity'):
        action_mux_client.archive_aa_records(tmp_path/'invalid-digest', dict(committed, aa_records=packets), wire)
    (source/'noise'/name).write_bytes(b'')
    with pytest.raises(ValueError, match='run 2: tick 1: missing'):
        compare(a, b)


def transplant_ack(source, target, original, dest):
    acks = rows(source/'action_mux_server'/original)[:6]
    (target/'action_mux_server'/dest).write_text(''.join(json.dumps(row)+'\n' for row in acks))
    def sync(records):
        for ack, row in zip(acks, records):
            row.update(connection_id=ack['connection_id'], tick=ack['tick'], applied_tick=ack['tick'],
                       aa_noise_sha256=ack['aa_record_sha256']['noise'])
    rewrite(target/'action_mux_applied'/dest, sync)


@pytest.mark.parametrize('case', ['replay', 'cross-slot', 'same-length', 'tail'])
def test_resealed_whole_job_errors(tmp_path, monkeypatch, case):
    def corrupt(directory):
        if directory.name != 'env01':
            return
        if case == 'replay':
            transplant_ack(directory, directory, '301_r0.jsonl', '303_r1.jsonl')
        elif case in ('cross-slot', 'same-length') and directory.parent.name == 'b':
            source = tmp_path/'a/env02'
            for file in source.glob('action_mux_source/*/*.jsonl'):
                dest = directory/file.relative_to(source)
                next(dest.parent.glob('*.jsonl')).rename(dest)
                dest.write_bytes(file.read_bytes())
            for r in range(5):
                transplant_ack(source, directory, f'{302+2*r}_r{r}.jsonl', f'{301+2*r}_r{r}.jsonl')
        elif case == 'tail':
            for file in directory.glob('action_mux_source/*/*.jsonl'):
                with file.open('ab') as stream:
                    stream.write(file.read_bytes().splitlines(keepends=True)[-1])
    budgets = (6, 6) if case == 'same-length' else (6, 7)
    a, b = (capture(tmp_path/name, monkeypatch, stride=2, remote=True, before_seal=corrupt, slot_steps=budgets)
            for name in ('a', 'b'))
    expected = {'replay': 'tick 1.*reset.*303', 'cross-slot': 'tick 1.*cumulative.*303',
                'tail': 'extra service', 'same-length': 'independent slot connection'}
    with pytest.raises(ValueError, match=expected[case]):
        action_mux_client.compare_aa_prefixes(a, b, through_ticks=dict.fromkeys(range(301, 311), 6))


@pytest.mark.parametrize('perturb, expected', [
    ('object', 'before first tick: first difference in initial_scene'),
    ('pose', 'tick 2: first difference in robot_pose'),
    ('eef', 'tick 2: first difference in eef_world_m'),
    ('missing pose', 'run 2: tick 2: .*robot_pose'),
])
def test_physical_prefix(tmp_path, monkeypatch, perturb, expected):
    a = capture(tmp_path/'a', monkeypatch)
    b = capture(tmp_path/'b', monkeypatch, perturb=perturb)
    if perturb != 'object':
        assert compare(a, b, through_tick=1) == 1
    with pytest.raises(ValueError, match=expected):
        compare(a, b, through_tick=2)


def test_nan_in_unused_flow_padding(monkeypatch):
    from benchmarks.b1k2026.inference.behavior_seed import install
    original = torch.randn
    def draw(*args, **kwargs):
        result = original(*args, **kwargs)
        result[0, 39, 131] = float('nan')
        return result
    monkeypatch.setattr(torch, 'randn', draw)
    model = SimpleNamespace(config=SimpleNamespace(action_horizon=40, max_action_dim=132))
    wrapper = Policy(control_mode='temporal_ensemble', text_prompt='task', policy=SimpleNamespace(model=model))
    recorded = []
    install(wrapper, SHA, recorded.append, aa_prefix=True)
    wrapper.reset()
    rng = torch.random.get_rng_state()
    with pytest.raises(ValueError, match='noise'):
        wrapper.act({'robot::proprio': np.zeros((1, 61), dtype=np.float32)})
    assert not recorded and torch.randn is draw and torch.equal(torch.random.get_rng_state(), rng)


def test_whole_job_from_two_original_launch_receipts(tmp_path, monkeypatch):
    from collections import Counter
    compare_jobs = action_mux_client.compare_aa_prefixes
    a, b = (capture(tmp_path/name, monkeypatch, stride=2, remote=True, raw_receipt=True,
                    precision=(torch.float64, torch.float32, torch.float32)) for name in ('a', 'b'))
    limits = {i: i % 6 + 1 for i in range(301, 311)}
    for invalid in (dict(limits, extra=1), {301: 1}, {**limits, 302: False}, {**limits, 301: 7}):
        with pytest.raises(ValueError, match='cutoff'):
            compare_jobs(a, b, through_ticks=invalid)
    for key in ('id', 'output', 'job_sha256', 'checkpoint_sha256', 'aa_service_sha256',
                'research_denominator_eligible', 'engineering_only'):
        broken = dict(a)
        del broken[key]
        with pytest.raises(ValueError, match=key):
            compare_jobs(broken, b, through_ticks=limits)
    with pytest.raises(ValueError, match='native launch receipt'):
        compare_jobs(dict(a, aa_service_sha256='f'*64), b, through_ticks=limits)
    counts = Counter()
    original = Path.open
    def count(path, *args, **kwargs):
        if any(part.startswith('action_mux_') for part in path.parts) or path.name == 'initial-scene-checks.jsonl':
            counts[path] += 1
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', count)
    assert compare_jobs(a, b, through_ticks=limits) == limits
    # 2 jobs x 2 slots x (2 session sources + 5 ACK + 5 applied + 1 scene file).
    assert len(counts) == 52 and set(counts.values()) == {1}


@pytest.mark.parametrize('case,reason', [
    ('noise head', 'service noise'), ('mux tail', 'missing'), ('extra ACK', 'extra ACK'),
    ('missing applied', 'missing'), ('orphan', 'unmatched'), ('scene reset', 'scene reset'),
    ('extra slot', 'slot inventory'),
    ('missing objects', 'initial scene objects'), ('invalid position', 'initial scene tolerance'),
])
def test_unselected_slot_must_also_be_complete(tmp_path, monkeypatch, case, reason):
    def corrupt(directory):
        if directory.name != 'env02':
            return
        if case == 'noise head':
            path = next(directory.glob('action_mux_source/noise/*.jsonl'))
            path.write_bytes(path.read_bytes().split(b'\n', 1)[1])
        elif case == 'mux tail':
            path = next(directory.glob('action_mux_source/mux/*.jsonl'))
            path.write_bytes(b''.join(path.read_bytes().splitlines(keepends=True)[:-1]))
        elif case == 'extra ACK':
            rewrite(directory/'action_mux_server/310_r4.jsonl', lambda v: v.append(v[-1]))
        elif case == 'missing applied':
            rewrite(directory/'action_mux_applied/310_r4.jsonl', lambda v: v.pop())
        elif case == 'extra slot':
            write(directory.parent/'env03/runner.json', dict(state='complete'))
        elif case == 'orphan':
            path = next(directory.glob('action_mux_source/mux/*.jsonl'))
            path.with_name('connection-'+uuid4().hex+'.jsonl').write_bytes(path.read_bytes())
        else:
            def change(events):
                check = events[-1]['checks'][0]
                if case == 'scene reset':
                    events[-1]['attempt'] = 2
                elif case == 'missing objects':
                    check['objects'].popitem()
                else:
                    obj = next(iter(check['objects'].values()))
                    obj['observed'][1] = obj['position_error_m'] = .06
            rewrite(directory/'initial-scene-checks.jsonl', change)
    a, b = (capture(tmp_path/name, monkeypatch, stride=2, before_seal=corrupt) for name in ('a', 'b'))
    with pytest.raises(ValueError, match=reason):
        compare(a, b, 301, through_tick=1)
