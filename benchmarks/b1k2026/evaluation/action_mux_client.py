"""Client-side proof and exact-tick alignment for opt-in Action Mux runs.

Receiving a WebSocket action is not proof that an environment applied it.  The
evaluator calls this journal only after its native ``env.step`` returns.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping


class ActionMuxApplyJournal:
    """Validate one outstanding server response and commit it after apply."""

    def __init__(self) -> None:
        self.connection_id: str | None = None
        self.last_tick: int | None = None
        self.pending: dict[str, Any] | None = None

    def receive(self, wire: Mapping[str, Any]) -> dict[str, Any]:
        if self.pending is not None:
            raise ValueError("previous Action Mux tick has no successful environment application")
        if not isinstance(wire, Mapping):
            raise ValueError("Action Mux response metadata must be an object")
        connection_id = wire.get("connection_id")
        tick = wire.get("tick")
        if not isinstance(connection_id, str) or not connection_id:
            raise ValueError("Action Mux response is missing connection_id")
        if type(tick) is not int or tick < 1:
            raise ValueError("Action Mux response tick must be a positive integer")
        expected = 1 if self.connection_id != connection_id else (self.last_tick or 0) + 1
        if tick != expected:
            raise ValueError(f"Action Mux response tick out of order: expected {expected}, got {tick}")
        for name in ("a_final", "source", "clear_te"):
            if name not in wire:
                raise ValueError(f"Action Mux response is missing {name}")
        self.pending = dict(wire)
        return self.pending

    def commit_applied(self, connection_id: str, applied_tick: int) -> None:
        if self.pending is None:
            raise ValueError("no pending Action Mux response to confirm")
        if (self.pending.get("connection_id") != connection_id
                or self.pending.get("tick") != applied_tick):
            raise ValueError("applied Action Mux tick does not match pending response")
        self.connection_id = connection_id
        self.last_tick = applied_tick
        self.pending = None


def _plain(value: Any) -> Any:
    """Convert numpy/torch-like values into JSON-compatible values."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def archive_action_mux_attempt(output: str | Path, stem: str) -> None:
    """Keep interrupted stage receipts separate from the restarted attempt."""
    import uuid
    root = Path(output)
    token = uuid.uuid4().hex
    for folder in ('action_mux_applied', 'action_mux_server'):
        path = root / folder / (stem + '.jsonl')
        if path.exists():
            interrupted = root / 'interrupted'
            interrupted.mkdir(exist_ok=True)
            path.rename(interrupted / (stem + '-' + folder + '-' + token + '.jsonl'))


def append_action_mux_applied(path: str | Path, wire: Mapping[str, Any], *,
                              monotonic_ns: int, measured_q_actual: Any,
                              measured_at_monotonic_ns: int,
                              control_tick: int | None = None,
                              applied_action: Any | None = None) -> dict[str, Any]:
    """Append one post-``env.step`` receipt; caller commits the journal after all envs."""
    row = dict(wire)
    row.update(
        event="action_mux_applied",
        applied_tick=wire["tick"],
        client_monotonic_ns=int(monotonic_ns),
        control_tick=control_tick,
        measured_q_actual=_plain(measured_q_actual),
        measured_at_monotonic_ns=int(measured_at_monotonic_ns),
    )
    if applied_action is not None:
        row["applied_action"] = _plain(applied_action)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
    return row


def align_action_mux_records(server_records: Iterable[Mapping[str, Any]],
                             applied_records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Join records by exact connection/tick, rejecting gaps, duplicates and reordering."""
    server = list(server_records)
    applied = list(applied_records)
    if len(server) != len(applied):
        raise ValueError(f"Action Mux tick count mismatch: server={len(server)}, applied={len(applied)}")

    def key(row: Mapping[str, Any], tick_field: str) -> tuple[str, int]:
        connection_id = row.get("connection_id")
        tick = row.get(tick_field)
        if not isinstance(connection_id, str) or not connection_id:
            raise ValueError("Action Mux record is missing connection_id")
        if type(tick) is not int or tick < 1:
            raise ValueError(f"Action Mux record has invalid {tick_field}")
        return connection_id, tick

    server_keys = [key(row, "tick") for row in server]
    applied_keys = [key(row, "applied_tick") for row in applied]
    if len(set(server_keys)) != len(server_keys) or len(set(applied_keys)) != len(applied_keys):
        raise ValueError("duplicate Action Mux connection/tick record")
    for rows, keys, label in ((server, server_keys, "server"), (applied, applied_keys, "applied")):
        for index in range(1, len(keys)):
            previous, current = keys[index - 1], keys[index]
            if current[0] != previous[0] or current[1] != previous[1] + 1:
                raise ValueError(f"{label} Action Mux ticks are missing or out of order")
    if server_keys != applied_keys:
        raise ValueError("server and applied Action Mux ticks do not align exactly")
    for sent, actual in zip(server, applied):
        if sent.get("rule_detail") != actual.get("rule_detail"):
            raise ValueError("Action Mux server/application rule_detail differs")
    return [dict(server=server_row, applied=applied_row)
            for server_row, applied_row in zip(server, applied)]


def _aa_step(sent, actual, tick, previous):
    """Validate one ACK/application pair before comparing independent runs."""
    from .full_scene_protocol import PAIRED_TASK40_INSTANCE_IDS, MAX_RESET_ATTEMPTS, validate_paired_instance_seeds
    from ..inference.behavior_seed import AA_CHECKPOINT, validate_flow_noise

    def digest(value):
        return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)

    align_action_mux_records([sent], [actual])
    _require(sent.get('dispatch_status') == 'client_application_acknowledged'
            and actual.get('event') == 'action_mux_applied', 'ACK')
    _require(type(actual.get('control_tick')) is int and actual['control_tick'] == tick
             and type(actual['tick']) is int and actual['tick'] == sent['tick'], 'control_tick')
    _require(sent.get('clear_te') is False and actual.get('clear_te') is False, 'clear_te')
    groups = ('base','torso','left_arm','right_arm','left_gripper','right_gripper')
    _require(sent.get('source') == actual.get('source') == dict.fromkeys(groups, 'MODEL')
            and sent.get('rule_reason') == actual.get('rule_reason') == 'model_direct', 'source')
    measured, applied = actual.get('measured_at_monotonic_ns'), actual.get('client_monotonic_ns')
    _require(type(measured) is int and type(applied) is int and 0 < measured <= applied, 'client clock')
    _require(actual.get('measured_state_source') == 'post_env_step_robot_proprioception', 'post-step state')
    episode = actual.get('aa_episode') or {}
    instance, rollout, stride = (episode.get(k) for k in ('instance_id', 'rollout_id', 'seed_stride'))
    seeds = validate_paired_instance_seeds(PAIRED_TASK40_INSTANCE_IDS, episode.get('paired_instance_seeds'))
    _require(all(type(episode.get(k)) is int for k in ('instance_id', 'rollout_id', 'seed_stride',
                'startup_seed', 'reset_attempt', 'actual_seed'))
            and 0 <= episode['startup_seed'] < 2**32 and 1 <= episode['reset_attempt'] <= MAX_RESET_ATTEMPTS
            and stride in (1, 2, 4) and rollout >= 0 and 0 <= instance - 301 - rollout * stride < stride
            and episode['actual_seed'] == seeds.get(str(instance)), 'episode')
    proof = sent.get('aa_prefix') or {}
    _require(proof.get('checkpoint_sha256') == AA_CHECKPOINT
            and proof.get('control_mode') == 'temporal_ensemble' and digest(proof.get('prompt_sha256')), 'policy')
    _require(proof['raw_shape'] == [1, 61] and proof['raw_dtype'] in ('float32', 'torch.float32')
             and proof['action_shape'] == [1, 23], 'raw state/action layout')
    _require(type(proof.get('control_tick')) is int and proof['control_tick'] == tick-1, 'policy control_tick')
    _require(type(proof.get('base_seed')) is int and type(proof.get('request_seed')) is int
             and proof['base_seed'] == 42 and proof['request_seed'] == 42 + tick-1, 'request_seed')
    _require(type(proof.get('reset_index')) is int and proof['reset_index'] == rollout + 1
            and type(episode.get('policy_resets')) is int and episode['policy_resets'] == 1, 'reset')
    noise = proof.get('noise')
    validate_flow_noise(noise)
    _require(noise[0]['initial_seed'] == proof['request_seed'], 'actual noise seed')
    for key, completed in (('te_before', tick-1), ('te_after', tick)):
        state = proof[key]
        slots = state['slots']
        n = min(5, completed)
        _require(digest(state['sha256']) and len(slots) == n and all(
            slot['index'] == n-j and slot['length'] == 16 and digest(slot['sha256'])
            for j, slot in enumerate(slots)), key)
    before, after = proof['te_before'], proof['te_after']
    _require(before['sha256'] != after['sha256'] and
            [v['sha256'] for v in before['slots'][-4:]] ==
            [v['sha256'] for v in after['slots'][:-1]], 'te_after progression')
    started = proof.get('started_unix')
    _require(type(started) in (int, float) and math.isfinite(started) and started > 0, 'policy clock')
    received, committed = sent.get('observation_received_monotonic'), sent.get('time_monotonic')
    _require(all(type(x) in (int, float) and math.isfinite(x) for x in (received, committed))
            and 0 < received <= committed, 'server clock')
    if previous:
        old, prior = previous
        _require(sent['connection_id'] == old['connection_id'] and sent['tick'] == old['tick']+1, 'connection/tick')
        _require(episode == prior['aa_episode'], 'episode')
        _require(measured > prior['client_monotonic_ns'], 'client clock')
        _require(received >= old['time_monotonic'], 'server clock')
        _require(prior['measured_q_actual'] == actual.get('q_actual'), 'measured_q_actual -> q_actual')
        last = old['aa_prefix']['noise'][0]
        _require(noise[0]['sha256'] != last['sha256'] and noise[0]['dtype'] == last['dtype']
                and noise[0]['device'] == last['device'], 'repeated or inconsistent noise')
        _require(proof['reset_index'] == old['aa_prefix']['reset_index'], 'reset')
        _require(proof['te_before'] == old['aa_prefix']['te_after'], 'te_before')
        _require(proof['prompt_sha256'] == old['aa_prefix']['prompt_sha256'], 'prompt')
    fields = dict(episode=episode, prompt=proof['prompt_sha256'], reset=proof['reset_index'],
                  noise=noise, te_before=proof['te_before'], te_after=proof['te_after'])
    for key, width in (('q_actual',61), ('a_vla',23), ('a_final',23), ('measured_q_actual',61)):
        v = actual.get(key)
        _require(_vector(v, width) and (key == 'measured_q_actual' or sent.get(key) == v), key)
        fields[key] = v
    _require(actual.get('left_gripper_opening') == fields['measured_q_actual'][24:26]
             and actual.get('right_gripper_opening') == fields['measured_q_actual'][49:51],
             'measured_q_actual gripper channels')
    from ..inference.action_safety import clamp_position_targets
    import numpy as np
    dtypes = {'torch.float32': np.float32, 'torch.float64': np.float64}
    _require(all(value in dtypes for value in (proof['action_dtype'], actual['client_action_dtype'],
                                              actual['applied_action_dtype'])), 'native action dtype')
    model = np.asarray(fields['a_vla'], dtype=dtypes[proof['action_dtype']])
    safe, _ = clamp_position_targets(model)
    _require(model.tolist() == fields['a_vla'] and safe.tolist() == fields['a_final'], 'a_vla -> a_final safety')
    # Match the actual wire -> decoded client -> env.step casts exactly.
    decoded = safe.astype(dtypes[actual['client_action_dtype']])
    applied_action = decoded.astype(dtypes[actual['applied_action_dtype']])
    _require(decoded.tolist() == actual['client_action'] and applied_action.tolist() == actual['applied_action'],
             'applied_action conversion')
    fields['raw_dtype'] = proof['raw_dtype']
    fields['action_dtype'] = proof['action_dtype']
    for key in ('client_action_dtype', 'applied_action_dtype', 'client_action', 'applied_action'):
        fields[key] = actual[key]
    return fields


@dataclass(frozen=True)
class AARun:
    """Supply the independently registered output, job id and frozen launch SHA."""
    output: Path
    job_id: str
    job_sha256: str


def _aa_source_rows(committed):
    from ..inference.server import BEHAVIOR_SEED_SCHEDULE
    return dict(noise=dict(committed['aa_prefix'], connection_id=committed['connection_id'],
                           behavior_seed_schedule=BEHAVIOR_SEED_SCHEDULE),
                mux={k: v for k, v in committed.items() if k not in ('aa_prefix', 'aa_record_sha256')})


def archive_aa_records(output, committed, wire):
    """Mirror original service bytes, never reconstruct them from the client streams."""
    committed = dict(committed)
    records = committed.pop('aa_records')
    connection = committed['connection_id']
    _require(re.fullmatch(r'connection-[0-9a-f]{32}', connection)
             and connection == wire['connection_id'] and committed['tick'] == wire['tick']
             and records['noise']['sha256'] == wire['aa_noise_sha256'], 'service record identity')
    hashes = {}
    for name, expected in _aa_source_rows(committed).items():
        packet = records[name]
        line = packet['line'].encode()
        hashes[name] = hashlib.sha256(line).hexdigest()
        _require(hashes[name] == packet['sha256'] and line.endswith(b'\n')
                 and line.count(b'\n') == 1 and json.loads(line) == expected, 'service '+name+' readback')
        path = Path(output)/'action_mux_source'/name/(connection+'.jsonl')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('ab') as stream:
            _require(type(packet['offset']) is int and stream.tell() == packet['offset'], 'service log offset')
            stream.write(line)
    return dict(committed, aa_record_sha256=hashes)


def _sealed_rows(directory, relative, hashes, *, source=False):
    # Exhaust each journal exactly once, checking the same bytes we decoded.
    digest = hashlib.sha256()
    with (directory/relative).open('rb') as stream:
        for line in stream:
            digest.update(line)
            _require(line.endswith(b'\n'), 'incomplete journal line '+relative)
            row = json.loads(line)
            _require(isinstance(row, dict), 'journal row '+relative)
            yield (row, hashlib.sha256(line).hexdigest()) if source else row
        if not stream.tell():
            raise ValueError('missing journal rows '+relative)
    _require(hashes.pop(relative) == digest.hexdigest(), 'runner archive SHA '+relative)


def _require(ok, field):
    if not ok:
        raise ValueError('unverifiable ' + field)


def _aa_job(run):
    from workbench.artifacts.episode_diagnostics import _grouped_registered_job
    from workbench.artifacts.episodes import native_rows
    from .full_scene_protocol import validate_aa_evaluation, aa_service_binding
    from ..inference.behavior_seed import AA_CHECKPOINT, AA_RUN
    receipt = run if isinstance(run, Mapping) else None
    if receipt is not None:
        run = AARun(Path(receipt['output']), receipt['id'], receipt['job_sha256'])
    _require(isinstance(run, AARun) and isinstance(run.job_id, str) and run.job_id.strip(),
             'independent job identity (streams alone are insufficient)')
    root = Path(run.output).resolve(strict=True)
    _require(hashlib.sha256((root/'job.json').read_bytes()).hexdigest() == run.job_sha256,
             'frozen job SHA')
    terminal = json.loads((root/'evaluation.json').read_text())
    metrics = terminal['metrics']
    _require(terminal['state'] == 'complete' and terminal['research_denominator_eligible'] is False
             and terminal['workbench_job_id'] == run.job_id and terminal['job_sha256'] == run.job_sha256
             and not terminal.get('engineering_smoke')
             and terminal['checkpoint_id'] == AA_RUN + '__step020000'
             and terminal['checkpoint_sha256'] == AA_CHECKPOINT and terminal['task_id'] == 40
             and sorted(m['instance_id'] for m in metrics) == list(range(301, 311)), 'terminal registry')
    key = terminal['native_episode_keys'][0]
    _, plan, _ = _grouped_registered_job(root, dict(key='native:'+key), run.job_id)
    req, policy = plan['request'], plan['policy_identity']
    binding = aa_service_binding(policy)
    if receipt is not None:
        _require(receipt['aa_service_sha256'] == binding and receipt['checkpoint_sha256'] == AA_CHECKPOINT
                 and receipt['engineering_only'] is True and receipt['research_denominator_eligible'] is False,
                 'native launch receipt')
    _require(binding and plan['aa_service_sha256'] == binding and plan['rollouts'] == 10
             and plan['version'] == 'V_0_2' and not plan.get('engineering_smoke')
             and plan['research_denominator_eligible'] is False and plan['engineering_only'] is True
             and plan['task_id'] == 'make_microwave_popcorn' and plan['rtc'] is False
             and plan['seed'] == req.get('seed', 0) and req['checkpoint_sha256'] == AA_CHECKPOINT
             and req['checkpoint'] == policy['checkpoint']['path']
             and req['policy_host'] == policy['external_process']['host'] and req['policy_port'] == policy['port']
             and plan['control_mode'] == 'temporal_ensemble' and not plan.get('resume_history')
             and not plan.get('stage_protocol'), 'full A/A engineering job')
    gpus = validate_aa_evaluation(req, policy, stage=False, continuation=None)
    stride = len(gpus)
    children = plan.get('parallel_environments') or []
    _require(len(children) == (stride if stride > 1 else 0), 'slot count')
    expected = {root/f'env{j+1:02d}' for j in range(len(children))}
    _require({p for p in root.glob('env[0-9]*') if p.is_dir()} == expected
             and not (children and any(root.glob('action_mux_*/*.jsonl')))
             and not (children and any(root.glob('action_mux_source/*/*.jsonl'))), 'slot inventory')
    if children:
        summary = json.loads((root/'runner.json').read_text())
        _require(summary['state'] == 'complete' and summary['parallel_environments'] == [
            dict(instance=j, output=str(root/f'env{j+1:02d}'), returncode=0)
            for j in range(stride)], 'parallel runner slots')
    rows = native_rows(dict(terminal, task_id=plan['task_id'], native_metrics=metrics))
    return run, root, plan, gpus, {row['instance_id']: row for row in rows}


def _aa_slot(root, plan, gpus, slot):
    from .full_scene_protocol import aa_service_binding
    from ..inference.behavior_seed import AA_CHECKPOINT
    from .runner import evaluator_command, policy_command
    req, policy, binding = plan['request'], plan['policy_identity'], plan['aa_service_sha256']
    stride = len(gpus)
    children = plan.get('parallel_environments') or []
    env = plan['evaluator'] if not children else children[slot]['eval_spec']
    directory = root if not children else root/f'env{slot+1:02d}'
    quota = 10 // stride + int(slot < 10 % stride)
    startup = (req.get('seed', 0) + slot) % 2**32
    mapping = req['paired_instance_seeds']
    _require(env['output'] == str(directory) and env['instance_indices'] == [slot]
             and env['num_rollouts'] == quota and env['seed_stride'] == stride and env['seed'] == startup
             and env['paired_instance_seeds'] == mapping and env['env']['CUDA_VISIBLE_DEVICES'] == str(gpus[slot])
             and (not children or (children[slot]['instance'] == slot and children[slot]['output'] == str(directory)
                  and aa_service_binding(children[slot]['serve_spec']) == binding)), 'slot/rollout allocation')
    process = policy['external_process']
    runner = json.loads((directory/'runner.json').read_text())
    data = env['evaluation_data']
    data_bytes = json.dumps({k:v for k,v in data.items() if k != 'sha256'},
                            sort_keys=True, separators=(',', ':')).encode()
    _require(hashlib.sha256(data_bytes).hexdigest() == data['sha256']
             and data['protocol'] == 'public_test' and data['task_id'] == 40, 'evaluation data')
    argv = env['argv']
    for flag, value in {'--instance-indices': slot, '--num-rollouts': quota, '--num-envs': 1,
                        '--output-dir': directory, '--mode': 'public_test', '--task-name': plan['task_id'],
                        '--host': process['host'], '--port': process['port']}.items():
        _require(argv.count(flag) == 1 and argv[argv.index(flag)+1] == str(value), 'evaluator '+flag)
    _require(runner['state'] == 'complete' and runner['evaluator_returncode'] == 0
             and runner['server_pid'] == process['pid'] and runner['server_start_ticks'] == process['start_ticks']
             and runner['aa_service_sha256'] == binding and runner['server_argv'] == policy_command(policy)
             and runner['evaluator_argv'] == evaluator_command(env)
             and runner['instance_indices'] == [slot] and runner['num_rollouts'] == quota
             and runner['evaluation_seed'] == startup and runner['source_revision'] == policy['source']['revision']
             and runner['language'] == policy['language'] and runner['checkpoint_sha256'] == AA_CHECKPOINT
             and runner['evaluation_data_sha256'] == data['sha256'] and data['instance_index'] == slot
             and len(runner['native_json']) == len(set(runner['native_json'])) == quota, 'native runner')
    journals = {file.relative_to(directory).as_posix()
                for pattern in ('action_mux_source/*/*.jsonl', 'action_mux_server/*.jsonl',
                                'action_mux_applied/*.jsonl', 'json/*.json', 'initial-scene-checks.jsonl')
                for file in directory.glob(pattern)}
    _require(journals == set(runner['aa_trace_sha256']), 'runner archive inventory')
    conditions = dict(source=policy['source'], adapter=policy['adapter_source'], data=data,
                      host=process['host'], verifier=policy.get('external_verifier'),
                      task_protocol=plan['evaluation_protocol'], video_steps=env['video_steps_per_render'],
                      gpus=gpus, language=policy['language'])
    return directory, runner, conditions


def _vector(values, width):
    return (isinstance(values, list) and len(values) == width
            and all(type(x) in (int, float) and math.isfinite(x) for x in values))


def _initial_scene(scenes, episode):
    from .full_scene_protocol import PROTOCOL, MAX_RESET_ATTEMPTS, POSITION_TOLERANCE_M, position_error
    from .task40_predicates import OBJECTS
    rollout, instance = episode['rollout_id'], episode['instance_id']
    start = next(scenes, None)
    _require(start and start['protocol'] == PROTOCOL and start['event'] == 'rollout'
             and start['rollout_id'] == rollout and start['instance_ids'] == [instance]
             and type(start['seed']) is int and start['seed'] == episode['actual_seed']
             and start['seed_mode'] == 'paired_public_instance', 'scene rollout')
    for attempt in range(1, MAX_RESET_ATTEMPTS + 1):
        scene = next(scenes, None)
        _require(scene and scene['protocol'] == PROTOCOL and scene['event'] == 'initial_scene'
                 and type(scene['rollout_id']) is int and type(scene['attempt']) is int
                 and scene['rollout_id'] == rollout and scene['attempt'] == attempt
                 and len(scene['checks']) == 1, 'scene reset')
        check = scene['checks'][0]
        objects = check['objects']
        _require(check['instance_id'] == instance and check['env_index'] == 0
                 and set(objects) == {OBJECTS['microwave'], OBJECTS['bag']}, 'initial scene objects')
        positions = {}
        passed = True
        for name, obj in objects.items():
            target, observed = obj['expected'], obj['observed']
            _require(_vector(target, 3) and _vector(observed, 3), 'initial scene position')
            error = position_error(target, observed)
            _require(error == obj['position_error_m'], 'initial scene error')
            positions[name] = (target, observed)
            passed = passed and error <= POSITION_TOLERANCE_M
        _require(passed is check['passed'] is scene['passed'], 'initial scene tolerance')
        if passed:
            return attempt, positions
    raise ValueError('no valid initial scene')


def _motion_state(sample):
    from .spatial_truth import pose
    def physical_pose(value):
        p, q = value['position'], value['quaternion']
        _require(_vector(p, 3) and _vector(q, 4), 'common_motion pose')
        return pose((p, q))

    state = {}
    for key in ('joint_positions', 'joint_velocities'):
        _require(_vector(sample[key], 28), 'common_motion '+key)
        state[key] = sample[key]
    state['robot_pose'] = physical_pose(sample['robot_pose'])
    eef = sample['eef_world_m']
    _require(set(eef) == {'left', 'right'} and all(_vector(p, 3) for p in eef.values()), 'eef_world_m')
    state['eef_world_m'] = eef
    # Additional native measurements are optional. Exclude metadata and file paths.
    spatial = sample.get('spatial_truth', {})
    if 'robot_pose' in spatial:
        _require(physical_pose(spatial['robot_pose']) == state['robot_pose'], 'robot_pose readback')
    for key in ('eef_poses', 'targets'):
        state[key] = {name: physical_pose(value) for name, value in spatial.get(key, {}).items()}
    state['joint_names'] = spatial.get('joint_names')
    interaction = spatial.get('task40_interaction', {})
    state['task40_interaction'] = {k: interaction[k] for k in (
        'open', 'inside', 'on_bar', 'toggled_on', 'held', 'grasp_unknown', 'door_angle_rad',
        'door_fraction', 'microwave_held_by_arm', 'bag_held_by_arm') if k in interaction}
    return state


def _slot_prefix(root, plan, gpus, slot, rows, cutoffs, connections, tokens):
    """A native session has one connection, one pair of logs and a cumulative Mux tick."""
    from workbench.artifacts.episode_diagnostics import (
        _full_result_binding, _require_full_validity, _validated_common_motion)
    from ..contracts import file_sha256
    directory, runner, conditions = _aa_slot(root, plan, gpus, slot)
    hashes = runner['aa_trace_sha256']
    scenes = _sealed_rows(directory, 'initial-scene-checks.jsonl', hashes)
    policy = plan['policy_identity']
    process = {k: policy['external_process'][k] for k in ('pid', 'start_ticks')}
    prompt = hashlib.sha256(policy['language']['text_prompt'].encode()).hexdigest()
    mapping = plan['request']['paired_instance_seeds']
    sources = {}
    offset = 0
    prior_clocks = None
    for rollout in range(runner['num_rollouts']):
        instance = 301 + slot + rollout * len(gpus)
        row = rows[instance]
        path, native = _full_result_binding(root, row)
        _require(path.parent.parent == directory and row['rollout_id'] == rollout
                 and row['valid'] is True, 'native slot/rollout allocation')
        _require_full_validity(path, native)
        relative = path.relative_to(directory).as_posix()
        _require(relative in runner['native_json'] and hashes.pop(relative) == file_sha256(path),
                 'terminal identity')
        episode = dict(instance_id=instance, rollout_id=rollout, startup_seed=runner['evaluation_seed'],
                       seed_stride=len(gpus), paired_instance_seeds=mapping,
                       actual_seed=mapping[str(instance)], policy_resets=1)
        episode['reset_attempt'], positions = _initial_scene(scenes, episode)
        workbench = native['workbench']
        receipt = workbench['common_motion']
        token = receipt['relative']
        _require(token not in tokens, 'independent job/episode artifacts')
        tokens.add(token)
        motion = _validated_common_motion(directory, native, receipt)
        steps = native['steps']
        _require(workbench['action_steps'] == steps and receipt['action_source'] == 'native_metric_step_action'
                 and receipt['joint_source'] == 'native_robot_getters', 'motion source')
        clock = workbench.get('action_clock')
        if clock is not None:
            _require(clock['source'] == 'omnigibson_sim_step_dt' and .001 <= clock['seconds_per_tick'] <= 1,
                     'native action clock')
        through = cutoffs.get(instance, 0)
        _require(through <= steps, f'instance {instance} cutoff beyond native steps')
        stem = f'{instance}_r{rollout}.jsonl'
        server = _sealed_rows(directory, 'action_mux_server/'+stem, hashes)
        applied = _sealed_rows(directory, 'action_mux_applied/'+stem, hashes)
        previous = None
        if through:
            yield instance, 0, dict(conditions=conditions, clock=clock, episode=episode, initial_scene=positions)
        for tick in range(1, steps + 1):
            failed = tick
            try:
                sent, actual = next(server), next(applied)
                if previous and (sent['tick'] == offset+tick-1 or actual['applied_tick'] == offset+tick-1):
                    failed = tick-1
                    raise ValueError('duplicate connection/tick')
                fields = _aa_step(sent, actual, tick, previous)
                _require(fields['episode'] == episode and actual['common_motion'] == token, 'episode/reset')
                _require(fields['prompt'] == prompt, 'prompt')
                _require(sent['aa_prefix']['server_process'] == process, 'server process')
                if not sources:
                    connection = sent['connection_id']
                    _require(re.fullmatch(r'connection-[0-9a-f]{32}', connection)
                             and connection not in connections, 'independent slot connection')
                    connections.add(connection)
                    sources = {name: _sealed_rows(directory, f'action_mux_source/{name}/{connection}.jsonl',
                                                  hashes, source=True) for name in ('noise', 'mux')}
                _require(sent['connection_id'] == connection and sent['tick'] == offset+tick,
                         'cumulative connection/tick')
                if prior_clocks and tick == 1:
                    _require(sent['observation_received_monotonic'] >= prior_clocks[0]
                             and actual['measured_at_monotonic_ns'] > prior_clocks[1], 'session clock')
                for kind, expected in _aa_source_rows(sent).items():
                    original, digest = next(sources[kind])
                    _require(original == expected and sent['aa_record_sha256'][kind] == digest
                             and (kind != 'noise' or actual['aa_noise_sha256'] == digest),
                             'service '+kind+' receipt')
                sample = motion[tick]
                _require(sample['event'] == 'step' and type(sample['tick']) is int and sample['tick'] == tick
                         and sample['action'] == actual['applied_action'], 'common_motion action/tick')
                if tick <= through:
                    fields.update(_motion_state(sample))
                    yield instance, tick, fields
                previous = sent, actual
            except (StopIteration, IndexError) as exc:
                raise ValueError(f'tick {tick}: missing native step, ACK or application (instance {instance})') from exc
            except (ValueError, TypeError, KeyError, AttributeError, OSError, OverflowError) as exc:
                raise ValueError(f'tick {failed}: {exc} (instance {instance})') from exc
        _require(next(server, None) is None and next(applied, None) is None,
                 f'instance {instance} duplicate or extra ACK/application')
        prior_clocks = sent['time_monotonic'], actual['client_monotonic_ns']
        offset += steps
        del motion
    for kind, stream in sources.items():
        _require(next(stream, None) is None, 'extra service '+kind+' row')
    _require(next(scenes, None) is None and not hashes, 'unmatched scene or journal')


def _compare_runs(first, second, cutoffs):
    from itertools import zip_longest

    connections, tokens, jobs, roots = set(), set(), set(), set()

    def validated(run, number):
        try:
            run, root, plan, gpus, rows = _aa_job(run)
            _require(run.job_id not in jobs and root not in roots, 'independent job/episode artifacts')
            jobs.add(run.job_id)
            roots.add(root)
            for slot in range(len(gpus)):
                yield from _slot_prefix(root, plan, gpus, slot, rows, cutoffs, connections, tokens)
        except (ValueError, OSError, KeyError, AttributeError, TypeError, IndexError, OverflowError, StopIteration) as exc:
            raise ValueError(f'run {number}: {exc}') from exc

    # Keep only the current records. Finish both validations (including EOF)
    # before reporting a difference, even if their prefixes diverged early.
    difference = None
    for a, b in zip_longest(validated(first, 1), validated(second, 2)):
        if difference or a == b:
            continue
        if not a or not b or a[:2] != b[:2] or a[2].get('conditions') != b[2].get('conditions'):
            difference = 'different frozen conditions'
            continue
        field = next(k for k, v in a[2].items() if v != b[2][k])
        where = f'tick {a[1]}' if a[1] else 'before first tick'
        difference = f'instance {a[0]}, {where}: first difference in {field}'
    if difference:
        raise ValueError(difference)


def compare_aa_prefixes(first, second, *, through_ticks):
    """Audit two original Workbench native_receipt objects in one pass.

    Use independently retained launch receipts with their registered output
    trees mounted at the original paths. Supply all ten integer instance IDs
    mapped to inclusive, predeclared native ticks (first trigger minus one).
    """
    from .full_scene_protocol import PAIRED_TASK40_INSTANCE_IDS
    if (not isinstance(through_ticks, Mapping) or set(through_ticks) != set(PAIRED_TASK40_INSTANCE_IDS)
            or any(type(i) is not int or type(t) is not int or t < 1 for i, t in through_ticks.items())):
        raise ValueError('one positive native cutoff per public instance required')
    cutoffs = dict(through_ticks)
    _compare_runs(first, second, cutoffs)
    return cutoffs


def compare_aa_prefix(first, second, *, instance_id=None, through_tick=None, trigger_tick=None):
    """Audit both jobs and compare one scene. Native ticks are 1-based.

    Supply the inclusive, predeclared cutoff OR the first trigger tick (excluded).
    Use compare_aa_prefixes for a complete set of cutoffs.
    """
    if trigger_tick is not None:
        if through_tick is not None or type(trigger_tick) is not int:
            raise ValueError('choose one prefix boundary')
        through_tick = trigger_tick-1
    if type(through_tick) is not int or through_tick < 1 or type(instance_id) is not int or not 301 <= instance_id <= 310:
        raise ValueError('native instance and positive prefix tick required')
    _compare_runs(first, second, {instance_id: through_tick})
    return through_tick
