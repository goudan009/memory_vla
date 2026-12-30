#!/usr/bin/env python3
"""Serve the pinned official policy with connection-local temporal state.

The upstream entry still loads exactly one Gr00tPolicy. Each connection gets
only a new B1KPolicyWrapper referencing that policy. The upstream synchronous
act call runs on the asyncio loop, so model/processor calls stay serialized.
"""
import argparse
from contextlib import contextmanager
import runpy
import sys

SESSION_ISOLATION = 'connection-v1'
MAX_ENVIRONMENTS = 4
BEHAVIOR_SEED_SCHEDULE = 'base_seed_plus_control_tick_reset_zero-v1'
ARM_RULE_FIELDS = ('arm_err_threshold_deg', 'arm_release_deg', 'arm_sustain_ticks',
                   'arm_max_unload_ticks', 'arm_cooldown_ticks', 'arm_max_offset_deg',
                   'monitor_only', 'arm_skip_if_gripper_closed', 'arm_gripper_closed_threshold_m')


def validate_arm_rule_settings(*, arm_err_threshold_deg, arm_release_deg,
                               arm_sustain_ticks, arm_max_unload_ticks,
                               arm_cooldown_ticks, arm_max_offset_deg,
                               monitor_only, arm_skip_if_gripper_closed,
                               arm_gripper_closed_threshold_m,
                               arm_monitor_enabled=False):
    """Validate scalar rule settings without importing the numerical runtime."""
    import math
    if type(arm_monitor_enabled) is not bool or type(monitor_only) is not bool:
        raise ValueError("arm_monitor_enabled and monitor_only must be bool")
    if type(arm_skip_if_gripper_closed) is not bool:
        raise ValueError("arm_skip_if_gripper_closed must be bool")
    numeric = (arm_err_threshold_deg, arm_release_deg, arm_max_offset_deg,
               arm_gripper_closed_threshold_m)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(float(value)) for value in numeric):
        raise ValueError("arm thresholds must be finite numbers")
    if not 0 < float(arm_err_threshold_deg) <= 45:
        raise ValueError("arm_err_threshold_deg must be in (0, 45]")
    if not 0 <= float(arm_release_deg) < float(arm_err_threshold_deg):
        raise ValueError("arm_release_deg must be non-negative and below arm_err_threshold_deg")
    if not 0 < float(arm_max_offset_deg) <= 30:
        raise ValueError("arm_max_offset_deg must be in (0, 30]")
    if not 0 <= float(arm_gripper_closed_threshold_m) <= 0.05:
        raise ValueError("arm_gripper_closed_threshold_m must be in [0, 0.05]")
    for value, name, maximum in ((arm_sustain_ticks, "arm_sustain_ticks", 10000),
                                 (arm_max_unload_ticks, "arm_max_unload_ticks", 1000),
                                 (arm_cooldown_ticks, "arm_cooldown_ticks", 10000)):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"{name} must be an integer in [1, {maximum}]")
    if float(arm_release_deg) >= float(arm_err_threshold_deg):
        raise ValueError("arm_release_deg must be below arm_err_threshold_deg")


def validate_action_mux_settings(mode='all_model', thresholds=None):
    """Normalize the explicit, native-unit mux settings used by both launchers."""
    import math
    if mode not in ('all_model', 'steady_waist', 'rate_limited_unload'):
        raise ValueError('unknown Action Mux mode')
    defaults = dict(timeout_s=0.5, joint_step_limit=math.radians(2),
                    base_step_limit=0.05, gripper_step_limit=0.1,
                    torso_deadband_rad=math.radians(0.5),
                    torso_reanchor_envelope_rad=math.radians(2))
    if mode == 'rate_limited_unload':
        defaults.update(arm_err_threshold_deg=3.0, arm_release_deg=1.5,
                        arm_sustain_ticks=15, arm_max_unload_ticks=25,
                        arm_cooldown_ticks=30, clear_te_on_return=True,
                        monitor_only=False, arm_max_offset_deg=10.0,
                        arm_skip_if_gripper_closed=True, arm_gripper_closed_threshold_m=0.01)
    if thresholds is None:
        thresholds = {}
    if not isinstance(thresholds, dict) or set(thresholds) - set(defaults) - {'gripper_open_confirm_ticks'}:
        raise ValueError('unknown Action Mux threshold')
    for key, value in thresholds.items():
        if key == 'gripper_open_confirm_ticks':
            if type(value) is not int or value not in (0, 2, 3):
                raise ValueError('gripper_open_confirm_ticks must be 0, 2 or 3')
            if value:  # Explicit zero retains the legacy launch/settings identity.
                defaults[key] = value
            continue
        if key == 'clear_te_on_return':
            if type(value) is not bool:
                raise ValueError('Action Mux boolean thresholds require true or false')
            defaults[key] = value
            continue
        if key in ARM_RULE_FIELDS:
            defaults[key] = value
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Action Mux thresholds must be positive finite numbers')
        defaults[key] = float(value)
    if (defaults['timeout_s'] > 0.5 or defaults['joint_step_limit'] > math.radians(2)
            or defaults['torso_deadband_rad'] > defaults['torso_reanchor_envelope_rad']):
        raise ValueError('Action Mux timeout, slew or torso envelope exceeds its contract')
    if mode == 'rate_limited_unload':
        validate_arm_rule_settings(**{key: defaults[key] for key in ARM_RULE_FIELDS})
    return dict(mode=mode, thresholds=defaults)


def _seeded_placement(checkpoint_sha, gpu, port):
    from benchmarks.b1k2026.inference.behavior_seed import AA_CHECKPOINT
    # MCP checks A/A placement without the legacy diagnostics' numerical runtime.
    if checkpoint_sha == AA_CHECKPOINT:
        return gpu == 0 and port == 5591
    from benchmarks.b1k2026.simulation.behavior_takeover import MODELS
    from benchmarks.b1k2026.diagnostics.target_shift_service import CHECKPOINT
    return ((checkpoint_sha in {v[1] for v in MODELS.values()} and gpu == 3 and port == 5586)
            or (checkpoint_sha == CHECKPOINT and gpu in (0, 1) and port == 5591))


def _require_aa_mux(mux):
    expected = validate_action_mux_settings('all_model')
    if (not mux or mux.get('control_port') is not None
            or any(mux.get(k) != v for k, v in expected.items())):
        raise ValueError('A/A requires unmodified all_model with no control port')


def validate_behavior_seed_spec(spec):
    """Keep the legacy placements separate from the frozen V0.2 A/A service."""
    from benchmarks.b1k2026.inference.behavior_seed import AA_CHECKPOINT, AA_RUN
    if (type(spec.get('behavior_seed')) is not int or spec['behavior_seed'] != 42
            or type(spec.get('gpu_index')) is not int
            or type(spec.get('port')) is not int
            or not _seeded_placement(spec.get('checkpoint_sha256'), spec['gpu_index'], spec['port'])
            or spec.get('env', {}).get('CUDA_VISIBLE_DEVICES') != str(spec['gpu_index'])
            or spec.get('task_name') != 'make_microwave_popcorn'
            or spec.get('method') != 'self_trained'
            or spec.get('control_mode') != 'temporal_ensemble'
            or spec.get('rtc') is not False
            or spec.get('language', {}).get('mode') != 'task_description'
            or spec.get('session_isolation') != SESSION_ISOLATION
            or spec.get('spatial_diagnostics') or spec.get('residual_diagnostic') is not None
            or spec.get('visual_grounding') is not None):
        raise ValueError('behavior seed requires registered original Task40 checkpoint and placement, seed42 TE/RTC off')
    if spec['checkpoint_sha256'] == AA_CHECKPOINT:
        identity = spec.get('training_identity') or {}
        if (spec.get('version') != 'V_0_2' or identity.get('run_id') != AA_RUN
                or identity.get('optimizer_step') != 20000 or identity.get('checkpoint_sha256') != AA_CHECKPOINT
                or not spec['language'].get('text_prompt') or spec.get('execution_steps') is not None
                or spec.get('gripper_te_mode') or spec.get('stage_chunk_ack') or spec.get('kinematic_runtime')):
            raise ValueError('A/A requires the published V0.2 train001 step020000 native policy')
        _require_aa_mux(spec.get('action_mux'))


def _behavior_metadata(behavior):
    from benchmarks.b1k2026.inference.behavior_seed import AA_CHECKPOINT
    from benchmarks.b1k2026.simulation.behavior_takeover import MODELS
    from benchmarks.b1k2026.diagnostics.target_shift_service import CHECKPOINT
    if (type(behavior.get('seed')) is not int or behavior['seed'] != 42
            or behavior.get('checkpoint_sha256') not in ({v[1] for v in MODELS.values()} | {CHECKPOINT, AA_CHECKPOINT})):
        raise ValueError('behavior seed requires the registered original checkpoint and seed42')
    return dict(behavior_seed=42, behavior_seed_schedule=BEHAVIOR_SEED_SCHEDULE)


def _raw_proprio(observation, robot_name):
    """Return the measured raw61 observation, or None when it is unavailable."""
    import numpy as np
    value = observation.get(f"{robot_name}::proprio") if isinstance(observation, dict) else None
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.ndim == 2:
        if value.shape[0] != 1:
            raise ValueError("Action Mux supports one robot per connection")
        value = value[0]
    if value.shape != (61,):
        return None
    return value.copy()


def _append_aa_record(path, row):
    """Read back the exact append for delivery over the existing application ACK."""
    import hashlib
    import json
    line = (json.dumps(row, allow_nan=False) + '\n').encode()
    with path.open('a+b') as stream:
        offset = stream.seek(0, 2)
        stream.write(line)
        stream.flush()
        stream.seek(offset)
        stored = stream.readline()
    if stored != line:
        raise RuntimeError('A/A service journal readback differs')
    return dict(offset=offset, sha256=hashlib.sha256(stored).hexdigest(), line=stored.decode())


class _DispatchWebSocket:
    """Commit a post-safety action only after its application ACK is validated."""
    def __init__(self, websocket, tracker):
        self._websocket = websocket
        self._tracker = tracker

    def __getattr__(self, name):
        return getattr(self._websocket, name)

    async def recv(self):
        from gr00t.policy.websocket_b1k_server import Packer, unpackb
        while True:
            message = await self._websocket.recv()
            payload = unpackb(message)
            if not isinstance(payload, dict) or 'action_mux_applied' not in payload:
                if self._tracker.awaiting_ack is not None:
                    raise ValueError('Action Mux application acknowledgement is missing')
                return message
            acknowledgement = payload['action_mux_applied']
            pending = self._tracker.awaiting_ack
            if (not isinstance(acknowledgement, dict) or pending is None
                    or acknowledgement.get('connection_id') != self._tracker.connection_id
                    or type(acknowledgement.get('tick')) is not int
                    or acknowledgement['tick'] != pending['tick']
                    or self._tracker.acknowledged_tick == pending['tick']):
                raise ValueError('Action Mux application acknowledgement is missing, duplicate or out of order')
            row = self._tracker.mux.commit_final(
                pending['action'], q_actual=pending['q_actual'],
                observation_received_monotonic=pending['received_at'],
                dispatch_status='client_application_acknowledged')
            committed = dict(row, connection_id=self._tracker.connection_id)
            if self._tracker.aa_prefix is not None:
                committed['aa_prefix'] = self._tracker.aa_prefix
                committed['aa_records'] = self._tracker.aa_records
                self._tracker.aa_prefix = None
                self._tracker.aa_records = {}
            self._tracker.committed = committed
            self._tracker.awaiting_ack = None
            await self._websocket.send(Packer().pack({'action_mux_committed': committed}))
            self._tracker.acknowledged_tick = row['tick']

    async def send(self, message):
        if self._tracker.awaiting_ack is not None:
            raise ValueError('Action Mux application acknowledgement is missing')
        pending = self._tracker.pop_pending()
        if pending is not None and self._tracker.connection_id is None:
            raise ValueError('Action Mux application acknowledgement requires a connection id')
        receipt = None
        if pending is not None:
            from gr00t.policy.websocket_b1k_server import Packer, unpackb
            action, q_actual, _ = pending
            payload = unpackb(message)
            receipt = self._tracker.mux.dispatch_receipt(action, q_actual)
            payload['action_mux'] = dict(receipt, connection_id=self._tracker.connection_id)
            if self._tracker.aa_prefix is not None:
                payload['action_mux']['aa_noise_sha256'] = self._tracker.aa_records['noise']['sha256']
            message = Packer().pack(payload)
        result = await self._websocket.send(message)
        if pending is not None:
            action, q_actual, received_at = pending
            self._tracker.awaiting_ack = dict(
                action=action, q_actual=q_actual, received_at=received_at,
                tick=receipt['tick'])
        return result


class _ActionMuxDispatchTracker:
    def __init__(self, mux, connection_id=None):
        self.mux = mux
        self.connection_id = connection_id
        self.aa_prefix = None
        self.aa_records = {}
        self.committed = None
        self.acknowledged_tick = None
        self.awaiting_ack = None
        self._pending = None
        self.observation = (None, None)

    def set_pending(self, action, q_actual, received_at=None):
        self._pending = (action, q_actual, received_at)

    def pop_pending(self):
        pending, self._pending = self._pending, None
        return pending

    def clear(self):
        self.aa_prefix = None
        self.aa_records = {}
        self._pending = None
        self.observation = (None, None)
        self.committed = None
        self.acknowledged_tick = None
        self.awaiting_ack = None


def _install_action_mux(wrapper, mux, tracker, mode='all_model'):
    """Insert the opt-in mux after native VLA/TE and before the safety gate."""
    native_act, native_reset = wrapper.act, wrapper.reset
    code_groups = (('torso',) if mode == 'steady_waist' else
                   ('base', 'left_arm', 'right_arm') if mode == 'rate_limited_unload' else ())

    def initialize_mode():
        if mode == 'steady_waist':
            mux.set_source('torso', 'CODE')

    initialize_mode()

    def act(observation):
        import numpy as np
        import torch
        import time
        received_at = time.monotonic()
        if not isinstance(observation, dict) or observation.get("action_mux_per_step") is not True:
            raise ValueError("Action Mux requires action_mux_per_step=true on every observation; client must request once per applied step")
        q_actual = _raw_proprio(observation, wrapper.robot_obs["name"])
        tracker.observation = (q_actual, received_at)
        action = native_act(observation)
        if not isinstance(action, torch.Tensor):
            raise TypeError("Action Mux requires the native CPU tensor action")
        if action.ndim == 2 and action.shape[0] != 1:
            raise ValueError("Action Mux supports one robot per connection")
        a_vla = action.detach().cpu().numpy()
        mux.heartbeat_code(code_groups)
        candidate = mux.step(a_vla, q_actual=q_actual)
        candidate = np.asarray(candidate)
        if candidate.shape != a_vla.shape or candidate.dtype != a_vla.dtype:
            raise ValueError("Action Mux must preserve the native action shape and dtype")
        return torch.as_tensor(candidate, dtype=action.dtype, device=action.device)

    def reset(*args, **kwargs):
        tracker.clear()
        mux.reset(preserve_sequence=True)
        initialize_mode()
        return native_reset(*args, **kwargs)

    wrapper.act = act
    wrapper.reset = reset
    return wrapper


def _track_final_dispatch(wrapper, tracker):
    """Observe the action after the canonical clamp, before transport packing."""
    safe_act = wrapper.act

    def act(observation):
        action = safe_act(observation)
        q_actual, received_at = tracker.observation
        tracker.set_pending(action.detach().cpu().numpy().copy(), q_actual, received_at)
        return action

    wrapper.act = act
    return wrapper


def _clear_session_te(wrapper, record):
    """Clear only this wrapper's five-slot TE history after a sent handoff."""
    if wrapper.control_mode != "temporal_ensemble":
        return
    import numpy as np
    if wrapper.temporal_ensemble_max != 5:
        raise ValueError("Action Mux requires the pinned five-slot TE cache")
    fields = ("action_buffer", "sequence_indices", "sequence_lengths", "num_active_sequences")
    buffers = [getattr(wrapper, name) for name in fields]
    initialized = any(value is not None for value in buffers)
    if initialized:
        actions, indices, lengths, active = buffers
        if (not all(isinstance(value, np.ndarray) for value in buffers)
                or actions.ndim != 4 or actions.shape[1] != 5
                or indices.shape != actions.shape[:2]
                or lengths.shape != actions.shape[:2]
                or active.shape != actions.shape[:1]):
            raise ValueError("Action Mux encountered an incompatible TE cache")
        for value in buffers:
            value.fill(0)
    record(dict(event="clear_te", scope="connection_temporal_ensemble",
                slots=5, initialized=initialized,
                dispatch_status="server_sent_client_execution_unconfirmed"))


def session_server_class(upstream_server, wrapper_class, diagnostic=None, residual=None, behavior=None, visual=None, state_drift=None, native_diagnostic=None, execution_steps=None, action_mux=None, gripper_te=None, stage_chunk_ack=False, full_controls=None):
    if gripper_te is not None and any((execution_steps is not None, action_mux is not None, diagnostic, residual, behavior, visual, state_drift)):
        raise ValueError('gripper TE comparison cannot combine other control or observer modes')
    if action_mux is not None and execution_steps is not None:
        raise ValueError("Action Mux rejects client-cached action chunks")
    if stage_chunk_ack and (execution_steps != 16 or any((action_mux, gripper_te, diagnostic, residual, behavior, visual, state_drift, native_diagnostic))):
        raise ValueError("stage chunk ACK requires isolated K16 without other interventions")
    if full_controls and (stage_chunk_ack or execution_steps != (16 if full_controls["task40_k16_ack"] else None)
            or any((action_mux, gripper_te, diagnostic, residual, behavior, visual, state_drift, native_diagnostic))):
        raise ValueError("full Task40 controls cannot combine other service modes")
    visual_seen = set()
    native_budget = dict(samples=0, bytes=0)
    if native_diagnostic and any((diagnostic, residual, behavior, visual, state_drift)):
        raise ValueError('native observer cannot combine isolated experimental modes')
    behavior_metadata = {}
    aa_prefix = False
    if behavior is not None:
        from benchmarks.b1k2026.inference.behavior_seed import AA_CHECKPOINT
        aa_prefix = behavior.get('checkpoint_sha256') == AA_CHECKPOINT
        if aa_prefix:
            _require_aa_mux(action_mux)
        if diagnostic or residual:
            raise ValueError('behavior seed cannot combine other diagnostics')
        behavior_metadata = _behavior_metadata(behavior)
    class SessionPolicyServer(upstream_server):
        def __init__(self, policy, host='0.0.0.0', port=8000, metadata=None):
            connection_metadata = dict(metadata or {},
                session_isolation=SESSION_ISOLATION, max_envs_per_service=MAX_ENVIRONMENTS,
                **behavior_metadata)
            if stage_chunk_ack:
                connection_metadata.update(stage_chunk_ack_required=True, execution_steps=16)
            if full_controls:
                connection_metadata.update(stage_chunk_ack_required=True, execution_steps=execution_steps or 1,
                                           task40_controls=full_controls)
            if gripper_te is not None:
                connection_metadata['gripper_te_mode'] = gripper_te['mode']
            if action_mux is not None:
                if aa_prefix:
                    import os
                    from benchmarks.b1k2026.inference.workbench import process_ticks
                    process = dict(pid=os.getpid(), start_ticks=process_ticks(os.getpid()))
                    if process['start_ticks'] is None:
                        raise RuntimeError('cannot identify A/A server process')
                    connection_metadata.update(aa_prefix=True, aa_process=process)
                connection_metadata['action_mux_per_step_required'] = True
                connection_metadata['action_mux_application_ack_required'] = True
                connection_metadata['action_mux_settings'] = validate_action_mux_settings(
                    action_mux.get('mode', 'all_model'), action_mux.get('thresholds'))
            super().__init__(policy, host, port, connection_metadata)
            self._connections = 0
            if state_drift is not None:
                from pathlib import Path
                if Path(state_drift).parent.name == "visual-pathway-v005":
                    from benchmarks.b1k2026.diagnostics.visual_pathway_v005 import run_service
                    run_service(policy, state_drift)
                else:
                    from benchmarks.b1k2026.diagnostics.state_drift import run
                    run(policy, state_drift)

        async def run(self):
            import websockets.asyncio.server as server_transport
            upstream_module = sys.modules[upstream_server.__module__]
            upstream_module.logger.info(
                f"Starting websocket server on {self._host}:{self._port}...")
            # Under GPU contention, server-initiated pings time out before long
            # inference calls finish. The evaluation client owns the 60/300s
            # heartbeat, and this server still answers its pings automatically.
            async with server_transport.serve(
                self._handler,
                self._host,
                self._port,
                compression=None,
                max_size=None,
                process_request=upstream_module._health_check,
                ping_interval=None,
                ping_timeout=None,
            ) as server:
                await server.serve_forever()

        async def _handler(self, websocket):
            if state_drift is not None:
                await websocket.close(code=1008, reason='State drift diagnostic only; no evaluation connections')
                return
            if self._connections >= MAX_ENVIRONMENTS:
                await websocket.close(code=1013, reason='All four evaluation sessions are in use')
                return
            if (action_mux is not None and action_mux.get('control_port') is not None
                    and self._connections):
                await websocket.close(code=1013, reason='The configured Action Mux control port serves one session')
                return
            self._connections += 1
            wrapper = None
            mux = None
            control = None
            try:
                template = self._policy
                wrapper = wrapper_class(policy=template.policy,
                    embodiment_tag=template.policy.embodiment_tag,
                    modality_config=template.modality_config, text_prompt=template.text_prompt,
                    control_mode=template.control_mode, obs_size=template.obs_size,
                    action_horizon=template.action_horizon)
                chunk_ack = None
                if stage_chunk_ack or full_controls:
                    from benchmarks.b1k2026.inference.stage_chunk_ack import StageChunkAck
                    chunk_ack = StageChunkAck(execution_steps or 1, full_controls=full_controls)
                if execution_steps is not None:
                    from benchmarks.b1k2026.inference.action_chunk import install_action_chunk
                    if chunk_ack is None:
                        install_action_chunk(wrapper, execution_steps)
                    else:
                        install_action_chunk(wrapper, execution_steps, chunk_ack)
                if full_controls:
                    from benchmarks.b1k2026.inference.stage_chunk_ack import install_full_task_filter
                    install_full_task_filter(wrapper, chunk_ack, k16=full_controls["task40_k16_ack"])
                if gripper_te is not None:
                    import json
                    from pathlib import Path
                    import uuid
                    from benchmarks.b1k2026.inference.action_chunk import install_gripper_te
                    connection_id = 'connection-' + uuid.uuid4().hex
                    output = Path(gripper_te['output'])
                    output.mkdir(parents=True, exist_ok=True)
                    path = output / (connection_id + '.jsonl')
                    with path.open('x', encoding='utf-8'):
                        pass
                    def record_gripper(row):
                        line = json.dumps(dict(row, connection_id=connection_id,
                            schema='gripper-same-target-te-v1'), allow_nan=False)
                        with path.open('a', encoding='utf-8') as stream:
                            stream.write(line + '\n')
                        if row.get('event') == 'summary':
                            print('GRIPPER_TE_SUMMARY ' + line, flush=True)
                    install_gripper_te(wrapper, gripper_te['mode'], record_gripper)
                if diagnostic:
                    from benchmarks.b1k2026.evaluation.spatial_runtime import install_observer
                    install_observer(wrapper, *diagnostic)
                if residual:
                    if residual[2] == 'bound':
                        if diagnostic or behavior:
                            raise ValueError('bound diagnostic mode is isolated from other diagnostics')
                        from benchmarks.b1k2026.evaluation.bound_spatial_capture import install
                        install(wrapper, residual[0], residual[1])
                    else:
                        from benchmarks.b1k2026.evaluation.spatial_ablation import install
                        install(wrapper, *residual)
                if behavior is not None:
                    import json
                    from pathlib import Path
                    import uuid
                    from benchmarks.b1k2026.inference.behavior_seed import install
                    connection_id = 'connection-' + uuid.uuid4().hex
                    output = Path(behavior['output'])
                    output.mkdir(parents=True, exist_ok=True)
                    # Each live connection owns a fresh append-only noise receipt.
                    # No RGB, simulator state, or privileged metrics enter it.
                    path = output / (connection_id + '.jsonl')
                    with path.open('x', encoding='utf-8'):
                        pass
                    def record_noise(row, path=path, connection_id=connection_id):
                        if aa_prefix:
                            row['server_process'] = self._metadata['aa_process']
                            tracker.aa_prefix = row
                        item = dict(row, connection_id=connection_id, behavior_seed_schedule=BEHAVIOR_SEED_SCHEDULE)
                        if aa_prefix:
                            tracker.aa_records['noise'] = _append_aa_record(path, item)
                        else:
                            with path.open('a', encoding='utf-8') as stream:
                                stream.write(json.dumps(item, allow_nan=False) + '\n')
                    install(wrapper, behavior['checkpoint_sha256'], record_noise, seed=behavior['seed'],
                            aa_prefix=aa_prefix)
                if visual is not None:
                    from pathlib import Path
                    if Path(visual).parent.name == "target-shift-pairs":
                        from benchmarks.b1k2026.diagnostics.target_shift_service import install
                    else:
                        from benchmarks.b1k2026.diagnostics.visual_grounding_service import install
                    install(wrapper, visual, visual_seen)
                if native_diagnostic:
                    from benchmarks.b1k2026.evaluation.native_diagnostics import install
                    install(wrapper, *native_diagnostic, native_budget)
                tracker = None
                if action_mux is not None:
                    import json
                    from pathlib import Path
                    import uuid
                    from benchmarks.b1k2026.inference.action_mux import ActionMux
                    from benchmarks.b1k2026.inference.action_mux_rules import ActionMuxRules
                    if not aa_prefix:
                        connection_id = 'connection-' + uuid.uuid4().hex
                    output = Path(action_mux['output'])
                    output.mkdir(parents=True, exist_ok=True)
                    path = output / (connection_id + '.jsonl')
                    with path.open('x', encoding='utf-8'):
                        pass
                    def record(row, path=path, connection_id=connection_id):
                        item = dict(row, connection_id=connection_id)
                        if aa_prefix:
                            tracker.aa_records['mux'] = _append_aa_record(path, item)
                        else:
                            with path.open('a', encoding='utf-8') as stream:
                                stream.write(json.dumps(item, allow_nan=False) + '\n')
                    settings = validate_action_mux_settings(action_mux.get('mode', 'all_model'),
                                                            action_mux.get('thresholds'))
                    limits = dict(settings['thresholds'])
                    rule_limits = {name: limits.pop(name) for name in
                                   ('torso_deadband_rad', 'torso_reanchor_envelope_rad')}
                    if settings['mode'] == 'rate_limited_unload':
                        rule_limits.update({name: limits.pop(name) for name in ARM_RULE_FIELDS})
                        rule_limits['arm_monitor_enabled'] = True
                    mux = ActionMux(enabled=True, record=record, rules=ActionMuxRules(**rule_limits),
                                    **limits,
                                    clear_te=lambda: _clear_session_te(wrapper, record))
                    tracker = _ActionMuxDispatchTracker(mux, connection_id)
                    _install_action_mux(wrapper, mux, tracker, settings['mode'])
                from benchmarks.b1k2026.inference.action_safety import install_action_safety_gate
                install_action_safety_gate(wrapper)
                if chunk_ack is not None:
                    from benchmarks.b1k2026.inference.stage_chunk_ack import capture_final
                    capture_final(wrapper, chunk_ack)
                if mux is not None:
                    _track_final_dispatch(wrapper, tracker)
                    if action_mux.get('control_port') is not None:
                        from benchmarks.b1k2026.inference.action_mux_control import ActionMuxControl
                        control = ActionMuxControl(mux, session_id=connection_id,
                                                   require_session=action_mux.get('require_session', False))
                        control.start(host='127.0.0.1', port=action_mux['control_port'])
                connection = upstream_server(wrapper, self._host, self._port, self._metadata)
                if chunk_ack is not None:
                    from benchmarks.b1k2026.inference.stage_chunk_ack import ChunkAckSocket
                    websocket = ChunkAckSocket(websocket, chunk_ack)
                await connection._handler(_DispatchWebSocket(websocket, tracker) if tracker is not None else websocket)
            finally:
                if control is not None:
                    control.close()
                if wrapper is not None:
                    wrapper.reset()
                if mux is not None:
                    mux.close()
                self._connections -= 1

    return SessionPolicyServer


@contextmanager
def isolated_sessions(server_module, wrapper_module, diagnostic=None, residual=None, behavior=None, visual=None, state_drift=None, native_diagnostic=None, execution_steps=None, action_mux=None, gripper_te=None, stage_chunk_ack=False, full_controls=None):
    original = server_module.WebsocketPolicyServer
    server_module.WebsocketPolicyServer = session_server_class(original, wrapper_module.B1KPolicyWrapper, diagnostic, residual, behavior, visual, state_drift, native_diagnostic, execution_steps, action_mux, gripper_te, stage_chunk_ack, full_controls)
    try:
        yield
    finally:
        server_module.WebsocketPolicyServer = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-script', required=True)
    parser.add_argument('--execution-steps', type=int)
    parser.add_argument('--gripper-te-mode', choices=('latest-v1', 'aligned-v1'))
    parser.add_argument('--gripper-te-output')
    parser.add_argument('--action-mux', action='store_true', help='Enable the opt-in per-tick action mux')
    parser.add_argument('--action-mux-output', help='Absolute JSONL output directory required with --action-mux')
    parser.add_argument('--action-mux-mode', choices=('all_model', 'steady_waist', 'rate_limited_unload'))
    parser.add_argument('--action-mux-thresholds', help='JSON native-unit threshold overrides')
    parser.add_argument('--action-mux-control-port', type=int, help='Optional loopback-only action mux control port')
    parser.add_argument('--action-mux-require-session', action='store_true',
                        help='Require the exact connection session on every control command')
    parser.add_argument('--text-prompt')
    parser.add_argument('--kinematic-runtime')
    parser.add_argument('--spatial-diagnostics')
    parser.add_argument('--native-diagnostic-output')
    parser.add_argument('--diagnostic-checkpoint-sha')
    parser.add_argument('--residual-diagnostic', choices=('paired', 'lambda0', 'lambda1', 'bound'))
    parser.add_argument('--residual-diagnostic-output')
    parser.add_argument('--behavior-seed', type=int)
    parser.add_argument('--behavior-seed-output')
    parser.add_argument('--visual-grounding')
    parser.add_argument('--visual-grounding-output')
    parser.add_argument('--task40-k16-ack', action='store_true')
    parser.add_argument('--task40-gripper-open-confirm-ticks', type=int, choices=(0, 2, 3), default=0)
    parser.add_argument('--stage-chunk-ack', action='store_true')
    args, upstream_args = parser.parse_known_args()
    full_controls = None
    if args.task40_k16_ack or args.task40_gripper_open_confirm_ticks:
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from benchmarks.b1k2026.task40_controls import controls
        full_controls = controls(vars(args))
        mode_gate = argparse.ArgumentParser(add_help=False)
        mode_gate.add_argument('--control-mode')
        mode, _ = mode_gate.parse_known_args(upstream_args)
        if (args.execution_steps != (16 if args.task40_k16_ack else None)
                or mode.control_mode != ('receeding_horizon' if args.task40_k16_ack else 'temporal_ensemble')
                or any((args.stage_chunk_ack, args.action_mux, args.gripper_te_mode, args.native_diagnostic_output,
                        args.spatial_diagnostics, args.residual_diagnostic, args.kinematic_runtime, args.visual_grounding))
                or args.behavior_seed is not None or not args.text_prompt):
            raise ValueError('full Task40 control CLI identity mismatch')
    if args.stage_chunk_ack and (args.execution_steps != 16 or args.action_mux or args.gripper_te_mode is not None or args.gripper_te_output is not None or args.native_diagnostic_output or args.spatial_diagnostics or args.residual_diagnostic or args.behavior_seed is not None or args.visual_grounding or args.kinematic_runtime or not args.text_prompt):
        raise ValueError('stage chunk ACK requires isolated K16 and the original task prompt')
    gripper_te = None
    if args.gripper_te_mode is not None or args.gripper_te_output is not None:
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from benchmarks.b1k2026.inference.action_chunk import GRIPPER_TE_MODES
        gate = argparse.ArgumentParser(add_help=False)
        gate.add_argument('--control-mode')
        gate.add_argument('--port', type=int)
        native, _ = gate.parse_known_args(upstream_args)
        output = Path(args.gripper_te_output or '')
        if (args.gripper_te_mode not in GRIPPER_TE_MODES or not output.is_absolute()
                or '..' in output.parts or output.parent.name != args.gripper_te_mode
                or output.parent.parent.name != 'gripper_te'
                or native.control_mode != 'temporal_ensemble'
                or native.port is None or not output.name.startswith(str(native.port)+'-')
                or args.action_mux or args.execution_steps is not None or args.spatial_diagnostics
                or args.residual_diagnostic or args.behavior_seed is not None or args.visual_grounding
                or not args.text_prompt):
            raise ValueError('invalid isolated gripper TE comparison service')
        gripper_te = dict(mode=args.gripper_te_mode, output=str(output))
    if args.action_mux:
        import json
        from pathlib import Path
        action_mux_output = Path(args.action_mux_output or '')
        if (not args.action_mux_output or not action_mux_output.is_absolute()
                or '..' in action_mux_output.parts
                or (args.action_mux_control_port is not None
                    and not 1 <= args.action_mux_control_port <= 65535)):
            raise ValueError('--action-mux requires an absolute --action-mux-output and a valid optional control port')
        if args.execution_steps is not None:
            raise ValueError('--action-mux cannot be combined with --execution-steps because the client may replay cached actions')
        settings = validate_action_mux_settings(args.action_mux_mode or 'all_model',
                   json.loads(args.action_mux_thresholds) if args.action_mux_thresholds is not None else None)
        action_mux = dict(output=str(action_mux_output), control_port=args.action_mux_control_port,
                          require_session=args.action_mux_require_session, **settings)
    elif (args.action_mux_output is not None or args.action_mux_control_port is not None
          or args.action_mux_require_session or args.action_mux_mode is not None
          or args.action_mux_thresholds is not None):
        raise ValueError('--action-mux-output and --action-mux-control-port require --action-mux')
    else:
        action_mux = None
    if args.execution_steps is not None:
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from benchmarks.b1k2026.inference.action_chunk import validate_execution_steps
        validate_execution_steps(args.execution_steps)
        gate = argparse.ArgumentParser(add_help=False)
        gate.add_argument('--control-mode')
        native, _ = gate.parse_known_args(upstream_args)
        if native.control_mode != 'receeding_horizon' or any((args.spatial_diagnostics, args.residual_diagnostic, args.behavior_seed is not None, args.visual_grounding)):
            raise ValueError('explicit action chunk cannot combine isolated temporal diagnostics')
    visual = None
    state_drift = None
    if args.visual_grounding is not None:
        import os
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from benchmarks.b1k2026.diagnostics.visual_grounding_service import MODE, CHECKPOINT, STATE_DRIFT_MODE, TARGET_SHIFT_MODE, PATHWAY_MODE
        if (args.visual_grounding not in (MODE, STATE_DRIFT_MODE, TARGET_SHIFT_MODE, PATHWAY_MODE) or args.diagnostic_checkpoint_sha != CHECKPOINT or not args.text_prompt
                or args.residual_diagnostic or args.spatial_diagnostics or args.behavior_seed is not None
                or args.kinematic_runtime or (os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','1','2','3') if args.visual_grounding == PATHWAY_MODE else os.environ.get('CUDA_VISIBLE_DEVICES') != ('1' if args.visual_grounding == TARGET_SHIFT_MODE else '2'))):
            raise ValueError('isolated visual grounding service configuration mismatch')
        visual = Path(args.visual_grounding_output).resolve()
        folder = ('state-drift-diagnostic' if args.visual_grounding == STATE_DRIFT_MODE else 'visual-grounding-diagnostic')
        expected = (Path('/nvme3/projects/memory_vla/Output/B1k2026/v0/v00') / folder / ('visual-pathway-v005' if args.visual_grounding == PATHWAY_MODE else 'target-shift-pairs' if args.visual_grounding == TARGET_SHIFT_MODE else 'native-pairs')).resolve()
        if visual.parent != expected:
            raise ValueError('visual diagnostic output outside registered directory')
        visual.mkdir(parents=True, exist_ok=False)
        visual = str(visual)
        if args.visual_grounding == TARGET_SHIFT_MODE:
            gate = argparse.ArgumentParser(add_help=False)
            gate.add_argument("--port", type=int)
            native, _ = gate.parse_known_args(upstream_args)
            if native.port != 5589:
                raise ValueError("target shift requires dedicated port5589")
        if args.visual_grounding in (STATE_DRIFT_MODE, PATHWAY_MODE):
            gate = argparse.ArgumentParser(add_help=False)
            gate.add_argument('--port', type=int)
            native, _ = gate.parse_known_args(upstream_args)
            if native.port != (5590 if args.visual_grounding == PATHWAY_MODE else 5588):
                raise ValueError('one-shot diagnostic port mismatch')
            state_drift, visual = visual, None
    behavior = None
    if args.behavior_seed is not None:
        import os
        from pathlib import Path
        # V0.0 has no geometry bootstrap to add the frozen adapter tree.
        # Resolve the behavior hook from this service's own source snapshot.
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from benchmarks.b1k2026.inference.behavior_seed import AA_CHECKPOINT
        gate = argparse.ArgumentParser(add_help=False)
        gate.add_argument('--model-path')
        gate.add_argument('--port', type=int)
        gate.add_argument('--control-mode')
        native, _ = gate.parse_known_args(upstream_args)
        if (args.spatial_diagnostics or args.residual_diagnostic
                or os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0', '1', '3')
                or not _seeded_placement(args.diagnostic_checkpoint_sha, int(os.environ['CUDA_VISIBLE_DEVICES']), native.port)
                or native.control_mode != 'temporal_ensemble'
                or not args.text_prompt or not args.behavior_seed_output):
            raise ValueError('behavior seed requires isolated GPU3/5586 original TE and no other diagnostics')
        if args.diagnostic_checkpoint_sha == AA_CHECKPOINT:
            _require_aa_mux(action_mux)
            if (args.kinematic_runtime or args.native_diagnostic_output or args.visual_grounding
                    or not (native.model_path or '').endswith('/Output/B1k2026/v0/v02/train001/step020000/checkpoint')):
                raise ValueError('A/A requires the canonical frozen checkpoint without other diagnostics')
        output = Path(args.behavior_seed_output)
        if not output.is_absolute() or '..' in output.parts:
            raise ValueError('behavior seed requires an absolute registered evidence output')
        behavior = dict(seed=args.behavior_seed, checkpoint_sha256=args.diagnostic_checkpoint_sha,
                        output=str(output))
        _behavior_metadata(behavior)
    if args.spatial_diagnostics or args.residual_diagnostic:
        # Trained tree uses CUDA index_add reductions. Serialize their
        # diagnostic execution deterministically, for both ordinary and
        # hooked calls; never affect a production inference process.
        import os
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        import torch
        torch.use_deterministic_algorithms(True)
    if args.kinematic_runtime:
        import json
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from benchmarks.b1k2026.contracts import file_sha256
        from benchmarks.b1k2026.training.worker import prepare_geometry_source
        runtime = json.loads(args.kinematic_runtime)
        root = Path(__file__).resolve().parents[3]
        for name, sha in runtime['source_sha256'].items():
            if file_sha256(root/name) != sha:
                raise ValueError('trained geometry source changed: '+name)
        if file_sha256(Path(runtime['overlay'])/'kinematic_geometry_overlay.json') != runtime['overlay_sha256']:
            raise ValueError('trained geometry overlay changed')
        prepare_geometry_source(runtime['upstream'], runtime['overlay'], runtime['reference'], training=False)
    from gr00t.eval import eval_b1k_wrapper
    from gr00t.policy import websocket_b1k_server

    sys.argv = [args.official_script, *upstream_args]
    diagnostic = (args.spatial_diagnostics, args.diagnostic_checkpoint_sha) if args.spatial_diagnostics else None
    residual = (args.residual_diagnostic_output, args.diagnostic_checkpoint_sha, args.residual_diagnostic) if args.residual_diagnostic else None
    native_diagnostic = None
    if args.native_diagnostic_output:
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from benchmarks.b1k2026.evaluation.native_diagnostics import HEX
        output = Path(args.native_diagnostic_output)
        if (not output.is_absolute() or '..' in output.parts or not HEX.fullmatch(args.diagnostic_checkpoint_sha or '')
                or output.parent.name != 'native_diagnostics' or not output.name.endswith('-'+args.diagnostic_checkpoint_sha)):
            raise ValueError('invalid native diagnostic output identity')
        native_diagnostic = (str(output), args.diagnostic_checkpoint_sha)
    with isolated_sessions(websocket_b1k_server, eval_b1k_wrapper, diagnostic, residual, behavior, visual, state_drift, native_diagnostic, args.execution_steps, action_mux, gripper_te, args.stage_chunk_ack, full_controls):
        if args.text_prompt is None:
            runpy.run_path(args.official_script, run_name='__main__')
        else:
            # Reuse the existing language adapter without changing model inputs.
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
            from benchmarks.b1k2026.evaluation.server import task_language
            with task_language(eval_b1k_wrapper, args.text_prompt):
                runpy.run_path(args.official_script, run_name='__main__')


if __name__ == '__main__':
    main()
