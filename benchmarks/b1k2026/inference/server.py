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


EQUAL_BUDGET_MODES = ('drift_guard_equal_budget', 'future_hand_kinematic_guide')
ACTION_MUX_MODES = ('all_model', 'steady_waist', 'rate_limited_unload', *EQUAL_BUDGET_MODES)


def validate_action_mux_settings(mode='all_model', thresholds=None, activate_at_tick=None):
    """Normalize the explicit, native-unit mux settings used by both launchers."""
    import math
    if mode not in ACTION_MUX_MODES:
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
    if not isinstance(thresholds, dict):
        raise ValueError('unknown Action Mux threshold')
    guide_limits = {}
    if mode in EQUAL_BUDGET_MODES:
        from benchmarks.b1k2026.inference.equal_budget_kinematics import validate_guide_thresholds
        extras = {key: value for key, value in thresholds.items() if key not in defaults}
        guide_limits = validate_guide_thresholds(mode, extras)
        thresholds = {key: value for key, value in thresholds.items() if key in defaults}
    if set(thresholds) - set(defaults):
        raise ValueError('unknown Action Mux threshold')
    for key, value in thresholds.items():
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
        from benchmarks.b1k2026.inference.action_mux_rules import ActionMuxRules
        ActionMuxRules(**{key: defaults[key] for key in ARM_RULE_FIELDS})
    if mode in EQUAL_BUDGET_MODES and defaults['base_step_limit'] > 0.05:
        raise ValueError('equal-budget base_step_limit must not exceed 0.05')
    result = dict(mode=mode, thresholds={**defaults, **guide_limits})
    if activate_at_tick is not None:
        if type(activate_at_tick) is not int or activate_at_tick < 1:
            raise ValueError('activate_at_tick must be a positive integer')
        result['activate_at_tick'] = activate_at_tick
    elif mode in EQUAL_BUDGET_MODES:
        result['activate_at_tick'] = 1
    return result


def _seeded_placement(checkpoint_sha, gpu, port):
    from benchmarks.b1k2026.simulation.behavior_takeover import MODELS
    from benchmarks.b1k2026.diagnostics.target_shift_service import CHECKPOINT
    return ((checkpoint_sha in {v[1] for v in MODELS.values()} and gpu == 3 and port == 5586)
            or (checkpoint_sha == CHECKPOINT and gpu in (0, 1) and port == 5591))


def validate_behavior_seed_spec(spec):
    """Keep legacy paired controls and authorize the bounded Train009 root-cause test."""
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
        raise ValueError('seeded service requires registered original Task40 checkpoint and placement, seed42 TE/RTC off')


def _behavior_metadata(behavior):
    from benchmarks.b1k2026.simulation.behavior_takeover import MODELS
    from benchmarks.b1k2026.diagnostics.target_shift_service import CHECKPOINT
    if (type(behavior.get('seed')) is not int or behavior['seed'] != 42
            or behavior.get('checkpoint_sha256') not in ({v[1] for v in MODELS.values()} | {CHECKPOINT})):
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


class _DispatchWebSocket:
    """Commit a post-safety action only after the upstream send succeeds."""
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
                # The new gated comparison may advance only after the matching
                # client application acknowledgement. Legacy mux modes retain
                # their existing protocol unchanged.
                mux = self._tracker.mux
                if ((getattr(mux, 'guide', None) is not None or getattr(mux, 'activate_at_tick', 1) > 1)
                        and self._tracker.committed is not None
                        and self._tracker.acknowledged_tick != self._tracker.committed['tick']):
                    raise ValueError('gated Action Mux requires acknowledgement before the next action')
                return message
            acknowledgement = payload['action_mux_applied']
            committed = self._tracker.committed
            if (not isinstance(acknowledgement, dict) or committed is None
                    or acknowledgement.get('connection_id') != self._tracker.connection_id
                    or type(acknowledgement.get('tick')) is not int
                    or acknowledgement['tick'] != committed['tick']
                    or self._tracker.acknowledged_tick == committed['tick']):
                raise ValueError('Action Mux application acknowledgement is missing, duplicate or out of order')
            await self._websocket.send(Packer().pack({'action_mux_committed': committed}))
            self._tracker.acknowledged_tick = committed['tick']

    async def send(self, message):
        pending = self._tracker.pop_pending()
        if pending is not None and self._tracker.connection_id is not None:
            from gr00t.policy.websocket_b1k_server import Packer, unpackb
            action, q_actual, _ = pending
            payload = unpackb(message)
            receipt = self._tracker.mux.dispatch_receipt(action, q_actual)
            payload['action_mux'] = dict(receipt, connection_id=self._tracker.connection_id)
            message = Packer().pack(payload)
        result = await self._websocket.send(message)
        if pending is not None:
            action, q_actual, received_at = pending
            row = self._tracker.mux.commit_final(
                action, q_actual=q_actual,
                observation_received_monotonic=received_at,
                dispatch_status="server_sent_client_execution_unconfirmed")
            self._tracker.committed = dict(row, connection_id=self._tracker.connection_id)
        return result


class _ActionMuxDispatchTracker:
    def __init__(self, mux, connection_id=None):
        self.mux = mux
        self.connection_id = connection_id
        self.committed = None
        self.acknowledged_tick = None
        self._pending = None
        self.observation = (None, None)

    def set_pending(self, action, q_actual, received_at=None):
        self._pending = (action, q_actual, received_at)

    def pop_pending(self):
        pending, self._pending = self._pending, None
        return pending

    def clear(self):
        self._pending = None
        self.observation = (None, None)
        self.committed = None
        self.acknowledged_tick = None


def _act_with_decoded_chunk(wrapper, native_act, observation):
    """Capture exactly one native decoded chunk; never call the policy twice."""
    from collections.abc import Mapping
    from unittest.mock import patch
    import numpy as np

    original_get_action = wrapper.policy.get_action
    captured = []

    def capture(*args, **kwargs):
        result = original_get_action(*args, **kwargs)
        candidate = None
        try:
            value = result[0] if isinstance(result, (tuple, list)) else result
            keys = list(wrapper.robot["action"].modality_keys)
            widths = (3, 4, 7, 1, 7, 1)
            if isinstance(value, Mapping) and keys == ["base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"]:
                arrays = []
                for key, width in zip(keys, widths):
                    item = value[key]
                    if hasattr(item, "detach"):
                        item = item.detach().cpu().numpy()
                    item = np.asarray(item)
                    if item.shape != (1, 16, width) or item.dtype.kind != 'f':
                        raise ValueError('unexpected native action group shape/dtype')
                    arrays.append(item)
                candidate = np.concatenate(arrays, axis=-1)[0].copy()
                if not np.isfinite(candidate).all():
                    candidate = None
                else:
                    candidate.setflags(write=False)
        except Exception:
            # Unsupported native chunk is evidence unavailable, not permission
            # to reuse a stale chunk or infer from a second model call.
            candidate = None
        captured.append(candidate)
        return result

    # The upstream synchronous act runs on a serialized event loop. Restore
    # the shared method even if native_act raises; do not retain on the policy.
    with patch.object(wrapper.policy, "get_action", capture):
        action = native_act(observation)
    return action, captured[0] if len(captured) == 1 else None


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
        if mode in EQUAL_BUDGET_MODES and q_actual is not None:
            if q_actual.dtype.kind not in "fiu" or not np.isfinite(q_actual).all():
                q_actual = None
        tracker.observation = (q_actual, received_at)
        chunk = None
        if mode == 'future_hand_kinematic_guide' and not mux.prefix_active():
            action, chunk = _act_with_decoded_chunk(wrapper, native_act, observation)
        else:
            action = native_act(observation)
        if not isinstance(action, torch.Tensor):
            raise TypeError("Action Mux requires the native CPU tensor action")
        if action.ndim == 2 and action.shape[0] != 1:
            raise ValueError("Action Mux supports one robot per connection")
        a_vla = action.detach().cpu().numpy()
        mux.heartbeat_code(code_groups)
        if mode == 'future_hand_kinematic_guide':
            candidate = mux.step(a_vla, q_actual=q_actual, chunk=chunk)
        else:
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


def session_server_class(upstream_server, wrapper_class, diagnostic=None, residual=None, behavior=None, visual=None, state_drift=None, native_diagnostic=None, execution_steps=None, action_mux=None):
    if action_mux is not None and execution_steps is not None:
        raise ValueError("Action Mux rejects client-cached action chunks")
    visual_seen = set()
    native_budget = dict(samples=0, bytes=0)
    if native_diagnostic and any((diagnostic, residual, behavior, visual, state_drift)):
        raise ValueError('native observer cannot combine isolated experimental modes')
    behavior_metadata = {}
    if behavior is not None:
        if diagnostic or residual:
            raise ValueError('behavior seed cannot combine other diagnostics')
        behavior_metadata = _behavior_metadata(behavior)
    class SessionPolicyServer(upstream_server):
        def __init__(self, policy, host='0.0.0.0', port=8000, metadata=None):
            connection_metadata = dict(metadata or {},
                session_isolation=SESSION_ISOLATION, max_envs_per_service=MAX_ENVIRONMENTS,
                **behavior_metadata)
            if action_mux is not None:
                connection_metadata['action_mux_per_step_required'] = True
                connection_metadata['action_mux_application_ack_required'] = True
                connection_metadata['action_mux_settings'] = validate_action_mux_settings(
                    action_mux.get('mode', 'all_model'), action_mux.get('thresholds'),
                    action_mux.get('activate_at_tick'))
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
                if execution_steps is not None:
                    from benchmarks.b1k2026.inference.action_chunk import install_action_chunk
                    install_action_chunk(wrapper, execution_steps)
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
                    def record(row):
                        with path.open('a', encoding='utf-8') as stream:
                            stream.write(json.dumps(dict(row, connection_id=connection_id,
                                behavior_seed_schedule=BEHAVIOR_SEED_SCHEDULE), allow_nan=False) + '\n')
                    install(wrapper, behavior['checkpoint_sha256'], record, seed=behavior['seed'])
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
                    connection_id = 'connection-' + uuid.uuid4().hex
                    output = Path(action_mux['output'])
                    output.mkdir(parents=True, exist_ok=True)
                    path = output / (connection_id + '.jsonl')
                    with path.open('x', encoding='utf-8'):
                        pass
                    def record(row):
                        with path.open('a', encoding='utf-8') as stream:
                            stream.write(json.dumps(dict(row, connection_id=connection_id), allow_nan=False) + '\n')
                    settings = validate_action_mux_settings(action_mux.get('mode', 'all_model'),
                                                            action_mux.get('thresholds'),
                                                            action_mux.get('activate_at_tick'))
                    limits = dict(settings['thresholds'])
                    rule_limits = {name: limits.pop(name) for name in
                                   ('torso_deadband_rad', 'torso_reanchor_envelope_rad')}
                    if settings['mode'] == 'rate_limited_unload':
                        rule_limits.update({name: limits.pop(name) for name in ARM_RULE_FIELDS})
                        rule_limits['arm_monitor_enabled'] = True
                    guide = None
                    if settings['mode'] in EQUAL_BUDGET_MODES:
                        if action_mux.get('control_port') is not None:
                            raise ValueError('equal-budget comparison cannot expose manual control')
                        from benchmarks.b1k2026.inference.equal_budget_kinematics import (
                            EqualBudgetGuide, validate_guide_thresholds)
                        guide_fields = validate_guide_thresholds(settings['mode'], {})
                        guide = EqualBudgetGuide(settings['mode'], settings['thresholds'])
                        for name in guide_fields:
                            limits.pop(name, None)
                    mux = ActionMux(enabled=True, record=record, rules=ActionMuxRules(**rule_limits),
                                    guide=guide, activate_at_tick=settings.get('activate_at_tick', 1),
                                    **limits,
                                    clear_te=lambda: _clear_session_te(wrapper, record))
                    tracker = _ActionMuxDispatchTracker(mux, connection_id)
                    _install_action_mux(wrapper, mux, tracker, settings['mode'])
                from benchmarks.b1k2026.inference.action_safety import install_action_safety_gate
                install_action_safety_gate(wrapper)
                if mux is not None:
                    _track_final_dispatch(wrapper, tracker)
                    if action_mux.get('control_port') is not None:
                        from benchmarks.b1k2026.inference.action_mux_control import ActionMuxControl
                        control = ActionMuxControl(mux, session_id=connection_id,
                                                   require_session=action_mux.get('require_session', False))
                        control.start(host='127.0.0.1', port=action_mux['control_port'])
                connection = upstream_server(wrapper, self._host, self._port, self._metadata)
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
def isolated_sessions(server_module, wrapper_module, diagnostic=None, residual=None, behavior=None, visual=None, state_drift=None, native_diagnostic=None, execution_steps=None, action_mux=None):
    original = server_module.WebsocketPolicyServer
    server_module.WebsocketPolicyServer = session_server_class(original, wrapper_module.B1KPolicyWrapper, diagnostic, residual, behavior, visual, state_drift, native_diagnostic, execution_steps, action_mux)
    try:
        yield
    finally:
        server_module.WebsocketPolicyServer = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-script', required=True)
    parser.add_argument('--execution-steps', type=int)
    parser.add_argument('--action-mux', action='store_true', help='Enable the opt-in per-tick action mux')
    parser.add_argument('--action-mux-output', help='Absolute JSONL output directory required with --action-mux')
    parser.add_argument('--action-mux-mode', choices=ACTION_MUX_MODES)
    parser.add_argument('--action-mux-activate-at-tick', type=int)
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
    args, upstream_args = parser.parse_known_args()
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
                   json.loads(args.action_mux_thresholds) if args.action_mux_thresholds is not None else None,
                   args.action_mux_activate_at_tick)
        action_mux = dict(output=str(action_mux_output), control_port=args.action_mux_control_port,
                          require_session=args.action_mux_require_session, **settings)
    elif (args.action_mux_output is not None or args.action_mux_control_port is not None
          or args.action_mux_require_session or args.action_mux_mode is not None
          or args.action_mux_thresholds is not None or args.action_mux_activate_at_tick is not None):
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
        gate = argparse.ArgumentParser(add_help=False)
        gate.add_argument('--port', type=int)
        gate.add_argument('--control-mode')
        native, _ = gate.parse_known_args(upstream_args)
        if (args.spatial_diagnostics or args.residual_diagnostic
                or os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0', '1', '3')
                or not _seeded_placement(args.diagnostic_checkpoint_sha, int(os.environ['CUDA_VISIBLE_DEVICES']), native.port)
                or native.control_mode != 'temporal_ensemble'
                or not args.text_prompt or not args.behavior_seed_output):
            raise ValueError('behavior seed requires isolated GPU3/5586 original TE and no other diagnostics')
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
    with isolated_sessions(websocket_b1k_server, eval_b1k_wrapper, diagnostic, residual, behavior, visual, state_drift, native_diagnostic, args.execution_steps, action_mux):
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
