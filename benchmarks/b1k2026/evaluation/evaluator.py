#!/usr/bin/env python3
"""Isolate B1K-2026 Python imports across Isaac Kit startup."""

from functools import wraps
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path
import runpy
import argparse
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PROJECT_ROOT / 'evaluation/scripts'))
from groot_live_preview import PreviewPublisher
sys.path.insert(0, str(PROJECT_ROOT))
from benchmarks.b1k2026.evaluation.progress import TaskProgressMetric, TIMEOUT_MULTIPLIER
from benchmarks.b1k2026.evaluation.performance import RolloutPerformance
from contextlib import nullcontext


def preload_numba():
    # Isaac bundles an older coverage API, while the evaluator's Numba has
    # optional integration for a newer one. Simulation does not collect code
    # coverage: load Numba without that optional integration, without changing
    # either shared installation or the coverage module used by other code.
    missing = object()
    previous = sys.modules.get('coverage', missing)
    sys.modules['coverage'] = None
    try:
        import numba
        return numba
    finally:
        if previous is missing:
            sys.modules.pop('coverage', None)
        else:
            sys.modules['coverage'] = previous


def preload_transport():
    # Kit's pip archive contains websockets 12. Import the B1K-compatible
    # implementation before SimulationApp inserts that archive into sys.path.
    import websockets
    import websockets.asyncio.server
    import websockets.sync.client

    return {"websockets": websockets.__version__, "path": websockets.__file__}


def install_action_mux_client_contract(websocket_policy_class):
    """Honor the server's explicit per-step requirement at both replay layers."""
    if getattr(websocket_policy_class, "_action_mux_client_contract_installed", False):
        return False
    original_forward = websocket_policy_class.forward

    class ActionMuxSocketProxy:
        """Tap decoded response metadata without changing the websocket payload."""
        def __init__(self, connection, client, unpackb):
            self._connection = connection
            self._client = client
            self._unpackb = unpackb

        def __getattr__(self, name):
            return getattr(self._connection, name)

        def recv(self, *args, **kwargs):
            response = self._connection.recv(*args, **kwargs)
            if isinstance(response, str):
                return response
            decoded = self._unpackb(response)
            wire = decoded.get("action_mux") if isinstance(decoded, dict) else None
            if not isinstance(wire, dict):
                raise RuntimeError("Action Mux enabled response is missing action_mux metadata")
            self._client._action_mux_wire_pending = wire
            return response

        def confirm_applied(self, wire):
            """Fetch the committed send receipt after the environment applied it."""
            metadata = getattr(self._client, '_server_metadata', {}) or {}
            if metadata.get('action_mux_application_ack_required') is not True:
                return None
            self._connection.send(self._client._packer.pack({
                'action_mux_applied': {'connection_id': wire['connection_id'], 'tick': wire['tick']}}))
            payload = self._unpackb(self._connection.recv())
            committed = payload.get('action_mux_committed') if isinstance(payload, dict) else None
            if (not isinstance(committed, dict)
                    or committed.get('connection_id') != wire['connection_id']
                    or committed.get('tick') != wire['tick']
                    or any(committed.get(key) != wire.get(key)
                           for key in ('a_vla', 'a_final', 'source', 'rule_reason', 'rule_detail'))):
                raise RuntimeError('Action Mux committed server receipt differs from applied response')
            return committed

    def capture_mux_response(client):
        if not getattr(client, "_action_mux_wait_wrapped", False):
            original_wait = client._wait_for_server

            @wraps(original_wait)
            def wait_for_server(*args, **kwargs):
                connection, server_metadata = original_wait(*args, **kwargs)
                import importlib
                module = importlib.import_module(client.__class__.__module__)
                unpackb = getattr(client, "_action_mux_unpackb", None) or getattr(module, "unpackb", None)
                if not callable(unpackb):
                    raise RuntimeError("Action Mux client cannot decode response metadata")
                return ActionMuxSocketProxy(connection, client, unpackb), server_metadata

            client._wait_for_server = wait_for_server
            client._action_mux_wait_wrapped = True
        connection = getattr(client, "_ws", None)
        if connection is None or isinstance(connection, ActionMuxSocketProxy):
            return
        import importlib
        module = importlib.import_module(client.__class__.__module__)
        unpackb = getattr(client, "_action_mux_unpackb", None) or getattr(module, "unpackb", None)
        if not callable(unpackb):
            raise RuntimeError("Action Mux client cannot decode response metadata")
        proxy = ActionMuxSocketProxy(connection, client, unpackb)
        client._ws = proxy
        client._action_mux_wrapped_ws = proxy

    @wraps(original_forward)
    def forward(self, obs, *args, **kwargs):
        client = getattr(self, "policy", None)
        metadata = getattr(client, "_server_metadata", None)
        outer_cached = ("need_new_action" in obs and not obs["need_new_action"]
                        and self.last_action is not None)
        chunk = getattr(client, "_action_chunk", None)
        inner_cached = (chunk is not None
                        and client._action_chunk_index < chunk.shape[-2])
        if (client is not None and metadata is None and getattr(client, "_ws", None) is None
                and not outer_cached and not inner_cached):
            # reset normally connects first. Direct-forward clients need the
            # handshake before packing their first request as well. Preserve
            # the original no-network behavior when either cache can answer.
            wait_for_server = getattr(client, "_wait_for_server", None)
            if callable(wait_for_server):
                client._ws, metadata = wait_for_server()
                client._server_metadata = metadata
        if not isinstance(metadata, dict) or metadata.get("action_mux_per_step_required") is not True:
            return original_forward(self, obs, *args, **kwargs)
        if not isinstance(obs, dict):
            raise RuntimeError("Action Mux per-step service requires an observation dict")
        journal = getattr(client, '_action_mux_apply_journal', None)
        if journal is not None and journal.pending is not None:
            raise RuntimeError('previous Action Mux response has no successful application receipt')
        client._action_chunk_size = 0
        client._chunk_requests_supported = False
        client._action_chunk = None
        client._action_chunk_index = 0
        capture_mux_response(client)
        request = dict(obs)
        request["action_mux_per_step"] = True
        client._action_mux_wire_pending = None
        self.last_action = client.act(request).detach().cpu()
        wire = getattr(client, "_action_mux_wire_pending", None)
        if not isinstance(wire, dict):
            raise RuntimeError("Action Mux response was received without application metadata")
        from benchmarks.b1k2026.evaluation.action_mux_client import ActionMuxApplyJournal
        journal = getattr(client, "_action_mux_apply_journal", None)
        if journal is None:
            journal = ActionMuxApplyJournal()
            client._action_mux_apply_journal = journal
        journal.receive(wire)
        if metadata.get('aa_prefix') is True:
            journal.pending.update(client_action_dtype=str(self.last_action.dtype),
                                   client_action=self.last_action.reshape(-1).tolist())
        return self.last_action

    websocket_policy_class.forward = forward
    websocket_policy_class._action_mux_client_contract_installed = True
    return True


def action_mux_pending(evaluator, action):
    """Validate the command at the native application boundary before stepping."""
    client = getattr(getattr(evaluator, 'policy', None), 'policy', None)
    journal = getattr(client, '_action_mux_apply_journal', None)
    wire = getattr(journal, 'pending', None)
    if wire is not None:
        import torch
        actual = torch.as_tensor(action).detach().cpu().reshape(-1)
        if (getattr(client, '_server_metadata', None) or {}).get('aa_prefix') is True:
            decoded = evaluator.policy.last_action.detach().cpu().reshape(-1)
            expected = torch.as_tensor(wire['a_final'], dtype=decoded.dtype).reshape(-1)
            if (decoded.dtype not in (torch.float32, torch.float64)
                    or actual.dtype not in (torch.float32, torch.float64)
                    or not torch.equal(decoded, expected) or decoded.tolist() != wire['client_action']):
                raise RuntimeError('A/A decoded client action differs from the exact wire conversion')
            expected = expected.to(dtype=actual.dtype)
        else:
            expected = torch.as_tensor(wire.get('a_final')).to(dtype=actual.dtype).reshape(-1)
        if actual.shape != expected.shape or not torch.equal(actual, expected):
            raise RuntimeError('Action Mux final action differs from the action passed to env.step')
    return wire


def record_action_mux_robot_settings(evaluator, robot, output):
    """Export actual native settings for enabled full-task evaluation."""
    from benchmarks.b1k2026.evaluation.stage_native import (
        EVAL_BASE_LINK_MASS, EVAL_HEAD_HORIZONTAL_APERTURE,
        _head_sensor_name, read_robot_eval_settings)
    sensor = _head_sensor_name(evaluator.robot_camera_names)
    settings = read_robot_eval_settings(robot, sensor)
    if (abs(settings['head_horizontal_aperture'] - EVAL_HEAD_HORIZONTAL_APERTURE) > 1e-3
            or abs(settings['base_footprint_link_mass'] - EVAL_BASE_LINK_MASS) > 1e-3):
        raise RuntimeError('Action Mux native robot settings differ from 40mm/250kg protocol')
    path = Path(output) / 'robot_eval_settings.json'
    path.write_text(json.dumps(settings, sort_keys=True, indent=2) + '\n', encoding='utf-8')


def confirm_action_mux_application(evaluator, wire, action, robot, output, stem, control_tick):
    """Record measured state and fetch the send receipt after native apply succeeds."""
    if wire is None:
        return
    import torch
    from benchmarks.b1k2026.evaluation.action_mux_client import append_action_mux_applied
    client = evaluator.policy.policy
    if not callable(getattr(robot, 'get_proprioception', None)):
        raise RuntimeError('Action Mux cannot confirm post-step robot proprioception')
    measured_q, _ = robot.get_proprioception()
    measured_at = time.monotonic_ns()
    measured_q = torch.as_tensor(measured_q).detach().cpu().reshape(-1)
    if measured_q.numel() != 61:
        raise RuntimeError('Action Mux post-step proprioception must contain 61 values')
    row = dict(wire, rule_reason=wire.get('rule_reason', wire.get('transition_reason')),
               left_gripper_opening=measured_q[24:26].tolist(),
               right_gripper_opening=measured_q[49:51].tolist(),
               measured_state_source='post_env_step_robot_proprioception')
    metadata = getattr(client, '_server_metadata', {}) or {}
    if metadata.get('aa_prefix') is True:
        episode = getattr(evaluator, '_workbench_aa_episode', None)
        if (not episode or stem != f"{episode['instance_id']}_r{episode['rollout_id']}"
                or not evaluator._workbench_initial_scene_valid.get(0)
                or metadata.get('action_mux_application_ack_required') is not True):
            raise RuntimeError('A/A requires paired full-task scene and application ACK')
        state = evaluator.instance_eval_states[0]
        metric = next((m for m in state.metrics if isinstance(m, TaskProgressMetric)), None)
        if (metric is None or metric.motion is None or metric.motion.steps != control_tick
                or metric.motion.error or not control_tick):
            raise RuntimeError('A/A missing native post-step motion sample')
        row['common_motion'] = metric.motion.relative
        row['applied_action_dtype'] = str(torch.as_tensor(action).dtype)
        row['aa_episode'] = dict(episode, reset_attempt=evaluator._workbench_scene_attempt,
                                 policy_resets=evaluator._workbench_aa_resets,
                                 actual_seed=evaluator._workbench_actual_seed)
    path = Path(output) / 'action_mux_applied' / (stem + '.jsonl')
    append_action_mux_applied(path, row, monotonic_ns=time.monotonic_ns(),
        measured_q_actual=measured_q, measured_at_monotonic_ns=measured_at,
        control_tick=control_tick, applied_action=action)
    if metadata.get('action_mux_application_ack_required') is True:
        confirm = getattr(getattr(client, '_ws', None), 'confirm_applied', None)
        if not callable(confirm):
            raise RuntimeError('Action Mux application acknowledgement transport unavailable')
        committed = confirm(wire)
        if metadata.get('aa_prefix') is True and (
                (committed.get('aa_prefix') or {}).get('server_process') != metadata.get('aa_process')
                or committed.get('dispatch_status') != 'client_application_acknowledged'):
            raise RuntimeError('A/A application ACK process mismatch')
        if metadata.get('aa_prefix') is True:
            from benchmarks.b1k2026.evaluation.action_mux_client import archive_aa_records
            committed = archive_aa_records(output, committed, wire)
        server_path = Path(output) / 'action_mux_server' / path.name
        server_path.parent.mkdir(parents=True, exist_ok=True)
        with server_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(committed, allow_nan=False) + '\n')
    client._action_mux_apply_journal.commit_applied(wire['connection_id'], wire['tick'])


def preload_cffi():
    # B1K pins cffi==1.17.1. Reuse Isaac's matching Python/binary pair before
    # another library imports a backend from the shared dependency directory.
    isaac = Path(os.environ["ISAAC_PATH"])
    archive = isaac / "extscache" / "omni.kit.pip_archive-0.0.0+69cbf6ad.lx64.cp311" / "pip_prebundle"
    sys.path.insert(0, str(archive))
    try:
        import cffi
        import _cffi_backend

        cffi.FFI()
        if cffi.__version__ != "1.17.1" or _cffi_backend.__version__ != "1.17.1":
            raise RuntimeError("B1K-2026 requires a matched cffi 1.17.1 Python/binary pair")
        return {"cffi": cffi.__version__, "path": cffi.__file__, "backend": _cffi_backend.__file__}
    finally:
        sys.path.remove(str(archive))


def preserve_numba_imports(finder):
    original = finder.find_spec

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        # Kit's namespace resolution must remain active for omni/isaacsim.
        # This compiled dependency pair instead uses the loaded parent path.
        if path is not None and fullname.split(".", 1)[0] in {"numba", "llvmlite"}:
            return PathFinder.find_spec(fullname, path, target)
        return original(fullname, path, target)

    finder.find_spec = find_spec


def configure_simulation_app(output, startup_profile=None):
    import isaacsim
    import numba
    import llvmlite
    from omni.ext._impl.fast_importer import FastFinder

    preserve_numba_imports(FastFinder)

    original = isaacsim.SimulationApp

    @wraps(original)
    def simulation_app(config=None, *args, **kwargs):
        with startup_profile.measure("kit_start") if startup_profile is not None else nullcontext():
            app = original(config, *args, **kwargs)
        import carb.settings

        enabled = carb.settings.get_settings().get("/app/extensions/fastImporter/enabled")
        # Exercise the same lazy Numba runtime used by the controller after
        # real Kit initialization, not just an approximation of sys.path.
        import numpy as np
        import numba
        import numba.core.runtime.context
        import llvmlite

        @numba.njit
        def copy_array(value):
            return value.copy()

        np.testing.assert_array_equal(copy_array(np.arange(3.0)), np.arange(3.0))
        evidence = {
            "fast_importer_enabled": enabled,
            "numba": numba.__version__, "numba_path": numba.__file__,
            "runtime_path": numba.core.runtime.context.__file__,
            "llvmlite": llvmlite.__version__, "jit": "passed",
        }
        (output / "import_boundary.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print("V1.2 Kit import boundary: " + json.dumps(evidence), flush=True)
        return app

    isaacsim.SimulationApp = simulation_app


def _check_aa_process(metadata, expected):
    metadata = metadata if isinstance(metadata, dict) else {}
    if expected is not None or metadata.get('aa_prefix') is True:
        from benchmarks.b1k2026.inference.server import BEHAVIOR_SEED_SCHEDULE, validate_action_mux_settings
        if (not expected or metadata.get('aa_process') != expected or metadata.get('aa_prefix') is not True
                or metadata.get('behavior_seed') != 42 or metadata.get('behavior_seed_schedule') != BEHAVIOR_SEED_SCHEDULE
                or metadata.get('action_mux_settings') != validate_action_mux_settings('all_model')
                or metadata.get('action_mux_per_step_required') is not True
                or metadata.get('action_mux_application_ack_required') is not True):
            raise RuntimeError('A/A policy process or handshake differs from selected service')


def configure_recording(evaluator_class, *, steps_per_frame, seed, seed_stride, seed_everything,
                        output=None, native_diagnostics=None, public_task40_ids=None,
                        paired_instance_seeds=None, paired_resume_instances=None, startup_profile=None, aa_process=None, full_controls=None):
    """Sample only video writes; policy observations and simulation steps are untouched."""
    if paired_resume_instances is not None:
        from benchmarks.b1k2026.evaluation.full_scene_protocol import validate_paired_resume_instances
        if paired_instance_seeds is None or public_task40_ids is None:
            raise ValueError('paired resume requires public Task40 instances and a frozen seed map')
        from benchmarks.b1k2026.evaluation.full_scene_protocol import PAIRED_TASK40_INSTANCE_IDS
        if tuple(public_task40_ids) != PAIRED_TASK40_INSTANCE_IDS:
            raise ValueError('paired resume public instances differ from the frozen Task40 scene set')
        paired_resume_instances = validate_paired_resume_instances(
            paired_resume_instances, paired_instance_seeds)
    from benchmarks.b1k2026.task40_controls import WB, server_controls
    wb_enabled = bool(full_controls and full_controls.get(WB) == "v1")
    wire_controls = server_controls(full_controls or {})

    def corrected_actions(self, actions):
        # Access only after the native batch reset: scene/robot belong to this episode.
        from benchmarks.b1k2026.evaluation.wb_avoidance import Avoidance
        accessor = self.instance_eval_states[0].env_accessor
        if self._wb_controller is None:
            self._wb_controller = Avoidance.from_accessor(accessor)
        src = actions[0]
        nominal = src.reshape(-1)
        metric = next((m for m in getattr(self.instance_eval_states[0],"metrics",())
                       if isinstance(m,TaskProgressMetric)),None)
        op = getattr(metric,"contact_operation",None)
        stage = op.stage if op and op.tick == metric.steps else None
        out = self._wb_controller.step(nominal, accessor,stage=stage)
        if out is nominal:
            return actions
        result = actions.clone() if hasattr(actions, "clone") else actions.copy()
        result[0] = out.reshape(src.shape)
        return result

    original_run = evaluator_class.run
    if public_task40_ids is not None:
        from benchmarks.b1k2026.evaluation.full_scene_protocol import install_scene_guard
        install_scene_guard(evaluator_class, output)
    original_write = evaluator_class._write_video
    original_step = getattr(evaluator_class,'_step_fn',None)
    original_load_metrics = getattr(evaluator_class, 'load_metrics', None)
    original_apply = getattr(evaluator_class, '_apply_actions', None)
    original_batch = getattr(evaluator_class, '_batch_obs', None)

    def measure(self, name, **kwargs):
        profile = getattr(self, '_workbench_performance', None)
        return profile.measure(name, **kwargs) if profile is not None else nullcontext()

    def instrument(name, method_name, profile):
        original = getattr(evaluator_class, method_name, None)
        if original is not None:
            @wraps(original)
            def observed(self, *args, **kwargs):
                with profile(self, name):
                    return original(self, *args, **kwargs)
            setattr(evaluator_class, method_name, observed)

    if startup_profile is not None:
        original_init = evaluator_class.__init__

        @wraps(original_init)
        def initialize(self, *args, **kwargs):
            with startup_profile.measure('evaluator_construction'):
                original_init(self, *args, **kwargs)
            self._workbench_startup_timing = startup_profile.snapshot()

        evaluator_class.__init__ = initialize
        instrument('cold_environment_creation', 'load_env', lambda _self, name: startup_profile.measure(name))
        instrument('policy_initialization', 'load_policy', lambda _self, name: startup_profile.measure(name))

    if output is not None:
        instrument('instance_state_load', '_load_instance_state', measure)
        instrument('physics_settle_and_finalize', '_settle_and_finalize', measure)
        original_load_batch = getattr(evaluator_class, 'load_batch', None)
        if original_load_batch is not None:
            @wraps(original_load_batch)
            def load_batch(self, *args, **kwargs):
                # The scene guard may layer its temporary env.reset on top of this
                # one; time the real reset, not the guard's checks or state reloads.
                env = self.env
                reset = env.reset
                had_override = 'reset' in vars(env)
                override = vars(env).get('reset')

                @wraps(reset)
                def timed_reset(*reset_args, **reset_kwargs):
                    with measure(self, 'environment_reset'):
                        return reset(*reset_args, **reset_kwargs)

                object.__setattr__(env, 'reset', timed_reset)
                try:
                    with measure(self, 'batch_instance_setup'):
                        return original_load_batch(self, *args, **kwargs)
                finally:
                    if had_override:
                        object.__setattr__(env, 'reset', override)
                    else:
                        object.__delattr__(env, 'reset')

            evaluator_class.load_batch = load_batch

    def load_metrics(self, env_accessor):
        metrics = original_load_metrics(self, env_accessor)
        if output is not None:
            state = self.instance_eval_states[env_accessor.env_idx]
            scene_validity = (lambda i=env_accessor.env_idx:
                getattr(self, '_workbench_initial_scene_valid', {}).get(i)) if public_task40_ids is not None else None
            metric = TaskProgressMetric(env_accessor, state, output,
                lambda: self._workbench_rollout, self.human_stats['length'],capture_motion=True,
                native_diagnostics=native_diagnostics, initial_scene_valid=scene_validity)
            metric.performance = lambda: getattr(self, '_workbench_performance', None)
            metrics.append(metric)
        return metrics

    @wraps(original_run)
    def run(self, instances_to_run, **kwargs):
        rollout = kwargs.get('rollout_id', 0)
        if (paired_resume_instances is not None
                and (type(rollout) is not int or not 0 <= rollout < len(paired_resume_instances))):
            raise ValueError('paired resume rollout index is outside the explicit scene allocation')
        actual_seed = (seed + rollout * seed_stride) % 2**32
        if public_task40_ids is not None:
            from benchmarks.b1k2026.evaluation.full_scene_protocol import (
                rollout_instances, random_rollout_seed, paired_rollout_seed, append_receipt)
            if paired_resume_instances is not None:
                if len(instances_to_run) != 1:
                    raise ValueError('paired resume requires one public instance per isolated rollout')
                instances_to_run = [paired_resume_instances[rollout]]
            else:
                instances_to_run = rollout_instances(public_task40_ids, instances_to_run, rollout, seed_stride,
                                                     distinct=paired_instance_seeds is not None)
            actual_seed = (paired_rollout_seed(instances_to_run, paired_instance_seeds)
                           if paired_instance_seeds is not None else random_rollout_seed())
            append_receipt(output, dict(event="rollout", rollout_id=rollout,
                instance_ids=list(instances_to_run), seed=actual_seed,
                seed_mode='paired_public_instance' if paired_instance_seeds is not None else 'random'))
        seed_everything(actual_seed)
        self._workbench_actual_seed = actual_seed
        if aa_process is not None:
            self._workbench_aa_resets = 0
        if paired_instance_seeds is not None:
            self._workbench_aa_episode = dict(instance_id=int(instances_to_run[0]), rollout_id=rollout,
                startup_seed=seed, seed_stride=seed_stride, paired_instance_seeds=paired_instance_seeds)
        self._workbench_video_steps = {}
        self._workbench_rollout = rollout
        self._workbench_publishers = {}
        self._workbench_action_steps = {}
        self._workbench_started = time.monotonic()
        if full_controls:
            if (aa_process is not None or output is None or len(instances_to_run) != 1
                    or native_diagnostics or public_task40_ids is None):
                raise ValueError('full Task40 controls require one public instance per native worker')
            stem = f'{int(instances_to_run[0])}_r{int(rollout)}'
            self._task40_control_unit = {'unit_id': stem}
            journal = Path(output) / 'task40_control_applied' / (stem+'.jsonl')
            receipt = Path(output) / 'task40_control_receipts' / (stem+'.json')
            if journal.exists() or receipt.exists():
                raise RuntimeError('refusing to reuse a full Task40 application journal')
            if wb_enabled:
                from benchmarks.b1k2026.evaluation.wb_watchdog import RuntimeWatchdog
                self._wb_controller = None
                self._wb_partial = receipt.with_suffix(".partial.json")
                if self._wb_partial.exists():
                    raise RuntimeError("refusing to reuse a partial full Task40 receipt")
                self._wb_watch = RuntimeWatchdog(output, stem)
            if wire_controls and not hasattr(self, '_task40_control_terminal'):
                from benchmarks.b1k2026.inference.stage_chunk_ack import install_stage_chunk_ack_client
                self._task40_control_terminal = install_stage_chunk_ack_client(
                    self, output, lambda: self._task40_control_unit, lambda: self._workbench_action_steps.get(0, 0),
                    16 if wire_controls['task40_k16_ack'] else 1, full_controls=wire_controls,
                    client_transform=(lambda actions: corrected_actions(self, actions)) if wb_enabled else None)
        kwargs['video_fps'] = 20
        self._workbench_performance = RolloutPerformance() if output is not None else None
        original_forward=None
        if (output is not None or native_diagnostics) and hasattr(getattr(self,'policy',None),'forward'):
            original_forward=self.policy.forward
            def native_forward(*args,**kw):
                with measure(self, 'policy_forward_including_transport',
                             first_as='first_policy_forward_including_transport'):
                    if native_diagnostics and len(self.instance_eval_states)==1:
                        state=self.instance_eval_states[0]
                        metric=next((m for m in getattr(state,'metrics',[]) if isinstance(m,TaskProgressMetric)),None)
                        if metric is not None and metric.native_journal is not None:
                            return metric.native_journal.forward(self.policy,original_forward,metric.steps,*args,**kw)
                    return original_forward(*args,**kw)
            self.policy.forward=native_forward
        original_policy_reset = getattr(getattr(self, 'policy', None), 'reset', None)
        if output is not None and callable(original_policy_reset):
            @wraps(original_policy_reset)
            def policy_reset(*args, **kwargs):
                # The pinned WebSocket client connects lazily here on the first
                # rollout; on later rollouts this still measures the normal reset.
                with measure(self, 'policy_reset_including_transport'):
                    result = original_policy_reset(*args, **kwargs)
                    if aa_process is not None:
                        self._workbench_aa_resets += 1
                    return result
            self.policy.reset = policy_reset
        if wb_enabled:
            from benchmarks.b1k2026.evaluation.wb_watchdog import stop_guard
            restore_term = stop_guard()
        try:
            result = original_run(self, instances_to_run, **kwargs)
            if full_controls:
                ticks = self._workbench_action_steps.get(0,0)
                evidence = (self._task40_control_terminal(self._task40_control_unit) if wire_controls else
                            dict(native_applied_count=ticks, ack_count=None, complete=ticks > 0))
                if wb_enabled:
                    if self._wb_controller is None:
                        raise RuntimeError("no whole-body avoidance application evidence")
                    stats = self._wb_controller.receipt()
                    self._wb_watch.checkpoint(stats)
                    evidence.update(stats)
                    evidence["complete"] &= evidence["total_ticks"] == ticks
                receipt.parent.mkdir(parents=True, exist_ok=True)
                with receipt.open("x", encoding="utf-8") as stream:
                    json.dump(dict(task40_controls=full_controls, **evidence), stream, allow_nan=False)
                if not evidence["complete"]:
                    raise RuntimeError("incomplete full Task40 application receipts")
                if wb_enabled:
                    self._wb_partial.unlink(missing_ok=True)
            return result
        except BaseException:
            if wb_enabled and self._wb_controller is not None:
                # Preserve the recorded prefix, without fabricating successful ACKs.
                try:
                    partial(self)
                except (OSError, ValueError) as error:
                    print("Task40 partial receipt unavailable:", type(error).__name__, flush=True)
            raise
        finally:
            if wb_enabled:
                restore_term()
            if original_forward is not None:self.policy.forward=original_forward
            if output is not None and callable(original_policy_reset):
                self.policy.reset = original_policy_reset
            try:
                for publisher in self._workbench_publishers.values():
                    publisher.close()
            finally:
                if self._workbench_performance is not None:
                    report = self._workbench_performance.snapshot()
                    startup = getattr(self, '_workbench_startup_timing', None)
                    if rollout == 0 and startup is not None:
                        report['startup'] = startup
                    print('B1K_PERFORMANCE '+json.dumps(dict(rollout_id=rollout, final=True, **report)), flush=True)

    def partial(self):
        from benchmarks.b1k2026.evaluation.wb_watchdog import atomic_partial
        stats = self._wb_controller.receipt()
        try:
            atomic_partial(self._wb_partial, dict(task40_controls=full_controls, complete=False,
                           native_applied_count=None, ack_count=None, **stats))
        except OSError as exc:
            print("Task40 partial receipt unavailable:", type(exc).__name__, flush=True)
        self._wb_watch.checkpoint(stats)

    def step(self, active_env_indices):
        with measure(self, 'native_step', first_as='first_native_step'):
            result = original_step(self, active_env_indices)
        if output is None:
            return result
        profile = self._workbench_performance
        if profile.steps == 0:
            profile.mark('first_native_step_completed')
        with measure(self, 'preview'):
            publish_preview(self, active_env_indices)
        profile.steps += 1
        if profile.steps % 128 == 0:
            print('B1K_PERFORMANCE '+json.dumps(dict(rollout_id=self._workbench_rollout,
                final=False, **profile.snapshot())), flush=True)
        return result

    def monitored_step(self, active_env_indices):
        result = step(self, active_env_indices)
        profile = self._workbench_performance
        if profile.steps % 128 == 0:
            self._wb_watch.native_window(profile.steps, profile.totals["native_step"][1])
        if self._wb_controller is not None and (profile.steps == 300 or profile.steps % 500 == 0):
            partial(self)
        return result

    def publish_preview(self, active_env_indices):
        public = output.parent if output.name.startswith('env') and output.name[3:].isdigit() else output
        slot = int(output.name[3:]) if public != output else 0
        gpu = int(os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0])
        for env_idx in active_env_indices:
            state=self.instance_eval_states[env_idx]
            publisher=self._workbench_publishers.get(env_idx)
            if publisher is None:
                publisher=PreviewPublisher(public,dict(public_output_dir=str(public),gpu_index=gpu,
                    task_id=int(state.obs['task_id'].item())),slot+env_idx)
                publisher.reset(dict(instance_id=state.instance_id,
                    seed=self._workbench_actual_seed,episode_number=self._workbench_rollout+1))
                self._workbench_publishers[env_idx]=publisher
            count=self._workbench_action_steps.get(env_idx,0)+1
            self._workbench_action_steps[env_idx]=count
            progress = next((m.snapshot() for m in getattr(state, 'metrics', [])
                             if isinstance(m, TaskProgressMetric)), {})
            publisher.progress(action_steps=count,elapsed_s=time.monotonic()-self._workbench_started,
                               **{k: v for k, v in progress.items() if k not in ('action_steps', 'duration_s')})
            # Reuse the three existing policy observations; no render or sim step.
            if publisher.requested():
                observation={key:state.obs[self.robot_camera_names[name]+'::rgb'].detach().cpu().numpy()
                             for name,_,key in __import__('groot_live_preview').CAMERAS
                             if self.robot_camera_names.get(name,'')+'::rgb' in state.obs}
                publisher.publish(observation,action_steps=count,outer_steps=count)

    @wraps(original_write)
    def write(self, state):
        key = id(state)
        step = self._workbench_video_steps.get(key, 0)
        self._workbench_video_steps[key] = step + 1
        if step % steps_per_frame == 0:
            with measure(self, 'video_write'):
                return original_write(self, state)

    if original_apply is not None:
        @wraps(original_apply)
        def apply(self, *args, **kwargs):
            active_env_indices = args[1] if len(args) > 1 else kwargs.get('active_env_indices')
            client = getattr(getattr(self, 'policy', None), 'policy', None)
            journal = getattr(client, '_action_mux_apply_journal', None)
            wire = getattr(journal, 'pending', None)
            _check_aa_process(getattr(client, '_server_metadata', None), aa_process)
            if aa_process is not None and (wire is None or self._workbench_aa_resets != 1):
                raise RuntimeError('A/A requires one native policy reset and a pending application')
            if wire is not None and len(active_env_indices or ()) != 1:
                raise RuntimeError("Action Mux application receipt requires exactly one active logical environment")
            if wire is not None and output is None:
                raise RuntimeError("Action Mux application receipt requires an evaluation output directory")
            if wire is not None:
                env_idx = active_env_indices[0]
                action = args[0] if args else kwargs.get('actions')
                action_mux_pending(self, action[env_idx])
                if not getattr(self, '_workbench_mux_settings_recorded', False):
                    robot = self.instance_eval_states[env_idx].env_accessor.robot
                    record_action_mux_robot_settings(self, robot, output)
                    self._workbench_mux_settings_recorded = True
            if wb_enabled and not wire_controls:
                if list(active_env_indices) != [0]:
                    raise ValueError("whole-body avoidance requires one active environment")
                if args:
                    args = (corrected_actions(self,args[0]), *args[1:])
                else:
                    kwargs["actions"] = corrected_actions(self,kwargs["actions"])
            with measure(self, 'apply_actions_sim_render_metrics'):
                result = original_apply(self, *args, **kwargs)
            if wire is None:
                return result

            env_idx = active_env_indices[0]
            action = args[0] if args else kwargs.get('actions')
            state = self.instance_eval_states[env_idx]
            robot = getattr(state.env_accessor, 'robot', None)
            control_tick = next((metric.steps for metric in getattr(state, 'metrics', [])
                                 if isinstance(metric, TaskProgressMetric)), None)
            confirm_action_mux_application(self, wire, action[env_idx], robot, output,
                f'{state.instance_id}_r{self._workbench_rollout}', control_tick)
            return result
        evaluator_class._apply_actions = apply
    if original_batch is not None:
        @wraps(original_batch)
        def batch(self, *args, **kwargs):
            with measure(self, 'batch_observations'):
                return original_batch(self, *args, **kwargs)
        evaluator_class._batch_obs = batch

    evaluator_class.run = run
    evaluator_class._write_video = write
    if original_step is not None:
        evaluator_class._step_fn = wraps(original_step)(monitored_step if wb_enabled else step)
    if original_load_metrics is not None:
        evaluator_class.load_metrics = wraps(original_load_metrics)(load_metrics)


def parse_wrapper_args(argv=None):
    """Parse local wrapper arguments before starting the simulation runtime."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--b1k2026-seed", required=True, type=int)
    parser.add_argument("--b1k2026-seed-stride", type=int, default=1)
    parser.add_argument("--b1k2026-video-steps", type=int, default=1)
    parser.add_argument("--b1k2026-paired-instance-seeds", type=json.loads)
    parser.add_argument("--b1k2026-paired-resume-instances", type=json.loads)
    parser.add_argument("--task40-wb-avoidance", choices=("off","v1"), default="off")
    parser.add_argument("--task40-k16-ack", action="store_true")
    parser.add_argument("--task40-gripper-open-confirm-ticks", type=int, choices=(0, 2, 3), default=0)
    parser.add_argument("--native-diagnostic-spec", type=Path)
    return parser.parse_known_args(argv)


def main():
    startup = RolloutPerformance()
    wrapper, upstream_args = parse_wrapper_args()
    if not 0 <= wrapper.b1k2026_seed < 2**32:
        raise ValueError("B1K-2026 evaluation seed must be in [0, 2**32)")
    if wrapper.b1k2026_seed_stride < 1 or wrapper.b1k2026_video_steps < 1:
        raise ValueError('seed stride and video sampling interval must be positive')
    from benchmarks.b1k2026.task40_controls import controls
    selected = controls(vars(wrapper))
    if selected and (wrapper.native_diagnostic_spec or os.environ.get("B1K2026_AA_PROCESS")
            or "--task-name" not in upstream_args
            or upstream_args[upstream_args.index("--task-name")+1:][:1] != ["make_microwave_popcorn"]):
        raise ValueError("full Task40 controls cannot alter other tasks, A/A or diagnostic capture")
    sys.argv = [sys.argv[0], *upstream_args]
    # Pin Isaac's matching CFFI Python/binary pair before OmniGibson or its
    # dependencies have a chance to import the other shared runtime's backend.
    with startup.measure('wrapper_dependency_preload'):
        print("V1.2 evaluator CFFI: " + json.dumps(preload_cffi()), flush=True)
        preload_numba()
        from omnigibson.eval.utils import eval_utils as eval_seed_module
        eval_seed_module.DEFAULT_EVAL_SEED = wrapper.b1k2026_seed
        print("V1.2 evaluator transport: " + json.dumps(preload_transport()), flush=True)
    output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    configure_simulation_app(output, startup)
    with startup.measure('native_evaluator_import'):
        from omnigibson.eval import evaluator as native_evaluator
        from omnigibson.eval import policies as native_policies
    install_action_mux_client_contract(native_policies.WebsocketPolicy)
    native_evaluator.EVAL_TIMEOUT_MULTIPLIER = TIMEOUT_MULTIPLIER
    BatchedEvaluator = native_evaluator.BatchedEvaluator
    native_diagnostics=json.loads(wrapper.native_diagnostic_spec.read_text()) if wrapper.native_diagnostic_spec else None
    task40_ids = None
    mode = upstream_args[upstream_args.index("--mode") + 1] if "--mode" in upstream_args else "public_test"
    task = upstream_args[upstream_args.index("--task-name") + 1] if "--task-name" in upstream_args else None
    if task == "make_microwave_popcorn" and mode == "public_test":
        task40_ids = tuple(int(i) for i in eval_seed_module.TEST_INSTANCE_IDS[:eval_seed_module.NUM_PUBLIC_TEST_INSTANCES])
    paired_instance_seeds = wrapper.b1k2026_paired_instance_seeds
    paired_resume_instances = wrapper.b1k2026_paired_resume_instances
    if paired_instance_seeds is not None:
        if task40_ids is None:
            raise ValueError('paired public-instance seeds are only supported for public Task40')
        from benchmarks.b1k2026.evaluation.full_scene_protocol import paired_task40_instances
        task40_ids, paired_instance_seeds = paired_task40_instances(task40_ids, paired_instance_seeds)
    elif paired_resume_instances is not None:
        raise ValueError('paired resume instances require a frozen paired seed map')
    configure_recording(BatchedEvaluator, steps_per_frame=wrapper.b1k2026_video_steps,
                        seed=wrapper.b1k2026_seed, seed_stride=wrapper.b1k2026_seed_stride,
                        seed_everything=eval_seed_module.seed_everything,output=output,
                        native_diagnostics=native_diagnostics, public_task40_ids=task40_ids,
                        paired_instance_seeds=paired_instance_seeds,
                        paired_resume_instances=paired_resume_instances, startup_profile=startup,
                        aa_process=json.loads(os.environ.get('B1K2026_AA_PROCESS', 'null')), full_controls=selected)
    print(f"B1K-2026 evaluator seed: {wrapper.b1k2026_seed}", flush=True)
    runpy.run_module("omnigibson.eval.eval", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
