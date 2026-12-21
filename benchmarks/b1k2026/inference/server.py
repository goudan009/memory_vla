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


def session_server_class(upstream_server, wrapper_class, diagnostic=None, residual=None, behavior=None, visual=None, state_drift=None, native_diagnostic=None, execution_steps=None):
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
            super().__init__(policy, host, port, dict(metadata or {},
                session_isolation=SESSION_ISOLATION, max_envs_per_service=MAX_ENVIRONMENTS,
                **behavior_metadata))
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
            self._connections += 1
            wrapper = None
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
                from benchmarks.b1k2026.inference.action_safety import install_action_safety_gate
                install_action_safety_gate(wrapper)
                connection = upstream_server(wrapper, self._host, self._port, self._metadata)
                await connection._handler(websocket)
            finally:
                if wrapper is not None:
                    wrapper.reset()
                self._connections -= 1

    return SessionPolicyServer


@contextmanager
def isolated_sessions(server_module, wrapper_module, diagnostic=None, residual=None, behavior=None, visual=None, state_drift=None, native_diagnostic=None, execution_steps=None):
    original = server_module.WebsocketPolicyServer
    server_module.WebsocketPolicyServer = session_server_class(original, wrapper_module.B1KPolicyWrapper, diagnostic, residual, behavior, visual, state_drift, native_diagnostic, execution_steps)
    try:
        yield
    finally:
        server_module.WebsocketPolicyServer = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-script', required=True)
    parser.add_argument('--execution-steps', type=int)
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
    with isolated_sessions(websocket_b1k_server, eval_b1k_wrapper, diagnostic, residual, behavior, visual, state_drift, native_diagnostic, args.execution_steps):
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
