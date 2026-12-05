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


def session_server_class(upstream_server, wrapper_class):
    class SessionPolicyServer(upstream_server):
        def __init__(self, policy, host='0.0.0.0', port=8000, metadata=None):
            super().__init__(policy, host, port, dict(metadata or {},
                session_isolation=SESSION_ISOLATION, max_envs_per_service=MAX_ENVIRONMENTS))
            self._connections = 0

        async def _handler(self, websocket):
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
                connection = upstream_server(wrapper, self._host, self._port, self._metadata)
                await connection._handler(websocket)
            finally:
                if wrapper is not None:
                    wrapper.reset()
                self._connections -= 1

    return SessionPolicyServer


@contextmanager
def isolated_sessions(server_module, wrapper_module):
    original = server_module.WebsocketPolicyServer
    server_module.WebsocketPolicyServer = session_server_class(original, wrapper_module.B1KPolicyWrapper)
    try:
        yield
    finally:
        server_module.WebsocketPolicyServer = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-script', required=True)
    parser.add_argument('--text-prompt')
    parser.add_argument('--kinematic-runtime')
    args, upstream_args = parser.parse_known_args()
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
    with isolated_sessions(websocket_b1k_server, eval_b1k_wrapper):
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
