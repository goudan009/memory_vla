"""CPU integration against the pinned GR00T wrapper and real websocket codec.

Run with the existing N1.7 Python (no model weights or simulator needed).
"""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.eval.eval_b1k_wrapper import B1KPolicyWrapper, load_modality_config
from gr00t.policy import websocket_b1k_server as protocol

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.b1k2026.inference.action_safety import install_action_safety_gate
from benchmarks.b1k2026.inference.server import session_server_class


class Sessions(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import gr00t
        upstream = Path(gr00t.__file__).parents[1]
        config = upstream / 'examples/b1k/r1pro.py'
        load_modality_config(str(config))
        self.modality = json.loads(config.with_suffix('.json').read_text())
        self.loads = 0
        self.wrappers = []
        self.calls = 0
        self.model_fail = False

        def model_action(obs):
            self.calls += 1
            if self.model_fail:
                raise ValueError('deliberate broken observation')
            value = next(iter(obs['state'].values()))[0, 0, 0]
            actions = {key: np.full((1, 16, shape['end'] - shape['start']), value, dtype=np.float32)
                       for key, shape in self.modality['action'].items()}
            return actions, {}

        def load_model():
            self.loads += 1
            return SimpleNamespace(embodiment_tag=EmbodimentTag.NEW_EMBODIMENT, get_action=model_action)

        self.model = load_model()
        self.template = self.wrapper()

        def create(**kwargs):
            wrapper = B1KPolicyWrapper(**kwargs)
            self.wrappers.append(wrapper)
            return wrapper

        self.server = session_server_class(protocol.WebsocketPolicyServer, create)(self.template)
        self.transport = await serve(self.server._handler, '127.0.0.1', 0, compression=None)
        self.url = 'ws://127.0.0.1:' + str(self.transport.sockets[0].getsockname()[1])

    async def asyncTearDown(self):
        self.transport.close()
        await self.transport.wait_closed()

    async def test_run_preserves_protocol_and_disables_server_pings(self):
        captured = {}

        class Server:
            async def serve_forever(self):
                return

        class ServeContext:
            async def __aenter__(self):
                return Server()

            async def __aexit__(self, exc_type, exc, traceback):
                return False

        def fake_serve(handler, host, port, **kwargs):
            captured.update(handler=handler, host=host, port=port, kwargs=kwargs)
            return ServeContext()

        with patch.object(protocol._server, 'serve', fake_serve):
            await self.server.run()

        self.assertIs(captured['handler'].__self__, self.server)
        self.assertEqual(captured['host'], '0.0.0.0')
        self.assertEqual(captured['port'], 8000)
        self.assertEqual(captured['kwargs'], {
            'compression': None,
            'max_size': None,
            'process_request': protocol._health_check,
            'ping_interval': None,
            'ping_timeout': None,
        })

    def wrapper(self):
        return B1KPolicyWrapper(self.model, EmbodimentTag.NEW_EMBODIMENT,
                                self.modality, text_prompt='unchanged task', obs_size=(8, 8))

    def observation(self, value):
        robot = self.template.robot_obs
        obs = {f"{robot['name']}::proprio": np.full(61, value, dtype=np.float32)}
        obs.update({key: np.zeros((8, 8, 3), dtype=np.uint8) for key in robot['observation'].values()})
        return obs

    async def client(self):
        client = await connect(self.url)
        metadata = protocol.unpackb(await client.recv())
        self.assertEqual(metadata['session_isolation'], 'connection-v1')
        self.assertEqual(metadata['max_envs_per_service'], 4)
        return client

    async def act(self, client, value):
        await client.send(protocol.packb(self.observation(value)))
        return protocol.unpackb(await client.recv())['action']

    async def exercise(self, count):
        clients = [await self.client() for _ in range(count)]
        references = [install_action_safety_gate(self.wrapper()) for _ in clients]
        try:
            # Longer than the five-history window: interleaving must match
            # independent official wrappers exactly, including the grippers.
            for step in range(12):
                for slot in reversed(range(count)):
                    if step == 5 and slot == 0:
                        await clients[slot].send(protocol.packb({'reset': True}))
                        references[slot].reset()
                    value = slot * 100 + step
                    actual = await self.act(clients[slot], value)
                    expected = references[slot].act(self.observation(value)).numpy()
                    np.testing.assert_array_equal(actual, expected)
            self.assertEqual(self.loads, 1)
            self.assertTrue(all(w.policy is self.model for w in self.wrappers))
            self.assertEqual(len({id(w.action_buffer) for w in self.wrappers}), count)
        finally:
            for client in clients:
                await client.close()
        # Disconnect discards that connection's state and frees its slot.
        async with await self.client() as replacement:
            expected = install_action_safety_gate(self.wrapper()).act(self.observation(77)).numpy()
            np.testing.assert_array_equal(await self.act(replacement, 77), expected)

    async def test_two_sessions(self):
        await self.exercise(2)

    async def test_four_sessions(self):
        await self.exercise(4)

    async def test_full_capacity_and_failure_only_close_the_affected_connection(self):
        clients = [await self.client() for _ in range(4)]
        try:
            async with connect(self.url) as fifth:
                with self.assertRaises(ConnectionClosed) as closed:
                    await fifth.recv()
                self.assertEqual(closed.exception.rcvd.code, 1013)
            self.model_fail = True
            with self.assertRaises(ConnectionClosed):
                await self.act(clients[0], 1)
            self.model_fail = False
            expected = install_action_safety_gate(self.wrapper()).act(self.observation(2)).numpy()
            np.testing.assert_array_equal(await self.act(clients[1], 2), expected)
            async with await self.client() as replacement:
                self.assertEqual((await self.act(replacement, 3)).shape, (23,))
        finally:
            for client in clients:
                await client.close()


if __name__ == '__main__':
    unittest.main()
