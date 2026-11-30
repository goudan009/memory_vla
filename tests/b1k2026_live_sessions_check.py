"""Protocol smoke check of an idle, Workbench-started real policy service.

Uses synthetic observations; this does not measure simulation success rates.
Run with the registered N1.7 Python and an explicit ws:// endpoint.
"""
import argparse
import asyncio
from contextlib import AsyncExitStack
import json
from pathlib import Path
import time

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

import gr00t
from gr00t.configs.data.embodiment_configs import ROBOT_OBS_CONFIGS
from gr00t.eval.eval_b1k_wrapper import load_modality_config
from gr00t.policy import websocket_b1k_server as protocol


async def check(endpoint):
    config = Path(gr00t.__file__).parents[1] / 'examples/b1k/r1pro.py'
    load_modality_config(str(config))
    robot = ROBOT_OBS_CONFIGS['new_embodiment']
    latencies = []

    async def client(stack):
        socket = await stack.enter_async_context(connect(endpoint, ping_interval=None))
        metadata = protocol.unpackb(await asyncio.wait_for(socket.recv(), 30))
        assert metadata['session_isolation'] == 'connection-v1', metadata
        assert metadata['max_envs_per_service'] == 4, metadata
        return socket

    async def act(socket, slot, step):
        obs = {f"{robot['name']}::proprio": np.zeros(61, dtype=np.float32)}
        obs.update({name: np.full((224, 224, 3), 20 * slot + step, dtype=np.uint8)
                    for name in robot['observation'].values()})
        started = time.monotonic()
        await socket.send(protocol.packb(obs))
        result = protocol.unpackb(await asyncio.wait_for(socket.recv(), 180))
        action = result['action']
        assert action.shape == (23,), action.shape
        assert np.isfinite(action).all(), action
        latencies.append(time.monotonic() - started)

    async with AsyncExitStack() as stack:
        clients = [await client(stack) for _ in range(4)]
        async with connect(endpoint, ping_interval=None) as fifth:
            try:
                await fifth.recv()
            except ConnectionClosed as error:
                assert error.rcvd.code == 1013, error
            else:
                raise AssertionError('Fifth connection must be rejected')
        for step in range(12):
            if step == 5:
                await clients[0].send(protocol.packb({'reset': True}))
            await asyncio.gather(*(act(socket, slot, step)
                                   for slot, socket in enumerate(clients)))
            print(json.dumps({'step': step + 1, 'finite_actions': len(latencies)}), flush=True)
        await clients[0].close()
        clients[0] = await client(stack)
        await asyncio.gather(*(act(socket, slot, 12) for slot, socket in enumerate(clients)))
    print(json.dumps(dict(status='PASS', endpoint=endpoint, connections=4,
        finite_actions=len(latencies), action_dim=23, reset=True, reconnect=True,
        capacity_rejection=1013, observations='synthetic',
        latency_seconds={'median': float(np.median(latencies)),
                         'p95': float(np.percentile(latencies, 95)), 'max': max(latencies)})), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('endpoint', help='An idle ws:// service started through Workbench')
    asyncio.run(check(parser.parse_args().endpoint))
