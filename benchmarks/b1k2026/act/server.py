"""B1K-2026 WebSocket server for an official LeRobot ACT checkpoint."""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import functools
import http
import logging
from pathlib import Path
import time
import traceback
from typing import Any

from benchmarks.b1k2026.act import CHUNK_SIZE, METHOD_FAMILY, N_ACTION_STEPS
from benchmarks.b1k2026.act.runtime import ACTION_CHUNK_REQUEST_KEY, OfficialACTRuntime

LOGGER = logging.getLogger(__name__)


def pack_array(value):
    import numpy as np

    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"unsupported msgpack array dtype: {value.dtype}")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    return value


def unpack_array(value):
    import numpy as np

    if b"__ndarray__" in value:
        return np.ndarray(
            buffer=value[b"data"],
            dtype=np.dtype(value[b"dtype"]),
            shape=value[b"shape"],
        )
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


Packer = functools.partial(__import__("msgpack").Packer, default=pack_array)
packb = functools.partial(__import__("msgpack").packb, default=pack_array, strict_types=False)
unpackb = functools.partial(__import__("msgpack").unpackb, object_hook=unpack_array)


def _health_check(connection, request):
    if getattr(request, "path", None) == "/healthz":
        if hasattr(connection, "respond"):
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        return http.HTTPStatus.OK, {"Content-Type": "text/plain"}, b"OK\n"
    return None


class ChunkSession:
    """One connection-local ACT action queue; never both slices and caches."""

    def __init__(self, runtime: OfficialACTRuntime):
        self.runtime = runtime
        self.action_chunk = None
        self.action_index = 0

    def reset(self) -> None:
        self.runtime.reset()
        self.action_chunk = None
        self.action_index = 0

    def act(self, obs: dict[str, Any], requested_chunk: int | None) -> dict[str, Any]:
        import torch

        if requested_chunk is not None:
            if type(requested_chunk) is not int or requested_chunk < 2:
                raise ValueError("__action_chunk_size__ must be an integer greater than one")
            if requested_chunk > N_ACTION_STEPS:
                raise ValueError(
                    f"ACT serves at most {N_ACTION_STEPS} postprocessed actions per replan; "
                    f"client requested {requested_chunk}"
                )
            raw_chunk = self.runtime.predict_chunk(obs)[..., :requested_chunk, :]
            self.action_chunk = None
            self.action_index = 0
            return {
                "action": raw_chunk[..., 0, :].numpy(),
                "action_chunk": raw_chunk.numpy(),
            }

        if self.action_chunk is None or self.action_index >= self.action_chunk.shape[-2]:
            self.action_chunk = self.runtime.predict_chunk(obs)[..., :N_ACTION_STEPS, :]
            self.action_index = 0
        action = self.action_chunk[..., self.action_index, :]
        self.action_index += 1
        if not isinstance(action, torch.Tensor):
            raise TypeError("ACT action is not a tensor")
        return {"action": action.numpy()}


class ACTPolicyServer:
    def __init__(self, runtime: OfficialACTRuntime, host: str, port: int):
        self.runtime = runtime
        self.host = host
        self.port = port
        self._connections = 0
        self.metadata = {
            "benchmark": "b1k2026",
            "method_family": METHOD_FAMILY,
            "implementation": "huggingface/lerobot",
            "policy": "act",
            "chunk_size": CHUNK_SIZE,
            "n_action_steps": N_ACTION_STEPS,
            "temporal_ensemble": False,
            "session_isolation": "connection-v1",
            "max_envs_per_service": 4,
            "checkpoint": str(runtime.checkpoint),
        }

    async def run(self) -> None:
        import websockets.asyncio.server as websocket_server

        async with websocket_server.serve(
            self._handler,
            self.host,
            self.port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            LOGGER.info("ACT policy server listening on %s:%s", self.host, self.port)
            await server.serve_forever()

    async def _handler(self, websocket) -> None:
        import websockets

        max_connections = self.metadata["max_envs_per_service"]
        if self._connections >= max_connections:
            await websocket.close(
                code=1013,
                reason=f"ACT service already has {max_connections} active environments",
            )
            return
        self._connections += 1
        session = ChunkSession(self.runtime)
        packer = Packer()
        previous_total = None
        try:
            await websocket.send(packer.pack(self.metadata))
            while True:
                started = time.monotonic()
                request = unpackb(await websocket.recv(), strict_map_key=False)
                if request.get("reset") is True:
                    session.reset()
                    continue
                requested = request.pop(ACTION_CHUNK_REQUEST_KEY, None)
                infer_started = time.monotonic()
                response = session.act(deepcopy(request), requested)
                infer_ms = (time.monotonic() - infer_started) * 1000
                response["server_timing"] = {"infer_ms": infer_ms}
                if previous_total is not None:
                    response["server_timing"]["prev_total_ms"] = previous_total * 1000
                await websocket.send(packer.pack(response))
                previous_total = time.monotonic() - started
        except websockets.ConnectionClosed:
            return
        except Exception:
            LOGGER.error("ACT connection failed:\n%s", traceback.format_exc())
            await websocket.close(code=1011, reason="ACT inference failed; see server log")
        finally:
            self._connections -= 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if not 1024 <= args.port <= 65535:
        raise ValueError("port must be in 1024..65535")
    runtime = OfficialACTRuntime.load(args.checkpoint, device=args.device)
    asyncio.run(ACTPolicyServer(runtime, args.host, args.port).run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
