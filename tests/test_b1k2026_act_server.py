import asyncio
import json
import unittest
from pathlib import Path
import tempfile

import torch

from benchmarks.b1k2026.act import CHUNK_SIZE, N_ACTION_STEPS
from benchmarks.b1k2026.act.inference import ACTInferenceManager
from benchmarks.b1k2026.act.server import ACTPolicyServer, ChunkSession


class FakeRuntime:
    def __init__(self):
        self.calls = 0
        self.resets = 0
        self.checkpoint = Path("/tmp/fake-act-checkpoint")
        self.chunk = torch.arange(CHUNK_SIZE * 23, dtype=torch.float32).reshape(1, CHUNK_SIZE, 23)

    def predict_chunk(self, observation):
        self.calls += 1
        return self.chunk

    def reset(self):
        self.resets += 1


class ACTChunkSessionTest(unittest.TestCase):
    def test_server_side_queue_replans_once_per_eight_actions(self):
        runtime = FakeRuntime()
        session = ChunkSession(runtime)
        actions = [session.act({"frame": index}, None)["action"] for index in range(9)]
        self.assertEqual(runtime.calls, 2)
        for index, action in enumerate(actions[:8]):
            self.assertTrue(torch.equal(torch.from_numpy(action), runtime.chunk[:, index, :]))
        self.assertTrue(torch.equal(torch.from_numpy(actions[8]), runtime.chunk[:, 0, :]))

    def test_client_chunk_requests_are_postprocessed_and_sliced_once(self):
        runtime = FakeRuntime()
        session = ChunkSession(runtime)
        response = session.act({}, N_ACTION_STEPS)
        chunk = torch.from_numpy(response["action_chunk"])
        action = torch.from_numpy(response["action"])
        self.assertEqual(tuple(chunk.shape), (1, N_ACTION_STEPS, 23))
        self.assertTrue(torch.equal(action, chunk[..., 0, :]))
        with self.assertRaises(ValueError):
            session.act({}, N_ACTION_STEPS + 1)

    def test_reset_clears_chunk_and_policy_state(self):
        runtime = FakeRuntime()
        session = ChunkSession(runtime)
        session.act({}, None)
        session.act({}, None)
        session.reset()
        self.assertIsNone(session.action_chunk)
        self.assertEqual(session.action_index, 0)
        self.assertEqual(runtime.resets, 1)
        session.act({}, None)
        self.assertEqual(runtime.calls, 2)


class FakeWebsocket:
    def __init__(self):
        self.requests = asyncio.Queue()
        self.sent = []
        self.closed = []

    async def recv(self):
        return await self.requests.get()

    async def send(self, payload):
        self.sent.append(payload)

    async def close(self, code=1000, reason=""):
        self.closed.append((code, reason))


class ACTServerConnectionLimitTest(unittest.IsolatedAsyncioTestCase):
    async def test_fifth_environment_is_rejected_and_disconnect_releases_slot(self):
        server = ACTPolicyServer(FakeRuntime(), "127.0.0.1", 5599)
        clients = [FakeWebsocket() for _ in range(5)]
        tasks = [asyncio.create_task(server._handler(client)) for client in clients[:4]]

        deadline = asyncio.get_running_loop().time() + 1
        while not all(client.sent for client in clients[:4]):
            if asyncio.get_running_loop().time() >= deadline:
                self.fail("active ACT connections did not publish metadata")
            await asyncio.sleep(0)
        self.assertEqual(server._connections, 4)

        await server._handler(clients[4])
        self.assertEqual(clients[4].sent, [])
        self.assertEqual(clients[4].closed[0][0], 1013)
        self.assertEqual(server._connections, 4)

        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.assertEqual(server._connections, 0)

        replacement = FakeWebsocket()
        replacement_task = asyncio.create_task(server._handler(replacement))
        await asyncio.sleep(0)
        self.assertEqual(server._connections, 1)
        replacement_task.cancel()
        await asyncio.gather(replacement_task, return_exceptions=True)
        self.assertEqual(server._connections, 0)


class ACTInferenceContractTest(unittest.TestCase):
    def test_checkpoint_policy_accepts_only_managed_pretrained_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            step = Path(temporary) / "checkpoints/000100"
            policy = step / "pretrained_model"
            policy.mkdir(parents=True)
            self.assertEqual(ACTInferenceManager._checkpoint_policy(policy), policy.resolve())
            with self.assertRaises(ValueError):
                ACTInferenceManager._checkpoint_policy(step)

    def test_options_discover_only_complete_managed_act_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manager = ACTInferenceManager(root)
            run = (
                root
                / "Output/B1k2026/engineering/act-workbench-integration/runs"
                / "b1k2026__act__task40__engineering001"
            )
            step = run / "checkpoints/000100"
            policy = step / "pretrained_model"
            policy.mkdir(parents=True)
            (policy / "config.json").write_text('{"type":"act"}')
            (step / "training_state").mkdir()
            (run / "job.json").write_text(
                json.dumps(
                    {
                        "run": run.name,
                        "run_id": run.name,
                        "method_family": "ACT",
                        "output": str(run),
                        "state": "complete",
                        "status": "complete",
                        "notes": "ACT 工程验收",
                        "config": {"steps": 100},
                    }
                )
            )
            incomplete = run / "checkpoints/000200/pretrained_model"
            incomplete.mkdir(parents=True)
            (incomplete / "config.json").write_text('{"type":"act"}')
            manager._gpus = lambda: [{"index": 0, "name": "4090", "total_mb": 1, "used_mb": 0,
                                      "utilization": 0}]
            options = manager.options()
            self.assertEqual(len(options["checkpoints"]), 1)
            checkpoint = options["checkpoints"][0]
            self.assertEqual(checkpoint["path"], str(policy.resolve()))
            self.assertEqual(checkpoint["step"], 100)
            self.assertEqual(checkpoint["method_family"], "ACT")
            self.assertEqual(checkpoint["notes"], "ACT 工程验收")


if __name__ == "__main__":
    unittest.main()
