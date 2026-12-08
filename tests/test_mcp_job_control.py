"""No live GPU, network or job mutation: test the MCP adapter with a fake native API."""
import asyncio
import unittest

from workbench.mcp.job_control import JobControl, _request_config
from workbench.mcp.workbench_client import WorkbenchError


class Fake(JobControl):
    def __init__(self):
        self.calls = []
        self.sha = "a" * 64
        self.rows = {
            "inference": [{"pid": 123, "start_ticks": 456, "port": 5585,
                           "checkpoint": "/checkpoint", "host": "a100",
                           "state": "ready", "checkpoint_sha256": self.sha}],
            "training": [{"run": "b1k2026__v0__v00__train009",
                          "state": "running", "worker_alive": True}],
            "evaluation": [{"id": "abcdef", "state": "running",
                "output": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval003"}],
        }

    async def _rows(self, kind):
        return self.rows[kind]

    async def _post(self, kind, action, config):
        self.calls.append((kind, action, dict(config)))
        return {"pid": 123, "start_ticks": 456,
                "serve_spec": {"checkpoint_sha256": self.sha}, "state": "loading"}


def inference():
    return dict(checkpoint="/checkpoint", gpu_index=2, port=5585,
                source_dir="/upstream", python_path="/python", task="make_microwave_popcorn")


class TestJobControl(unittest.IsolatedAsyncioTestCase):
    async def test_preview_start_and_changed_config(self):
        control = Fake()
        preview = await control.preview("inference", inference())
        self.assertEqual([c[1] for c in control.calls], ["preview"])
        with self.assertRaises(WorkbenchError):
            await control.start("inference", dict(inference(), gpu_index=3), preview["preview_sha256"])
        self.assertNotIn("start", [c[1] for c in control.calls])
        result = await control.start("inference", inference(), preview["preview_sha256"])
        self.assertEqual(result["job_id"], "123:456")
        self.assertEqual([c[1] for c in control.calls].count("start"), 1)

    async def test_checkpoint_changed_after_preview(self):
        control = Fake()
        preview = await control.preview("inference", inference())
        control.sha = "b" * 64
        with self.assertRaises(WorkbenchError):
            await control.start("inference", inference(), preview["preview_sha256"])
        self.assertNotIn("start", [c[1] for c in control.calls])

    async def test_stop_exact_id_and_native_identity(self):
        control = Fake()
        with self.assertRaises(WorkbenchError):
            await control.stop("inference", "123:999")
        self.assertEqual(control.calls, [])
        await control.stop("inference", "123:456")
        self.assertEqual(control.calls[-1], ("inference", "stop", dict(
            benchmark="b1k2026", device="a100", pid=123, start_ticks=456,
            port=5585, checkpoint="/checkpoint")))
        await control.stop("training", "b1k2026__v0__v00__train009")
        self.assertTrue(control.calls[-1][2]["next_checkpoint"])
        await control.stop("evaluation", "abcdef")
        self.assertEqual(control.calls[-1][1], "pause")
        self.assertTrue(control.calls[-1][2]["run"].startswith("Output/B1k2026/"))

    async def test_evaluation_requires_matching_ready_policy(self):
        control = Fake()
        request = dict(protocol="b1k2026_websocket", use_existing_policy=True,
                       gpu_index=0, rollouts=10, seed=42, policy_host="a100",
                       policy_port=5585, checkpoint_sha256=control.sha)
        await control.preview("evaluation", request)
        with self.assertRaises(WorkbenchError):
            await control.preview("evaluation", dict(request, policy_host="other"))
        with self.assertRaises(WorkbenchError):
            await control.preview("evaluation", dict(request, checkpoint_sha256="b"*64))

    def test_reject_unscoped_and_unbound_requests(self):
        for extra in ({"command": "anything"}, {"device": "local"},
                      {"benchmark": "other"}, {"url": "anything"}):
            with self.assertRaises(WorkbenchError):
                _request_config("inference", dict(inference(), **extra))
        with self.assertRaises(WorkbenchError):
            _request_config("training", {"run_id": "b1k2026__v0__v00__train009",
                                         "initiator": "user"})
        with self.assertRaises(WorkbenchError):
            _request_config("evaluation", {"use_existing_policy": False})
