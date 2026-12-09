"""CPU-only regression for the extra MCP capabilities; no real operations."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from workbench.mcp.operations import Operations, bounded, digest
from workbench.mcp.workbench_client import WorkbenchClient, WorkbenchError


class FakeWorkbench(WorkbenchClient):
    def __init__(self):
        super().__init__("http://127.0.0.1:8765")
        self.calls = []
        self.responses = {}
    async def _request(self, path, *, params=None):
        self.calls.append((path, params))
        key = (path, (params or {}).get("host"))
        value = self.responses.get(key, self.responses.get(path))
        if isinstance(value, Exception):
            raise value
        return value


class FakeJobs:
    def __init__(self):
        self.row = {}
        self.details = {}
        self.calls = []
        self.receipt = {}
    async def _find(self, kind, job_id):
        self.calls.append(("find",kind,job_id))
        return self.row
    async def _post(self, kind, action, payload):
        self.calls.append(("post",kind,action,payload))
        return self.receipt
    async def detail(self, kind, job_id):
        return {"job":self.details}


class TestOperations(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.wb = FakeWorkbench()
        self.jobs = FakeJobs()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        with patch("workbench.mcp.operations._git_head", return_value="a"*40):
            self.ops = Operations(self.wb,self.jobs,Path(self.directory.name))

    async def test_optional_device_never_degrades_required_storage(self):
        route = "/api/registry/storage"
        self.wb.responses = {(route,"4090"):{"disks":[{"free":100}]},
            (route,"A100"):{"disks":[{"free":200}]},
            (route,"A6000"):WorkbenchError("workbench_http_error","offline")}
        result = await self.ops.storage()
        self.assertTrue(result["ok"])
        self.assertFalse(result["hosts"][2]["ok"])
        self.assertTrue(result["hosts"][2]["optional"])
        self.assertIsNone(result["hosts"][0]["disks"][0]["inode_free"])
        result = await self.ops.storage("A6000")
        self.assertFalse(result["ok"])
        self.wb.responses[(route,"A100")] = WorkbenchError("workbench_http_error","full")
        self.assertFalse((await self.ops.storage())["ok"])

    async def test_storage_scope_and_no_file_contents(self):
        with self.assertRaises(WorkbenchError):
            await self.ops.storage("all","size","/tmp")
        with self.assertRaises(WorkbenchError):
            await self.ops.storage("A100","browse","/a/../b")
        self.wb.responses["/api/registry/storage"] = {"preview":"private contents","entries":[]}
        self.assertNotIn("preview",(await self.ops.storage("4090","browse","/data"))["hosts"][0])

    async def test_options_and_paged_training_metrics(self):
        self.wb.responses["/api/training/options"] = {"gpus":[0,1,2,3]}
        result = await self.ops.options("training","gpus",1,2)
        self.assertEqual(result["items"],[1,2])
        self.assertEqual(result["next_offset"],3)
        self.jobs.row = {"run":"r"}
        self.wb.responses["/api/training/detail"] = {"metrics":[{"step":1},{"step":2}]}
        result = await self.ops.artifact("training","r","metrics",offset=1)
        self.assertEqual(result["items"],[{"step":2}])
        with self.assertRaises(WorkbenchError):
            await self.ops.artifact("training","r","/etc/passwd")

    async def test_diagnostic_keys_bound_to_job(self):
        self.jobs.row = {"native_episode_keys":["real-key"]}
        self.assertEqual((await self.ops.diagnostics("job"))["episode_keys"],["native:real-key"])
        with self.assertRaises(WorkbenchError):
            await self.ops.diagnostics("job","native:other")
        self.wb.responses["/api/episode-diagnostics"] = {
            "available":True,"identity":{"episode_key":"native:real-key"},
            "summary":{"success":False},"curves":{"joint":[1,2,3]}}
        result = await self.ops.diagnostics("job","native:real-key","curves","joint")
        self.assertEqual(result["items"],[1,2,3])
        self.assertEqual(self.wb.calls[-1][1],{"run":"b1k2026/job","episode_key":"native:real-key"})
        self.wb.responses["/api/episode-diagnostics"] = {"available":False,"reason":"not recorded"}
        self.assertFalse((await self.ops.diagnostics("job","native:real-key"))["available"])

    async def test_deploy_requires_source_identity_not_gpu(self):
        state={"head":"a"*40,"changes":[],"refs_stable":True,"changes_truncated":False}
        self.jobs.receipt={"state":"synced","digest":"c"*64}
        with patch("workbench.mcp.operations.get_status",return_value=state):
            result=await self.ops.deploy("a"*40)
            self.assertTrue(result["ok"])
            self.assertEqual(self.jobs.calls[-1],("post","training","sync",
                {"device":"a100","benchmark":"b1k2026","once":True,"if_changed":True}))
            with self.assertRaises(WorkbenchError):
                await self.ops.deploy("b"*40)
        state["changes"]=[{"path":"Output/result.json"}]
        with patch("workbench.mcp.operations.get_status",return_value=state):
            self.assertTrue((await self.ops.deploy("a"*40))["ok"])
        state["changes"]=[{"path":"benchmarks/b1k2026/training/worker.py"}]
        with patch("workbench.mcp.operations.get_status",return_value=state):
            with self.assertRaises(WorkbenchError):
                await self.ops.deploy("a"*40)

    async def test_waiting_cancel_and_stop_at(self):
        self.jobs.row={"run":"r","state":"queued","worker_alive":False}
        preview=await self.ops.control("training","r","cancel",{},True,"")
        self.assertEqual(preview["status"],"preview")
        self.jobs.receipt={"state":"cancelled","run":"r"}
        result=await self.ops.control("training","r","cancel",{},False,preview["preview_sha256"])
        self.assertEqual(result["operation"],"cancel")
        self.assertEqual(self.jobs.calls[-1][1:3],("training","cancel"))
        self.jobs.row={"run":"r","state":"running","worker_alive":True,"step":10,"max_steps":100}
        with self.assertRaises(WorkbenchError):
            await self.ops.control("training","r","cancel",{},False,"")
        preview=await self.ops.control("training","r","stop_at",{"step":20},True,"")
        self.assertEqual(preview["native_request"]["step"],20)
        with self.assertRaises(WorkbenchError):
            await self.ops.control("training","r","stop_at",{"step":10},False,"")

    async def test_eval_append_bound_to_original_plan(self):
        self.jobs.row={"id":"job","state":"complete",
            "output":"/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval003"}
        self.jobs.receipt={"plan":{"resume_expected_digest":"b"*64,"resume_job_id":"job",
            "checkpoint_sha256":"c"*64,"additional_episodes":5}}
        params={"additional_episodes":5}
        preview=await self.ops.control("evaluation","job","append",params,True,"")
        self.assertEqual(preview["status"],"preview")
        with self.assertRaises(WorkbenchError):
            await self.ops.control("evaluation","job","append",params,False,"wrong")
        result=await self.ops.control("evaluation","job","append",params,False,preview["preview_sha256"])
        self.assertEqual(result["operation"],"append")
        self.assertEqual(self.jobs.calls[-1][1:3],("evaluation","start"))

    async def test_additional_training_uses_native_parent_checkpoint(self):
        self.jobs.row={"run":"r","state":"complete"}
        self.jobs.details={"additional_training":{"available":True,"checkpoint":"/bound/checkpoint"}}
        self.jobs.receipt={"configuration":{"recipe_sha256":"d"*64,"continuation":{"parent_step":20000}}}
        params={"additional_steps":1000,"learning_rate":1e-5,"scheduler":"constant","warmup_ratio":0}
        preview=await self.ops.control("training","r","additional_training",params,True,"")
        self.assertEqual(self.jobs.calls[-1][3]["expected_checkpoint"],"/bound/checkpoint")
        with self.assertRaises(WorkbenchError):
            await self.ops.control("training","r","additional_training",dict(params,expected_checkpoint="/wrong"),True,"")
        self.assertEqual((await self.ops.control("training","r","additional_training",params,False,preview["preview_sha256"]))["status"],"submitted")

    def test_bounded_large_map_and_invalid_page(self):
        value={"large":[1]*40000,"small":3}
        self.assertTrue(bounded(value)["select_field"])
        self.assertEqual(bounded(value,0,3,"large")["items"],[1,1,1])
        with self.assertRaises(WorkbenchError):
            bounded(value,limit=201)
        with self.assertRaises(WorkbenchError):
            self.ops.run_tests("arbitrary-shell")
