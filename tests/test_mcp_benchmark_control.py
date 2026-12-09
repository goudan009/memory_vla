"""CPU-only contract tests for direct native diagnostic MCP routes."""
import json
import unittest
from unittest.mock import patch
import httpx
from workbench.mcp.job_control import JobControl, _request_config
from workbench.mcp.workbench_client import WorkbenchClient, WorkbenchError

ID="20261209-113100-abcd1234"
REQ={"kind":"b1k2026_stage_restore","mode":"target_shift_v004","gpu":1,
     "snapshot_sha256":"a"*64,"seed":42,"port":5589,"attempt":1,"notes":"v004"}

class TestBenchmarkControl(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.calls=[]
        self.sha="a"*64
        self.pid=123
        self.status="running"
        self.row=dict(id=ID,kind=REQ["kind"],config=REQ,title="Target shift",
                      status=self.status,created_at="2026-12-09 11:31:00",legacy=False)
        self.control=JobControl(WorkbenchClient("http://127.0.0.1:8765"))
        native=httpx.AsyncClient
        def handler(request):
            path=request.url.path
            body=json.loads(request.content) if request.content else None
            self.calls.append((request.method,path,body))
            if path.endswith("/jobs"):
                return httpx.Response(200,json={"jobs":[dict(self.row,status=self.status),
                    dict(self.row,id="20261209-113100-00000000",kind="v3_train"),
                    dict(self.row,id="saved-old",legacy=True)]})
            if path.endswith("/preview"):
                return httpx.Response(200,json={"config":REQ,"ready":True,
                    "stages":[{"name":"Shift","spec":{"source_sha256":{"a.py":self.sha},
                    "checkpoint_sha256":"b"*64,"snapshot_sha256":REQ["snapshot_sha256"],
                    "policy":{"pid":self.pid,"start_ticks":456,"port":5589}}}]})
            if path.endswith("/start"):
                return httpx.Response(202,json={"job":self.row,"reports":[],"plan":{}})
            if path.endswith("/detail"):
                return httpx.Response(200,json={"job":self.row,"reports":[
                    {"name":"shift","data":{"valid":True,"forward_calls":10}}],
                    "log":"hello","plan":{"source_digest":"c"*64}})
            if path.endswith("/stop"):
                return httpx.Response(200,json={"id":ID,"status":"stopping"})
            raise AssertionError(path)
        self.patcher=patch("workbench.mcp.job_control.httpx.AsyncClient",
            side_effect=lambda **kwargs:native(transport=httpx.MockTransport(handler),**kwargs))
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    async def test_native_routes_and_nested_start_identity(self):
        p=await self.control.preview("benchmark",REQ)
        result=await self.control.start("benchmark",REQ,p["preview_sha256"])
        self.assertEqual(result["job_id"],ID)
        self.assertEqual(result["status"],"submitted")
        self.assertEqual(self.calls[-1],("POST","/api/benchmarks/start",REQ))
        listed=await self.control.list_benchmarks(mode="target_shift_v004")
        self.assertEqual(listed["total"],1)
        self.assertEqual(listed["active_count"],1)
        detail=await self.control.detail("benchmark",ID)
        self.assertEqual(detail["job"]["reports"][0]["data"]["forward_calls"],10)
        self.assertEqual(detail["job"]["log_tail"],"hello")
        self.assertEqual(detail["job"]["source_digest"],"c"*64)
        await self.control.stop("benchmark",ID)
        self.assertEqual(self.calls[-1],("POST","/api/benchmarks/stop",{"run":ID}))

    async def test_source_and_process_change_invalidates_preview(self):
        p=await self.control.preview("benchmark",REQ)
        self.sha="d"*64
        with self.assertRaises(WorkbenchError):
            await self.control.start("benchmark",REQ,p["preview_sha256"])
        self.sha="a"*64
        self.pid=999
        with self.assertRaises(WorkbenchError):
            await self.control.start("benchmark",REQ,p["preview_sha256"])
        self.assertFalse(any(x[1].endswith("/start") for x in self.calls))

    async def test_stop_rejects_other_jobs_and_terminal(self):
        with self.assertRaises(WorkbenchError):
            await self.control.stop("benchmark","20261209-113100-00000000")
        self.status="complete"
        with self.assertRaises(WorkbenchError):
            await self.control.stop("benchmark",ID)
        self.assertFalse(any(x[1].endswith("/stop") for x in self.calls))

    def test_only_typed_native_requests(self):
        self.assertEqual(_request_config("benchmark",dict(REQ,benchmark="b1k2026",device="local")),REQ)
        for extra in ({"command":"whoami"},{"kind":"v3_train"},{"mode":"arbitrary"},
                      {"gpu":True},{"device":"a100"},{"benchmark":"other"},{"output":"/tmp"}):
            with self.assertRaises(WorkbenchError):
                _request_config("benchmark",dict(REQ,**extra))
