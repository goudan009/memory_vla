"""CPU-only contract tests for direct native diagnostic MCP routes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import unittest
from unittest.mock import AsyncMock, patch
import httpx
from workbench.mcp.job_control import JobControl, _request_config
from workbench.mcp.workbench_client import WorkbenchClient, WorkbenchError
from workbench.mcp.operations import Operations

ID="20261209-113100-abcd1234"
REQ={"kind":"b1k2026_stage_restore","mode":"target_shift_v004","gpu":1,
     "snapshot_sha256":"a"*64,"seed":42,"port":5589,"attempt":1,"notes":"v004"}


def mass_request():
    from benchmarks.b1k2026.simulation import task40_load_readback as a3
    return dict(kind=a3.KIND, mode=a3.MODE, phase="mass_only", gpu=0, episode=8180,
                seed=42, max_steps=a3.MASS_MAX_STEPS, notes="resource wait",
                mass_scale=.5, pair=1, positive_job=ID, positive_sha256="a" * 64,
                allow_a3_concurrency=True)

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
            if path.endswith("/queue"):
                state = body["action"]
                if state == "preview":
                    return httpx.Response(200,json={"ok":True,"ready":False,"preview_sha256":"2"*64})
                if state == "enqueue":
                    return httpx.Response(200,json={"ok":True,"queue":{
                        "state":"waiting","request_id":body["request_id"]}})
                raise AssertionError(body)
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
            if path.endswith("/validation-stop"):
                return httpx.Response(400,json={"error":"unknown grouped validation job"})
            raise AssertionError(path)
        self.patcher=patch("workbench.mcp.job_control.httpx.AsyncClient",
            side_effect=lambda **kwargs:native(transport=httpx.MockTransport(handler),**kwargs))
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    async def test_grouped_offline_routes_through_workbench_profile_without_numpy(self):
        class WB:
            def __init__(self):
                self.calls = []
            async def _request(self, path, *, params=None):
                self.calls.append((path, params))
                return {"available": True,
                        "schema": "b1k2026-grouped-offline-screen-v1",
                        "native_reset_decode": {"status": "unknown"},
                        "failure_categories": {"observed": [], "candidate": [], "unknown": []}}
        class Jobs:
            async def _find(self, kind, job_id):
                return {"native_episode_keys": ["real-key"]}
        wb = WB()
        ops = Operations(wb, Jobs(), Path.cwd())
        result = await ops.diagnostics("job", "native:real-key", "grouped_offline_screen")
        self.assertTrue(result["value"]["available"])
        self.assertEqual(wb.calls[-1][1], {
            "run": "b1k2026/job", "episode_key": "native:real-key",
            "profile": "grouped_offline"})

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

    async def test_waitable_diagnostic_uses_existing_control_calls_without_a_native_start(self):
        raw=mass_request()
        request={"operation":"queue_when_available","request":raw}
        preview=await self.control.preview("benchmark",request)
        self.assertFalse(preview["ready"])
        self.assertEqual(self.calls[-1], ("POST","/api/benchmarks/queue",
                                        {"action":"preview","request":raw}))
        acceptance=await self.control.start("benchmark",request,preview["preview_sha256"],
                                            submission_request_id="waiting-benchmark-01")
        self.assertEqual(acceptance["queue"]["state"], "waiting")
        self.assertNotIn("job_id",acceptance)
        self.assertEqual(self.calls[-1],("POST","/api/benchmarks/queue",{
                "action":"enqueue","request":raw,"request_id":"waiting-benchmark-01",
                "preview_sha256":"2"*64}))
        self.assertFalse(any("/start" in path for _,path,_ in self.calls))
        request["command"]="not an authorized field"
        with self.assertRaises(WorkbenchError):
            await self.control.preview("benchmark",request)

    async def test_public_native_start_propagates_registered_ids_and_deduplicates(self):
        from workbench.mcp import server

        async def public_start(**arguments):
            result = await server.mcp.call_tool("control_job", arguments)
            if isinstance(result, dict):
                return result
            if isinstance(result, tuple):
                return result[1]
            return json.loads(result[0].text)

        cases = (
            ("evaluation", {"local_full_three": True}, True),
            ("evaluation", {"rollouts": 5}, False),
            ("evaluation", {"local_full_three": 1}, False),
            ("benchmark", REQ, False),
            ("benchmark", {"mode": "grouped_failure_anchor"}, True),
        )
        with TemporaryDirectory() as directory, patch.object(
            server, "ledger", server.RequestLedger(Path(directory) / "ledger.json")
        ), patch.object(server.job_control, "start", new_callable=AsyncMock,
                        return_value={"ok": True, "job_id": ID}) as start:
            for index, (kind, request, registered) in enumerate(cases):
                with self.subTest(kind=kind, request=request):
                    start.reset_mock()
                    rid = f"native-start-{index}"
                    args = dict(kind=kind, operation="start", parameters=request,
                                preview=False, preview_sha256=self.sha, request_id=rid)
                    first = await public_start(**args)
                    self.assertTrue(first["ok"])
                    self.assertEqual(first["request_id"], rid)
                    replay = await public_start(**args)
                    self.assertEqual(replay["status"], "duplicate_replayed")
                    self.assertEqual(replay["prior_result"], first)
                    kwargs = {"submission_request_id": rid} if registered else {}
                    start.assert_awaited_once_with(kind, request, self.sha, **kwargs)

    def test_only_typed_native_requests(self):
        self.assertEqual(_request_config("benchmark",dict(REQ,benchmark="b1k2026",device="local")),REQ)
        for extra in ({"command":"whoami"},{"kind":"v3_train"},{"mode":"arbitrary"},
                      {"gpu":True},{"device":"a100"},{"benchmark":"other"},{"output":"/tmp"}):
            with self.assertRaises(WorkbenchError):
                _request_config("benchmark",dict(REQ,**extra))


class DiagnosticResourceQueueIntegration(unittest.TestCase):
    def test_live_admission_gate_keeps_original_intent_when_vram_changes(self):
        from benchmarks.b1k2026.simulation import restore_workbench, task40_load_readback as a3
        from workbench.experiments.submissions import PreDispatchResourceWait, submission_path
        from workbench.jobs import benchmarks
        from workbench.jobs.registered_benchmarks import RegisteredBenchmarkManager
        from workbench.jobs.resource_wait_queue import ResourceWaitQueue

        clock=[100.]
        telemetry={"used":32000, "source":"c"*64}
        gpu_uuid="GPU-aaaaaaaa-0000-1111-2222-333333333333"
        raw=mass_request()
        with TemporaryDirectory() as directory:
            manager=RegisteredBenchmarkManager(directory)
            store=ResourceWaitQueue(submission_path(directory), clock=lambda: clock[0])
            manager._waiting_store=lambda: store

            def gpus():
                return [dict(index=0,name="NVIDIA 4090",free_mb=49152-telemetry["used"],total_mb=49152)]

            def read_smi(_argv,**_kw):
                return f"0,{gpu_uuid},1,{telemetry['used']}\n"

            def prepare(_manager, request, *, identity_only=False):
                a3.spec_request(request)
                device, observed_uuid=a3.gpu_identity(request["gpu"], allow_a3_concurrency=True,
                                                      identity_only=identity_only)
                return dict(config=dict(request), title="Task40", stages=[dict(name="Native",
                    spec=dict(gpu_uuid=observed_uuid, execution_commit="d"*40, source=telemetry["source"],
                              snapshot_sha256="e"*64))], required_free_mb=16000, ready=device["free_mb"]>=16000,
                    gpu=device, source_files=["exact-source"])

            def active_admission(_plan,_jobs):
                if telemetry["used"] + 16000 >= 42000:
                    raise PreDispatchResourceWait("insufficient measured GPU headroom")
                return None

            accepted=dict(job={"id": ID})
            with patch.object(benchmarks,"local_gpus",side_effect=gpus), patch.object(
                a3.subprocess,"check_output",side_effect=read_smi
            ), patch.object(restore_workbench,"prepare",side_effect=prepare), patch.object(
                manager,"_gpu_launch_admission",side_effect=active_admission
            ), patch.object(benchmarks.BenchmarkManager,"start",return_value=accepted) as actual:
                preview=manager.queue_action({"action":"preview","request":raw})
                self.assertFalse(preview["ready"])
                digest=preview["preview_sha256"]
                event={"action":"enqueue","request":raw,"request_id":"waiting-benchmark-02",
                       "preview_sha256":digest}
                self.assertEqual(manager.queue_action(event)["queue"]["state"],"waiting")
                self.assertEqual(manager.service_waiting(Lock(),lambda: [])[0]["state"],"waiting")
                actual.assert_not_called()
                telemetry["used"]=5000
                clock[0]+=60
                self.assertEqual(manager.queue_action({"action":"preview","request":raw})["preview_sha256"],digest)
                self.assertEqual(manager.service_waiting(Lock(),lambda:[{"state":"running","gpus":[0]}])[0]["state"],"waiting")
                actual.assert_not_called()
                clock[0]+=60
                result=manager.service_waiting(Lock(),lambda: [])[0]
                self.assertEqual(result["state"],"submitted")
                self.assertEqual(result["native_id"],ID)
                self.assertEqual(manager.queue_action(event)["queue"]["native_id"],ID)
                self.assertEqual(manager.service_waiting(Lock(),lambda: []),[])
                actual.assert_called_once()
                self.assertEqual(actual.call_args.kwargs["expected_fingerprint"],digest)

                changed=dict(event,request_id="waiting-benchmark-mismatch",
                             request=dict(raw,pair=2))
                second=manager.queue_action({"action":"preview","request":changed["request"]})
                manager.queue_action(dict(changed,preview_sha256=second["preview_sha256"]))
                telemetry["source"]="9"*64
                self.assertEqual(manager.service_waiting(Lock(),lambda: [])[0]["state"],"failed")
                actual.assert_called_once()
