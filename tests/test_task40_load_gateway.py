"""Regression for the A3-only MCP bridge and its exact artifact reader."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import httpx

from workbench.mcp.job_control import JobControl
from workbench.mcp.workbench_client import WorkbenchClient, WorkbenchError

from benchmarks.b1k2026.simulation import task40_load_gateway as gateway
from benchmarks.b1k2026.simulation import task40_load_readback as probe


def archive(name,body=b"x",symlink=False):
    f=BytesIO()
    with tarfile.open(mode="w",fileobj=f) as out:
        m=tarfile.TarInfo(name)
        if symlink:
            m.type=tarfile.SYMTYPE
            m.linkname="/wrong"
            out.addfile(m)
        else:
            m.size=len(body)
            out.addfile(m,BytesIO(body))
    return f.getvalue()


class GatewayTest(unittest.TestCase):
    def test_archive_only_allowed_owned_regular_inputs(self):
        data=archive(gateway.SCOPE[0]+"/diag.py")
        name=gateway.SCOPE[0]+"/diag.py"
        self.assertEqual(gateway.read_archive(data),{name:hashlib.sha256(b"x").hexdigest()})
        for n,s in (("workbench/../evil",False),("workbench/outputs/x",False),
                    ("/workbench/script.py",False),("other/diag.py",False),("workbench/diag.py",True)):
            with self.subTest(n=n,s=s), self.assertRaises(ValueError):
                gateway.read_archive(archive(n,symlink=s))

    def test_shutdown_failure_does_not_publish_passing_engineering_receipt(self):
        with tempfile.TemporaryDirectory() as scratch:
            root=Path(scratch)
            input_data=archive(gateway.SCOPE[0]+"/diag.py")
            identity=dict(execution_commit="a"*40,gateway_receipts_root=str(root/"outputs/benchmarks/web"),
                          gateway_source_sha256=hashlib.sha256(probe.blob(gateway.read_archive(input_data))).hexdigest())
            run=root/"outputs/benchmarks/web"/"20261220-111111-01234567"
            run.mkdir(parents=True)
            request=dict(kind=probe.KIND,mode=probe.WARM_AA_MODE,gpu=0,notes="AA",repeat=1,
                         opt_in_same_scene_reuse=True)
            spec=dict(probe.warm_readback_request(request),**identity,gpu_uuid="GPU-1234")
            plan=dict(id=run.name,stages=[dict(spec=spec,report="same-scene-aa.json")],
                      config=dict(request,native_readback_spec=spec,execution_commit=identity["execution_commit"],
                                  units=["cold-reference"],independent_cold=None))
            for f,data in (("plan.json",plan),("state.json",{"status":"running"}),("load-readback-spec.json",spec)):
                probe.receipt(run/f,data)

            def failed_child(argv,cwd):
                # Defensive guard: even a child leaving an apparently passing candidate
                # may exit unsuccessfully while shutting down.
                probe.receipt(Path(argv[-1]),{"passed":True,"worker_exit_code":None})
                return Mock(wait=Mock(return_value=9))

            with patch.object(gateway,"OFFICIAL",root),patch.object(gateway,"source_identity",return_value=(identity,input_data)),patch.object(
                    probe,"preview_binding"),patch.object(probe,"gpu_identity",return_value=({},"GPU-1234")),patch.object(
                    gateway.subprocess,"Popen",side_effect=failed_child),patch.object(gateway.signal,"signal"):
                self.assertEqual(gateway.relay(run),9)
            self.assertFalse(probe.read_receipt(run/"same-scene-aa.json")["passed"])

    def test_receipt_trace_page_gates_identity_and_hash(self):
        job="20261220-195216-a834b2ad"
        def write(p,obj):
            p.write_text(json.dumps(obj))
        with tempfile.TemporaryDirectory() as scratch:
            root=Path(scratch)
            run=root/"outputs/benchmarks/web"/job
            run.mkdir(parents=True)
            write(run/"plan.json",{"id":job,"config":{"mode":probe.MODE}})
            write(run/"state.json",{"status":"complete"})
            trace=run/"load-readback-trace.jsonl"
            trace.write_text('{"tick":1}\n{"tick":2}\n')
            write(run/"load-readback.json",{"trace":{"file":trace.name,"sha256":probe.sha(trace),
                                                       "size":trace.stat().st_size}})
            page=gateway.trace_page(root,job,1,1)
            self.assertEqual(page["items"],[{"tick":2}])
            self.assertEqual(page["receipt_sha256"],probe.sha(run/"load-readback.json"))
            self.assertIsNone(page["next_offset"])
            for n,o,l in ((job,0,51),(job,-1,1),("../bad",0,1)):
                with self.assertRaises(ValueError):
                    gateway.trace_page(root,n,o,l)
            trace.write_text('{"tick":9}\n{"tick":2}\n')
            with self.assertRaisesRegex(ValueError,"integrity"):
                gateway.trace_page(root,job,0,50)
            write(run/"state.json",{"status":"running"})
            with self.assertRaisesRegex(ValueError,"terminal"):
                gateway.trace_page(root,job,0,50)


def nominal_native(root, request, identity):
    v="a"*64
    return dict(gpu={"index":0},required_free_mb=16000,ready=True,source_files=[probe.SOURCE],
                stages=[dict(name="Native",argv=[],report="load-readback.json",spec=dict(request,**identity,
                    certificate=probe.FRESH_CERT,certificate_sha256=v,snapshot_sha256=v,action_sha256=v,
                    raw_sha256=v,checkout_source_sha256=v,readonly_project=str(root),behavior_root="/og",python="/python",
                    gpu_uuid="GPU-1234",behavior_file_sha256={f"/og/{i}":v for i in range(len(probe.BEHAVIOR_RUNTIME_PINS))},
                    asset_file_sha256={f"/assets/{i}":v for i in range(3)},
                    identity=dict(behavior_revision=probe.BEHAVIOR_SHA,omnigibson_version="3.9.3-post2",
                                    asset_revision=v,scene_sha256=v,controller_sha256=v,registry_sha256=v)))])


class SameSceneGatewayTest(unittest.IsolatedAsyncioTestCase):
    async def test_connector_frozen_cold_warm_receipts_and_no_side_effect_on_preview(self):
        cold_id,warm_id="20261220-111111-01234567","20261220-111112-01234568"
        request=dict(kind=probe.KIND,mode=probe.WARM_AA_MODE,gpu=0,notes="AA",repeat=1,
                     opt_in_same_scene_reuse=True)
        payload=archive(gateway.SCOPE[0]+"/dummy.py")
        identity=dict(execution_commit="a"*40,gateway_receipts_root="/nvme3/projects/memory_vla/outputs/benchmarks/web",
                      gateway_source_sha256=hashlib.sha256(probe.blob(gateway.read_archive(payload))).hexdigest())
        connector=httpx.AsyncClient
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in probe._WARM_FILES:
                p=root/name
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text("test-only source")
            mgr=SimpleNamespace(root=root)
            jobs=root/"outputs/benchmarks/web"
            calls=[]
            def handle(http):
                endpoint=http.url.path
                if not http.content:
                    return httpx.Response(200,json={"jobs":[]})
                incoming=json.loads(http.content)
                if endpoint.endswith("/preview"):
                    return httpx.Response(200,json=gateway.prepare(mgr,incoming))
                self.assertTrue(endpoint.endswith("/start"))
                self.assertTrue(http.headers["Idempotency-Key"].startswith("same-scene:"))
                chosen=cold_id if incoming["repeat"]==1 else warm_id
                plan=gateway.prepare(mgr,incoming)
                plan["id"]=chosen
                run=jobs/chosen
                run.mkdir(parents=True)
                probe.receipt(run/"plan.json",plan)
                probe.receipt(run/"state.json",{"status":"running"})
                probe.receipt(run/"load-readback-spec.json",plan["stages"][0]["spec"])
                calls.append(chosen)
                return httpx.Response(202,json={"job":{"id":chosen,"kind":probe.KIND}})
            def worker(argv,cwd):
                self.assertEqual(argv[1:4],["-m","benchmarks.b1k2026.simulation.native_runner",probe.WARM_AA_MODE])
                childrun=Path(argv[-1]).parent
                plan=probe.read_receipt(childrun/"plan.json")
                cfg=plan["config"]
                data=dict(passed=True,registered_units=cfg["units"],formal_or_mass_trial=False,
                          startups=["cold"]+["warm"]*(cfg["repeat"]-1),worker_pid=100+cfg["repeat"],
                          worker_start_ticks=1000+cfg["repeat"],traces={},
                          protocol_sha256=probe.warm_protocol(cfg["native_readback_spec"]))
                for unit in cfg["units"]:
                    p=childrun/unit/"load-readback-trace.jsonl"
                    p.parent.mkdir()
                    p.write_text('{"tick":1}\n')
                    data["traces"][unit]=dict(file=p.name,size=p.stat().st_size,sha256=probe.sha(p))
                probe.receipt(Path(argv[-1]),data)
                return Mock(wait=Mock(return_value=0))
            with patch.object(gateway,"OFFICIAL",root),patch.object(gateway,"source_identity",return_value=(identity,payload)),patch.object(
                    gateway,"resolve_receipt",return_value=(probe.FRESH_CERT,"a"*64)),patch.object(
                    probe,"prepare",side_effect=lambda _,native,**kw: nominal_native(root,native,kw["gateway"]["identity"])),patch.object(
                    probe,"gpu_identity",return_value=({"free_mb":30000},"GPU-1234")),patch.object(
                    gateway.subprocess,"Popen",side_effect=worker) as popen,patch(
                    "workbench.mcp.job_control.httpx.AsyncClient",
                    side_effect=lambda **kwargs:connector(transport=httpx.MockTransport(handle),**kwargs)):
                control=JobControl(WorkbenchClient("http://127.0.0.1:8765"))
                preset=await control.preview("benchmark",request)
                self.assertEqual(preset["native_preview"]["config"]["units"],["cold-reference"])
                self.assertEqual(calls,[])
                popen.assert_not_called()
                result=await control.start("benchmark",request,preset["preview_sha256"],submission_request_id="proof-cold")
                self.assertEqual(result["job_id"],cold_id)
                self.assertEqual(gateway.relay(jobs/cold_id),0)
                probe.receipt(jobs/cold_id/"state.json",{"status":"complete"})
                warm=dict(request,repeat=2,cold_job=cold_id)
                with self.assertRaises(WorkbenchError):
                    await control.preview("benchmark",dict(request,repeat=2))
                preset=await control.preview("benchmark",warm)
                self.assertEqual(preset["native_preview"]["config"]["independent_cold"]["job_id"],cold_id)
                await control.start("benchmark",warm,preset["preview_sha256"],submission_request_id="proof-warm")
                self.assertEqual(gateway.relay(jobs/warm_id),0)
                probe.receipt(jobs/warm_id/"state.json",{"status":"complete"})
                self.assertEqual(gateway.trace_page(root,warm_id,0,1,unit="warm-candidate")["items"],[{"tick":1}])
                with self.assertRaises(ValueError):
                    gateway.trace_page(root,warm_id,0,1,unit="../cold-reference")
                (jobs/cold_id/"cold-reference/load-readback-trace.jsonl").write_text('{"tick":9}\n')
                with self.assertRaisesRegex(ValueError,"integrity"):
                    await control.preview("benchmark",warm)
            self.assertEqual(calls,[cold_id,warm_id])
            self.assertEqual(popen.call_count,2)


if __name__=="__main__":
    unittest.main()
