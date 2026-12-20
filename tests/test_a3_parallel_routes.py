"""Scoped tests for the registered A3-only GPU parallel admission."""
import unittest
from unittest.mock import patch

from workbench.mcp.job_control import JobControl
from workbench.mcp.workbench_client import WorkbenchClient, WorkbenchError

ID="20261209-113100-abcd1234"
REQ={"kind":"b1k2026_stage_restore","mode":"target_shift_v004","gpu":1,
     "snapshot_sha256":"a"*64,"seed":42,"port":5589,"attempt":1,"notes":"v004"}


class TestA3ParallelRoutes(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def mass(**changes):
        from benchmarks.b1k2026.simulation.task40_load_readback import MASS_MAX_STEPS
        return dict(dict(kind="b1k2026_stage_restore", mode="task40_load_readback_v1",
                         gpu=1, episode=8180, seed=42, max_steps=MASS_MAX_STEPS,
                         notes="daily fixed comparison", phase="mass_only", pair=1,
                         positive_job=ID, positive_sha256="a"*64, mass_scale=.5), **changes)

    async def test_a3_opt_in_uses_native_admission_not_binary_eval_exclusion(self):
        from unittest.mock import AsyncMock
        from benchmarks.b1k2026.simulation import task40_load_readback as a3
        control=JobControl(WorkbenchClient("http://127.0.0.1:8765"))
        opt_in=self.mass(allow_a3_concurrency=True)
        digest="a"*64
        spec=dict(opt_in,certificate=a3.FRESH_CERT,certificate_sha256=digest,
                  snapshot_sha256=digest,action_sha256=digest,raw_sha256=digest,
                  checkout_source_sha256=digest,readonly_project="/input",behavior_root="/behavior",
                  python="/python",gpu_uuid="GPU-abcd",behavior_file_sha256={
                      f"/behavior/{k}":digest for k in a3.BEHAVIOR_RUNTIME_PINS},asset_file_sha256={
                      f"/assets/{i}":digest for i in range(3)},
                  identity=dict(behavior_revision=a3.BEHAVIOR_SHA,omnigibson_version="3.9.3-post2",
                                asset_revision=digest,scene_sha256=digest,controller_sha256=digest,registry_sha256=digest))
        native=dict(ready=True,stages=[dict(name="A3 fixture",spec=spec)])
        with patch("workbench.mcp.job_control._summary",
                   return_value=dict(active=True,device="local",gpus=[1])), \
                patch.object(control,"_rows",new=AsyncMock(return_value=[{}])) as rows, \
                patch.object(control,"_post",new=AsyncMock(return_value=native)) as post:
            req=self.mass()
            with self.assertRaises(WorkbenchError):
                await control.preview("benchmark",req)
            rows.assert_awaited_once_with("evaluation")
            post.assert_not_awaited()
            p=await control.preview("benchmark",dict(req,allow_a3_concurrency=True))
            self.assertEqual(p["request"]["allow_a3_concurrency"],True)
            rows.assert_awaited_once()
            post.assert_awaited_once_with("benchmark","preview",dict(req,allow_a3_concurrency=True))
            with self.assertRaises(WorkbenchError):
                await control.preview("benchmark",dict(REQ,allow_a3_concurrency=True))

    def test_a3_manager_protects_reservations_and_forbids_duplicate_repeats(self):
        from pathlib import Path
        from workbench.jobs.benchmarks import BenchmarkManager
        manager=BenchmarkManager(Path.cwd())
        config=self.mass(allow_a3_concurrency=True)
        running=dict(status="running",id=ID,config=dict(config,mass_scale=1.5))
        plan=dict(config=config,gpu={"index":1},required_free_mb=16000)
        with patch("workbench.jobs.a3_gpu_admission.check_a3_admission",return_value={"allowed":True}) as admission:
            self.assertEqual(manager._gpu_launch_admission(plan,[running]),{"allowed":True})
            admission.assert_called_once_with(manager.runs,plan["gpu"],[running],16000)
            with self.assertRaisesRegex(ValueError,"不会重复"):
                manager._gpu_launch_admission(plan,[dict(running,status="complete",config=config)])
            self.assertEqual(admission.call_count,1)
            for changes in ({"allow_a3_concurrency":False},{"phase":"readback_only"},
                            {"mode":"motion_tactile_replay"}):
                with self.assertRaisesRegex(ValueError,"已有快速验证"):
                    manager._gpu_launch_admission(dict(plan,config=dict(config,**changes)),[running])
