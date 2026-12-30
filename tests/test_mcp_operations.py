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
    async def _request(self, path, *, params=None, timeout=None):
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

    async def test_explicit_native_training_metadata_only(self):
        import json
        path="/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train012/status.json"
        self.wb.responses["/api/registry/storage"] = dict(path=path,type="file",is_symlink=False,truncated=False,preview=json.dumps({"state":"running","step":5}))
        row=(await self.ops.storage("A100","browse",path))["hosts"][0]
        self.assertEqual(row["metadata"]["step"],5)
        self.assertEqual(row["metadata_status"],"complete")
        self.assertNotIn("preview",row)
        self.wb.responses["/api/registry/storage"]["is_symlink"]=True
        row=(await self.ops.storage("A100","browse",path))["hosts"][0]
        self.assertNotIn("metadata",row)
        self.assertEqual(row["metadata_status"],"unavailable_or_truncated")

    async def test_training_plan_binding_options_reuse_catalog(self):
        directory=self.ops.root/"Output/B1k2026/v0/v00/workflow"
        directory.mkdir(parents=True)
        (directory/"plan-v002.json").write_text("{}")
        self.wb.responses["/api/training/options"] = {"formal_training_available":False}
        plan={"version":"v002","nodes":[{"id":"train","title":"Train","review_experiment":"previous"}]}
        with patch("workbench.experiments.catalog.workflow_plans",return_value={"versions":[plan]}), patch("workbench.experiments.catalog.experiment_record",return_value={"gates":{"previous":"false"}}):
            row=await self.ops.options("training","agent_plan_bindings")
        self.assertEqual(row["value"]["V_0_0"]["version"],"v002")
        self.assertFalse(row["value"]["V_0_0"]["nodes"][0]["review_gate_passed"])
        self.assertFalse(row["value"]["V_0_1"]["ready"])

    async def test_transfer_identity_mismatch_is_not_success(self):
        import httpx
        native_client=httpx.AsyncClient
        calls=[]
        def handler(request):
            import json
            payload=json.loads(request.content)
            calls.append(payload["action"])
            return httpx.Response(200,json={"id":"known","job_id":"a"*20 if payload["action"]=="preview" else "b"*20})
        transport=httpx.MockTransport(handler)
        with patch("workbench.mcp.operations.httpx.AsyncClient",side_effect=lambda **kw:native_client(transport=transport,**kw)):
            preview=await self.ops.storage_workflow("transfer_start","known")
            result=await self.ops.storage_workflow("transfer_start","known",preview=False,preview_sha256=preview["preview_sha256"])
        self.assertEqual(result["status"],"submission_unknown")
        self.assertEqual(calls,["preview","preview","start"])

    async def test_recovery_status_accepts_native_202_and_never_replays(self):
        import httpx,json
        native_client=httpx.AsyncClient
        run="b1k2026__v0__v00__train013"
        token="a"*64
        calls=[]
        def handler(request):
            calls.append(json.loads(request.content))
            return httpx.Response(202,json={"run":run,"token":token,"state":"released"})
        transport=httpx.MockTransport(handler)
        with patch("workbench.mcp.operations.httpx.AsyncClient",side_effect=lambda **kw:native_client(transport=transport,**kw)):
            value=await self.ops.storage_workflow("training_release_status",run,preview_sha256=token)
            self.assertEqual(value["status"],"released")
            with self.assertRaises(WorkbenchError):
                await self.ops.storage_workflow("training_release_recover",run,preview_sha256=token)
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0]["mode"],"status")

    async def test_historical_cleanup_requires_exact_native_preview(self):
        import httpx, json
        native_client=httpx.AsyncClient
        run="b1k2026__v0__v00__train023"
        path="/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train023"
        calls=[]
        def handler(request):
            payload=json.loads(request.content)
            calls.append(payload)
            self.assertEqual(request.url.path,"/api/training/delete")
            self.assertTrue(payload["delete_files"])
            return httpx.Response(200,json={"run":run,"state":"preview" if payload["preview"] else "deleted",
                "expected_output":path,"expected_cleanup_digest":"a"*64})
        transport=httpx.MockTransport(handler)
        with patch("workbench.mcp.operations.httpx.AsyncClient",side_effect=lambda **kw:native_client(transport=transport,**kw)):
            preview=await self.ops.storage_workflow("training_cleanup",run)
            with self.assertRaises(WorkbenchError):
                await self.ops.storage_workflow("training_cleanup",run,preview=False,preview_sha256="b"*64)
            self.assertTrue(all(c["preview"] for c in calls))
            receipt=await self.ops.storage_workflow("training_cleanup",run,preview=False,preview_sha256=preview["preview_sha256"])
            self.assertEqual(receipt["status"],"deleted")
            self.assertEqual(calls[-1]["expected_output"],path)
            self.assertTrue(calls[-1]["confirm"])

    async def test_storage_workflow_only_registered_native_routes(self):
        self.wb.responses["/api/resources/transfers"]={"recipes":[{"id":"known"}]}
        result=await self.ops.storage_workflow("transfer_list")
        self.assertEqual(result["recipes"],[{"id":"known"}])
        self.wb.responses["/api/resources/cleanup"]={"job_id":"a"*32,"state":"preview","bytes":123}
        result=await self.ops.storage_workflow("cleanup_preview")
        self.assertEqual(result["value"]["bytes"],123)
        with self.assertRaises(WorkbenchError):
            await self.ops.storage_workflow("cleanup_start")
        with self.assertRaises(WorkbenchError):
            await self.ops.storage_workflow("transfer_start","../../bad")
        with self.assertRaises(WorkbenchError):
            await self.ops.storage_workflow("cleanup_status",cleanup_job_id="../bad")

    async def test_native_act_log_alias_and_evaluation_log(self):
        self.jobs.row={"run":"b1k2026__act__task40__engineering002"}
        self.wb.responses["/api/training/detail"]={"log":"Traceback\nRuntimeError: sample"}
        for artifact in ("log_tail", "train.log"):
            value=await self.ops.artifact("training","engineering002",artifact)
            self.assertTrue(value["available"])
            self.assertIn("RuntimeError",value["value"])
        self.jobs.details={"log_tail":"evaluation error"}
        value=await self.ops.artifact("evaluation","eval123","log_tail")
        self.assertEqual(value["value"],"evaluation error")

    async def test_full_native_evaluation_log_pages(self):
        import json
        output=self.ops.root/"Output"/"B1k2026"/"eval"
        (output/"env01").mkdir(parents=True)
        (output/"job.json").write_text(json.dumps({"job_id":"eval123"}))
        payload="a"*127+"汉"+"b"*300
        (output/"env01"/"evaluator.log").write_text(payload,encoding="utf-8")
        (output/"env01"/"evaluator-parent.log").symlink_to("/etc/passwd")
        self.jobs.row={"output":str(output)}
        catalog=await self.ops.artifact("evaluation","eval123","log_pages")
        self.assertEqual([r["field"] for r in catalog["logs"]],["env01/evaluator.log"])
        chunks=[]
        offset=0
        while offset is not None:
            page=await self.ops.artifact("evaluation","eval123","log_pages",
                "env01/evaluator.log",offset,1)
            chunks.append(page["value"])
            offset=page["next_offset"]
        self.assertEqual("".join(chunks),payload)
        with self.assertRaises(WorkbenchError):
            await self.ops.artifact("evaluation","eval123","log_pages","../../etc/passwd")
        with self.assertRaises(WorkbenchError):
            await self.ops.artifact("evaluation","eval123","log_pages","env01/evaluator.log",9999)
        self.assertFalse((await self.ops.artifact("evaluation","wrong","log_pages"))["available"])

    async def test_checkpoint_metadata_exact_identity_and_no_raw_contents(self):
        import json
        path="/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train011/step020000/checkpoint"
        sha="b"*64
        manifest={"run_id":"b1k2026__v0__v00__train011","optimizer_step":20000,
                  "checkpoint_sha256":sha,"private":"not returned"}
        config={"model_type":"gr00t","hidden_size":1024,"private":"not returned"}
        async def read(route, *, params):
            self.assertEqual(route,"/api/registry/storage")
            name=params["path"]
            data=manifest if name.endswith("checkpoint_manifest.json") else config
            return dict(path=name,type="file",is_symlink=False,truncated=False,preview=json.dumps(data))
        with patch.object(self.wb,"_request",side_effect=read):
            result=await self.ops.checkpoint_metadata("A100",path,sha)
            self.assertTrue(result["recorded_identity_verified"])
            self.assertFalse(result["weights_rehashed"])
            self.assertEqual(result["config"]["hidden_size"],1024)
            self.assertNotIn("private",json.dumps(result))
            with self.assertRaises(WorkbenchError):
                await self.ops.checkpoint_metadata("A100",path,"a"*64)
            with self.assertRaises(WorkbenchError):
                await self.ops.checkpoint_metadata("A100","/etc",sha)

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

    async def test_auto_evaluation_queue_nested_page(self):
        self.wb.responses["/api/training/auto-evaluation"] = {
            "available": True, "plans": [{"id": "a"}, {"id": "b"}], "pending": []}
        page = await self.ops.options("evaluation", "auto_evaluation_queue.plans", 1, 1)
        self.assertEqual(page["items"], [{"id": "b"}])
        self.assertEqual(page["total"], 2)
        self.assertIsNone(page["next_offset"])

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

    async def test_navigation_observation_raw_records_and_media_no_legacy_score(self):
        from workbench.artifacts.episodes import native_rows
        from workbench.mcp.workbench_client import _normalise_result
        mode="task40-navigation-door-window-v1"
        output=self.ops.root/"evaluation"
        (output/"videos").mkdir(parents=True)
        (output/"videos"/"real.mp4").write_bytes(b"synthetic-media-source")
        raw=dict(unit_id="real",source_episode_id=8180,seed=42,attempt=1,valid=True,
                 steps=2418,video_ref="videos/real.mp4",navigation_observation_mode=mode,
                 legacy_shadow={"valid":True,"steps":1560},stages=[],
                 navigation_observation={"actual_steps":2418})
        stage=dict(navigation_observation_mode=mode,recorded_units=1,planned_units=1,
                   navigation_observation={"eligible_valid":1,"actual_steps":[2418],"research_denominator_eligible":False})
        self.jobs.row=dict(id="job",state="complete",stage_protocol="diagnostic-stage-v1",
                           stage_plan={"navigation_observation_mode":mode},stage_summary=stage,
                           task_id="make_microwave_popcorn",output=str(output),
                           stage_records=[],navigation_observation_records=[raw])
        rows=native_rows(self.jobs.row)
        self.assertEqual([(r["key"],r["video_file"],r["valid"]) for r in rows],[("native:real","videos/real.mp4",True)])
        result=await self.ops.artifact("evaluation","job","navigation_observation")
        self.assertTrue(result["available"])
        self.assertEqual(result["items"][0]["episode_key"],"native:real")
        self.assertEqual(result["items"][0]["navigation_observation"]["actual_steps"],2418)
        self.assertFalse(result["research_denominator_eligible"])
        self.assertEqual((await self.ops.diagnostics("job",section="media"))["episode_keys"],["native:real"])
        with patch("workbench.mcp.media_export._probe",return_value=dict(duration_s=1.,fps=30.,width=1,height=1)):
            media=await self.ops.diagnostics("job","native:real","media")
        self.assertTrue(media["available"])
        self.assertEqual(media["source_name"],"real.mp4")
        self.assertFalse((await self.ops.diagnostics("job","native:real","failure_timeline"))["available"])
        result=_normalise_result(self.jobs.row)["metrics"]
        self.assertEqual(result["episodes_valid"],1)
        self.assertIsNone(result["success_rate"])
        self.assertIsNone(result["episodes_successful"])
        self.jobs.row.update(stage_records=[dict(raw,unit_id="stale")],navigation_observation_records=[])
        self.assertEqual(native_rows(self.jobs.row),[])
        self.assertFalse((await self.ops.artifact("evaluation","job","navigation_observation"))["available"])
        self.jobs.row.update(stage_summary=None,navigation_observation_records=None)
        result=_normalise_result(self.jobs.row)["metrics"]
        self.assertIsNone(result["episodes_valid"])
        self.assertIsNone(result["success_rate"])
        self.jobs.row["navigation_observation_records"]=[raw,raw]
        with self.assertRaises(WorkbenchError):
            await self.ops.artifact("evaluation","job","navigation_observation")

    async def test_base_pose_raw_and_invalid_records_never_become_legacy_scores(self):
        from workbench.mcp.workbench_client import _normalise_result
        config=dict(forward_m=.1,left_m=0.,yaw_deg=0.)
        records=[dict(unit_id='real',valid=True,sequence_success=True),
                 dict(unit_id='bad',valid=False,sequence_success=False,invalid_reason='contact')]
        self.jobs.row=dict(id='job',stage_protocol='diagnostic-stage-v1',
            stage_plan=dict(stage_base_pose=config),stage_records=[],stage_base_pose_records=records,
            stage_summary=dict(stage_base_pose=dict(valid=1,invalid=1),recorded_units=2,planned_units=2))
        result=await self.ops.artifact('evaluation','job','stage_base_pose')
        self.assertEqual([r['unit_id'] for r in result['items']],['real','bad'])
        self.assertTrue(all(r['raw_evidence']['artifact']=='stage_diagnostics.json' for r in result['items']))
        self.assertFalse(result['research_denominator_eligible'])
        invalid=await self.ops.artifact('evaluation','job','invalid_reasons')
        self.assertEqual(invalid['items'][0]['invalid_reason'],'contact')
        self.assertFalse((await self.ops.diagnostics('job','native:real','failure_timeline'))['available'])
        metrics=_normalise_result(self.jobs.row)['metrics']
        self.assertEqual(metrics['episodes_valid'],1)
        self.assertEqual(metrics['episodes_invalid'],1)
        self.assertIsNone(metrics['success_rate'])
        self.assertIsNone(metrics['episodes_successful'])
        self.assertFalse(metrics['research_denominator_eligible'])

    async def test_base_pose_large_invalid_evidence_has_bounded_public_summary(self):
        import copy,json
        record=dict(unit_id='invalid',valid=False,steps=0,invalid_reason='failure: '+'x'*100000,
            stage_base_pose_receipt=dict(state_fields=dict(passed=False,max_abs_error=12.,
                differences=['particle velocity']*10000,details=[dict(actual=1,expected=0)]*10000)))
        original=copy.deepcopy(record)
        self.jobs.row=dict(id='job',stage_plan=dict(stage_base_pose=dict(forward_m=0.,left_m=0.,yaw_deg=0.)),
            stage_base_pose_records=[record])
        for artifact in ('stage_base_pose','invalid_reasons'):
            result=await self.ops.artifact('evaluation','job',artifact)
            self.assertNotIn('oversized_item',result)
            self.assertLess(len(json.dumps(result)),6000)
            self.assertTrue(result['items'][0]['invalid_reason_truncated'])
            self.assertEqual(len(result['items'][0]['raw_evidence']['record_sha256']),64)
        self.assertEqual(record,original)

    async def test_base_pose_v3_native_field_failure_reaches_registered_results(self):
        cfg=dict(forward_m=.1,left_m=0.,yaw_deg=0.)
        reason='base pose popcorn positions invalid shape or nonfinite at sample 2'
        row=dict(unit_id='invalid-v3',valid=False,steps=0,invalid_reason=reason,stage_base_pose=cfg,
            stage_base_pose_receipt=dict(protocol='base-pose-engineering-v3',particle_contact_isolation='unknown',
                particle_samples=[dict(sample=1,particle_count=270,
                    dynamics={'positions':[[0.,0.,0.]]*270})]))
        self.jobs.row=dict(id='job',stage_plan=dict(stage_base_pose=cfg),stage_base_pose_records=[row])
        for artifact in ('stage_base_pose','invalid_reasons'):
            result=await self.ops.artifact('evaluation','job',artifact)
            item=result['items'][0]
            self.assertEqual(item['invalid_reason'],reason)
            if artifact=='stage_base_pose':
                receipt=item['stage_base_pose_receipt']
                self.assertEqual(receipt['particle_contact_isolation'],'unknown')
                self.assertEqual(receipt['particle_samples'],[dict(sample=1,particle_count=270)])

    async def test_base_pose_v2_large_failure_projection_keeps_each_guard(self):
        import copy,hashlib,json
        cfg=dict(forward_m=0.,left_m=0.,yaw_deg=0.)
        comparison=dict(passed=False,max_abs_error=12.,differences=['state/path/'+('x'*180)]*10000)
        ring=dict(passed=False,before=dict(current_idx=0,fully_filled=True,past_samples=[[0.,0.]]*5),
            after=dict(current_idx=0,fully_filled=True,past_samples=[[.1,.1]]*5))
        checks=[dict(tick=t,position_error_m=.01,quaternion_component_error=.002,nonbase_joint_max_error_rad=.01,
            pose_errors=dict(max_robot_joint_error=.01),truth=dict(open=False,door_angle_rad=.02),
            articulations=comparison,state_fields=comparison,particle_metadata=comparison,
            robot_velocity=dict(passed=False,base_indices=list(range(6)),projected_step_delta=[.01]*28),
            gripper_filter=dict(gripper_left=ring,gripper_right=ring)) for t in range(1,5)]
        record=dict(unit_id='invalid-v2',valid=False,steps=0,invalid_reason='protected state failed',
            stage_base_pose_receipt=dict(protocol='base-pose-single-restore-v2',
                propagation_checks=checks,particle_initial_dynamics={'positions':[[1.,2.,3.]]*10000}))
        original=copy.deepcopy(record)
        self.jobs.row=dict(id='job',stage_plan=dict(stage_base_pose=cfg),stage_base_pose_records=[record])
        for artifact in ('stage_base_pose','invalid_reasons'):
            result=await self.ops.artifact('evaluation','job',artifact)
            self.assertNotIn('oversized_item',result)
            self.assertLess(len(json.dumps(result)),32000)
            item=result['items'][0]
            if artifact=='invalid_reasons':
                self.assertEqual(item['invalid_reason'],'protected state failed')
                self.assertEqual(item['raw_evidence']['record_sha256'],
                    hashlib.sha256(json.dumps(record,sort_keys=True,ensure_ascii=True).encode()).hexdigest())
                continue
            rows=item['stage_base_pose_receipt']['propagation_checks']
            self.assertEqual([r['tick'] for r in rows],[1,2,3,4])
            for r in rows:
                for k in ('articulations','state_fields','particle_metadata'):
                    self.assertEqual(r[k]['difference_count'],10000)
                    self.assertEqual(len(r[k]['first_differences']),6)
                    self.assertEqual(r[k]['max_abs_error'],12.)
                self.assertFalse(r['gripper_filter']['gripper_left']['passed'])
                self.assertEqual(r['robot_velocity']['over_bound_indices'],list(range(28)))
                self.assertEqual(r['quaternion_component_error'],.002)
            self.assertEqual(item['raw_evidence']['record_sha256'],
                hashlib.sha256(json.dumps(record,sort_keys=True,ensure_ascii=True).encode()).hexdigest())
        self.assertEqual(record,original)

    async def test_deploy_requires_source_identity_not_gpu(self):
        state={"head":"a"*40,"changes":[],"refs_stable":True,"changes_truncated":False}
        self.jobs.receipt={"state":"synced","digest":"c"*64,"source_commit":"a"*40,"source_policy":"git-commit-v1"}
        with patch("workbench.mcp.operations.get_status",return_value=state):
            result=await self.ops.deploy("a"*40)
            self.assertTrue(result["ok"])
            self.assertEqual(self.jobs.calls[-1],("post","training","sync",
                {"device":"a100","benchmark":"b1k2026","once":True,"if_changed":True,"expected_commit":"a"*40}))
            with self.assertRaises(WorkbenchError):
                await self.ops.deploy("b"*40)
        state["changes"]=[{"path":"Output/result.json"}]
        with patch("workbench.mcp.operations.get_status",return_value=state):
            self.assertTrue((await self.ops.deploy("a"*40))["ok"])
        state["changes"]=[{"path":"benchmarks/b1k2026/training/worker.py"}]
        with patch("workbench.mcp.operations.get_status",return_value=state):
            self.assertTrue((await self.ops.deploy("a"*40))["ok"])
            self.jobs.receipt["source_commit"]="b"*40
            self.assertFalse((await self.ops.deploy("a"*40))["ok"])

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


from workbench.maintenance import maintenance_guard, MaintenanceBusy
from workbench.mcp import service_restart as s

def active_training():
    return {'id':'b1k2026__v0__v00__train010','kind':'training','device':'a100',
            'state':'running','progress':{'step':6175,'worker_alive':True}}


class MaintenanceTests(unittest.IsolatedAsyncioTestCase):
    def test_active_remote_training_only(self):
        job = active_training()
        data = {'status':'ok','read_errors':[],'active_jobs':[job]}
        self.assertEqual(s.protected_jobs(data)[0]['step'],6175)
        for bad in (dict(job,device='local'),dict(job,state='starting'),
                    dict(job,kind='evaluation'),dict(job,progress={'step':6175})):
            with self.assertRaises(ValueError):
                s.protected_jobs(dict(data,active_jobs=[bad]))
        with self.assertRaises(ValueError):
            s.protected_jobs(dict(data,status='partial'))

    def test_remote_inference_and_durable_queue(self):
        inference=dict(id='123:456',kind='inference',device='a100',state='ready',
                       pid=123,start_ticks=456,port=5593,checkpoint_sha256='a'*64)
        queue=dict(active_training(),id='b1k2026__v0__v02__train002',state='queued',
                   progress={'step':0,'worker_alive':False},queue={'supervisor_alive':True})
        data=dict(status='ok',read_errors=[],active_jobs=[inference,queue])
        keep=s.protected_jobs(data)
        self.assertEqual([j['kind'] for j in keep],['inference','queue'])
        self.assertEqual(len(s.verify_protected_after(keep,{j['id']:j for j in [inference,queue]})),2)
        for bad in (dict(inference,device='local'),dict(inference,pid=124),
                    dict(queue,queue={'supervisor_alive':False})):
            with self.assertRaises(ValueError):
                s.protected_jobs(dict(data,active_jobs=[bad]))
        with self.assertRaises(ValueError):
            s.verify_protected_after(keep,{inference['id']:dict(inference,port=5594),
                                           queue['id']:queue})

    def test_manager_namespace_process_inventory(self):
        import json
        name=s.TARGETS['workbench'][0]
        cg='/user.slice/'+name
        payload=dict(type='a(sus)',data=[[[cg,123,'web'],[cg,124,'ssh']]])
        with patch.object(s.subprocess,'run',return_value=type('Result',(),{'stdout':json.dumps(payload)})()):
            self.assertEqual(s.manager_cgroup_pids(name,cg),{123,124})
        payload['data'][0][1][0]='/unrelated'
        with patch.object(s.subprocess,'run',return_value=type('Result',(),{'stdout':json.dumps(payload)})()):
            with self.assertRaises(ValueError):
                s.manager_cgroup_pids(name,cg)

    def test_mutations_block_exclusive_maintenance(self):
        with tempfile.TemporaryDirectory() as root:
            with maintenance_guard(root):
                with self.assertRaises(MaintenanceBusy):
                    with maintenance_guard(root,exclusive=True):
                        self.fail('unexpected exclusive lock')
            with maintenance_guard(root,exclusive=True):
                with self.assertRaises(MaintenanceBusy):
                    with maintenance_guard(root):
                        self.fail('unexpected shared lock')

    def test_scoped_source_allows_dirty_unrelated_and_pins_runtime(self):
        from workbench.mcp import git_reader
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'workbench/mcp').mkdir(parents=True)
            (root/'benchmarks').mkdir()
            runtime=root/'workbench/mcp/example.py'
            runtime.write_text('value = 1\\n'.replace('\\n','\n'))
            state={'head':'a'*40,'origin_main_cached':'a'*40,'refs_stable':True,
                   'clean':False,'operation_markers':[],'conflicts':[]}
            status=b' M benchmarks/example.py\x00?? tests/new_test.py\x00 M workbench/mcp/example.py\x00'
            with patch.object(s,'get_status',return_value=state), patch.object(git_reader,'_git',return_value=status):
                first=s.source_check(root,'a'*40,'mcp')
                self.assertEqual([r['path'] for r in first['dirty_runtime_files']],['workbench/mcp/example.py'])
                runtime.write_text('value = 2\\n'.replace('\\n','\n'))
                with self.assertRaisesRegex(ValueError,'changed since preview'):
                    s.require_same_source(root,'a'*40,'mcp',first)
                runtime.write_text('def broken(:')
                with self.assertRaisesRegex(ValueError,'syntax invalid'):
                    s.source_check(root,'a'*40,'mcp')

    def test_source_still_rejects_unsynced_conflicts_and_missing_runtime(self):
        from workbench.mcp import git_reader
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            state={'head':'a'*40,'origin_main_cached':'a'*40,'refs_stable':True,
                   'clean':False,'operation_markers':[],'conflicts':[]}
            for bad in (dict(state,origin_main_cached='b'*40),
                        dict(state,conflicts=['workbench/mcp/server.py']),
                        dict(state,operation_markers=['MERGE_HEAD'])):
                with patch.object(s,'get_status',return_value=bad):
                    with self.assertRaisesRegex(ValueError,'synchronized'):
                        s.source_check(root,'a'*40,'both')
            with patch.object(s,'get_status',return_value=state), patch.object(git_reader,'_git',return_value=b' D workbench/mcp/server.py\x00'):
                with self.assertRaisesRegex(ValueError,'missing'):
                    s.source_check(root,'a'*40,'mcp')

    async def test_preview_rejects_child_processes_and_unknown_target(self):
        with patch.object(s,'source_check',return_value={'sha256':'stable'}), patch.object(s,'inventory',new=AsyncMock(return_value=[])), \
                patch.object(s,'unit_state',return_value={'pid':1,'child_pids':[2]}):
            with self.assertRaisesRegex(ValueError,'child processes'):
                await s.preview('/tmp',None,'both','a'*40)
            with self.assertRaisesRegex(ValueError,'target'):
                await s.preview('/tmp',None,'ssh','a'*40)

    def test_unit_state_requests_empty_stop_properties(self):
        from types import SimpleNamespace
        name=s.TARGETS['workbench'][0]
        raw='LoadState=loaded\nActiveState=active\nSubState=running\nMainPID=123\nControlGroup=/test\nKillMode=process\nExecStop=\nExecStopPost=\n'
        with patch.object(s.subprocess,'run',return_value=SimpleNamespace(stdout=raw)) as call:
            row=s.unit_state(name,inspect_children=False)
            self.assertIn('--all',call.call_args.args[0])
            self.assertTrue(row['stop_hooks_clear'])

    def test_typed_stop_hooks_require_empty_arrays(self):
        from types import SimpleNamespace
        name=s.TARGETS['workbench'][0]
        empty=SimpleNamespace(stdout='{"type":"a(sasbttttuii)","data":[]}')
        nonempty=SimpleNamespace(stdout='{"type":"a(sasbttttuii)","data":[["/bin/false"]]}')
        with patch.object(s.subprocess,'run',side_effect=[empty,empty]) as call:
            self.assertTrue(s.stop_hooks_clear(name))
            self.assertEqual(call.call_args.args[0][-1],'ExecStopPost')
        with patch.object(s.subprocess,'run',side_effect=[empty,nonempty]):
            self.assertFalse(s.stop_hooks_clear(name))

    async def test_process_only_web_reload_binds_stop_policy_not_query_pids(self):
        unit={'unit':s.TARGETS['workbench'][0],'pid':1,'child_pids':[2],
              'kill_mode':'process','stop_hooks_clear':True}
        with patch.object(s,'source_check',return_value={'sha256':'stable'}),patch.object(s,'inventory',new=AsyncMock(return_value=[])), \
                patch.object(s,'unit_state',side_effect=[unit,dict(unit,child_pids=[3,4])]):
            one=await s.preview('/tmp',None,'workbench','a'*40)
            two=await s.preview('/tmp',None,'workbench','a'*40)
        self.assertEqual(one['preview_sha256'],two['preview_sha256'])
        self.assertEqual(two['observed_service_processes'][0]['child_pids'],[3,4])
        for bad in (dict(unit,kill_mode='control-group'),dict(unit,stop_hooks_clear=False),
                    dict(unit,unit=s.TARGETS['mcp'][0])):
            with self.assertRaises(ValueError):
                s.restart_identity(bad)

    async def test_mcp_only_preview_does_not_depend_on_gpu_inventory(self):
        unit={'unit':s.TARGETS['mcp'][0],'pid':123,'child_pids':[],
              'kill_mode':'control-group','stop_hooks_clear':True,'stop_dependents':[]}
        with patch.object(s,'source_check',return_value={'sha256':'stable'}), \
                patch.object(s,'unit_state',return_value=unit), \
                patch.object(s,'inventory',new=AsyncMock(side_effect=ValueError('offline GPU'))) as inventory:
            plan=await s.preview('/tmp',None,'mcp','a'*40)
            self.assertEqual(plan['safety_scope'],'mcp_unit_only')
            self.assertEqual(plan['protected_jobs'],[])
            inventory.assert_not_awaited()
            with self.assertRaisesRegex(ValueError,'offline GPU'):
                await s.preview('/tmp',None,'both','a'*40)
        for bad in (dict(unit,child_pids=[456]),dict(unit,stop_hooks_clear=False),
                    dict(unit,stop_dependents=['memory-vla-web-8765.service'])):
            with self.assertRaises(ValueError):
                s.restart_identity(bad)

    async def test_mcp_only_receipt_does_not_require_gpu_inventory(self):
        with tempfile.TemporaryDirectory() as root:
            unit={'unit':s.TARGETS['mcp'][0],'pid':123,'child_pids':[],
                  'kill_mode':'control-group','stop_hooks_clear':True,'stop_dependents':[]}
            plan={'preview_sha256':'same','units':[unit],'protected_jobs':[],
                  'source_identity':{'sha256':'stable'}}
            s.write_receipt(root,{'request_id':'request-01','status':'scheduled',
                'target':'mcp','expected_commit':'a'*40,'preview_sha256':'same'})
            client=AsyncMock()
            client.get_experiments.side_effect=ValueError('offline GPU')
            with patch.object(s,'preview',new=AsyncMock(return_value=plan)), \
                    patch.object(s,'source_check',return_value={'sha256':'stable'}), \
                    patch.object(s,'unit_state',return_value=unit), \
                    patch.object(s,'WorkbenchClient',return_value=client), \
                    patch.object(s,'ready',new=AsyncMock(return_value={'pid':456})), \
                    patch.object(s.subprocess,'run') as run:
                await s.execute(root,'request-01')
                run.assert_called_once_with(['systemctl','--user','restart',unit['unit']],
                    check=True,timeout=90,capture_output=True,text=True)
                client.get_experiments.assert_not_awaited()
            row=s.read_receipt(root,'request-01')
            self.assertEqual(row['status'],'completed')
            self.assertEqual(row['worker_verification'],'not_applicable_mcp_unit_only')

    async def test_preview_stable_as_remote_step_advances(self):
        unit={'unit':s.TARGETS['workbench'][0],'pid':1,'child_pids':[]}
        with patch.object(s,'source_check',return_value={'sha256':'stable'}),patch.object(s,'unit_state',return_value=unit), \
                patch.object(s,'inventory',new=AsyncMock(side_effect=[
                    [{'id':'train','step':6001}],[{'id':'train','step':6002}]])):
            one=await s.preview('/tmp',None,'workbench','a'*40)
            two=await s.preview('/tmp',None,'workbench','a'*40)
            self.assertEqual(one['preview_sha256'],two['preview_sha256'])

    async def test_schedule_deduplicates_and_uses_fixed_timer(self):
        with tempfile.TemporaryDirectory() as root:
            plan={'preview_sha256':'abc','target':'mcp','expected_commit':'a'*40}
            with patch.object(s,'preview',new=AsyncMock(return_value=plan)),patch.object(s.subprocess,'run') as run:
                with self.assertRaisesRegex(ValueError,'fresh preview'):
                    await s.schedule(root,None,'request-01','mcp','a'*40,'wrong')
                run.assert_not_called()
                row=await s.schedule(root,None,'request-01','mcp','a'*40,'abc')
                self.assertEqual(row['status'],'scheduled')
                self.assertEqual(s.read_receipt(root,'request-01')['status'],'scheduled')
                self.assertIn('systemd-run',run.call_args.args[0])
                self.assertIn('workbench.mcp.service_restart',run.call_args.args[0])
                with self.assertRaises(ValueError):
                    await s.schedule(root,None,'request-02','mcp','a'*40,'abc')
                run.assert_called_once()

    async def test_changed_state_prevents_restart(self):
        with tempfile.TemporaryDirectory() as root:
            s.write_receipt(root,{'request_id':'request-01','status':'scheduled',
                'target':'mcp','expected_commit':'a'*40,'preview_sha256':'old'})
            with patch.object(s,'preview',new=AsyncMock(return_value={'preview_sha256':'new'})), \
                    patch.object(s.subprocess,'run') as run:
                await s.execute(root,'request-01')
                run.assert_not_called()
            self.assertEqual(s.read_receipt(root,'request-01')['status'],'blocked')

    async def test_completed_receipt_protects_running_remote_worker(self):
        with tempfile.TemporaryDirectory() as root:
            unit={'unit':s.TARGETS['workbench'][0],'pid':1,'child_pids':[]}
            keep=[{'id':'train','step':6001}]
            preview={'preview_sha256':'same','units':[unit],'protected_jobs':keep,
                     'source_identity':{'sha256':'stable'}}
            s.write_receipt(root,{'request_id':'request-01','status':'scheduled',
                'target':'workbench','expected_commit':'a'*40,'preview_sha256':'same'})
            client=AsyncMock()
            client.get_experiments.return_value={'status':'ok','read_errors':[],
                'jobs':[{'id':'train','state':'running','progress':{'step':6002}}]}
            with patch.object(s,'preview',new=AsyncMock(return_value=preview)), \
                    patch.object(s,'source_check',return_value={'sha256':'stable'}),patch.object(s,'unit_state',return_value=unit), \
                    patch.object(s,'WorkbenchClient',return_value=client), \
                    patch.object(s,'ready',new=AsyncMock(return_value={'pid':2})), \
                    patch.object(s.subprocess,'run') as run:
                await s.execute(root,'request-01')
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0],['systemctl','--user','restart',unit['unit']])
            row=s.read_receipt(root,'request-01')
            self.assertEqual(row['status'],'completed')
            self.assertEqual(row['protected_after'][0]['step'],6002)


    async def test_legacy_bootstrap_uses_configured_managers_not_local_label(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'configs').mkdir()
            (root/'configs/workbench_devices.json').write_text(json.dumps({
                'a100':{'b1k2026':True},
                'extra':{'evaluation':True},
                'training_only':{}}))
            client=AsyncMock()
            client._request.side_effect=WorkbenchError('workbench_http_error','not found',status=404)
            sources=await s.registered_sources(root,client)
            self.assertEqual(sources['b1k']['inference'],['a100','extra'])
            self.assertIn('local',sources['b1k2026']['inference'])
            self.assertEqual(sources['b1k']['training'],['a100','extra','local','training_only'])
            client._request.side_effect=WorkbenchError('workbench_http_error','failure',status=503)
            with self.assertRaises(WorkbenchError):
                await s.registered_sources(root,client)

    async def test_explicit_registered_source_failure_is_not_ignored(self):
        wb=FakeWorkbench()
        wb.responses={'/api/training/jobs':{'jobs':[]},
                      '/api/inference/jobs':WorkbenchError('workbench_http_error','unreachable',status=400),
                      '/api/launch/jobs':{'jobs':[]}}
        data=await wb.get_experiments(benchmark='b1k',sources={'training':['a100'],'inference':['a100']})
        self.assertEqual(data['status'],'partial')
        self.assertEqual(data['read_errors'][0]['message'],'unreachable')
        with self.assertRaisesRegex(ValueError,'inference/a100'):
            s.protected_jobs(data)

class ActSourceHandoffTests(unittest.TestCase):
    def test_exact_untracked_source_only(self):
        import subprocess
        from workbench.mcp.git_reader import get_diff
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            def git(*args):
                subprocess.run(["git", "-C", folder, *args], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            git("init")
            git("-c", "user.email=test@example.invalid", "-c", "user.name=Test",
                "commit", "--allow-empty", "-m", "base")
            name = "benchmarks/b1k2026/act/runtime.py"
            file = root / name
            file.parent.mkdir(parents=True)
            file.write_text("VALUE = 1\n")
            (root / "private.py").write_text("PRIVATE = 2\n")
            source = get_diff(root, [name])["untracked_source"]
            self.assertEqual(source["content"], "VALUE = 1\n")
            self.assertEqual(len(source["git_blob_sha1"]), 40)
            self.assertIsNone(get_diff(root, ["private.py"])["untracked_source"])
            self.assertIsNone(get_diff(root, [name, "private.py"])["untracked_source"])
            self.assertIsNone(get_diff(root, [name], "staged")["untracked_source"])
            file.unlink()
            file.symlink_to(root / "private.py")
            with self.assertRaises(OSError):
                get_diff(root, [name])
            file.unlink()
            file.write_text("VALUE = 1\n")
            git("add", name)
            self.assertIsNone(get_diff(root, [name])["untracked_source"])

