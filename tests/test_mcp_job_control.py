"""No live GPU, network or job mutation: test the MCP adapter with a fake native API."""
import json
import unittest
from unittest.mock import patch

import httpx

from workbench.mcp.job_control import JobControl, _request_config
from workbench.mcp.workbench_client import WorkbenchClient, WorkbenchError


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

    async def _rows(self, kind, *, job_id=None):
        return self.rows[kind]

    async def _post(self, kind, action, config):
        self.calls.append((kind, action, dict(config)))
        return {"pid": 123, "start_ticks": 456,
                "serve_spec": {"checkpoint_sha256": self.sha}, "state": "loading"}


def inference():
    return dict(checkpoint="/checkpoint", gpu_index=2, port=5585,
                source_dir="/upstream", python_path="/python", task="make_microwave_popcorn")


def base_pose_policy_fixture():
    from benchmarks.b1k2026.evaluation.stage_runner import BASE_POSE_CHECKPOINT
    return dict(host='a100',port=5585,control_mode='temporal_ensemble',execution_steps=None,rtc=False,
        source={'revision':'frozen-upstream'},adapter_source='/frozen-adapter',checkpoint_sha256=BASE_POSE_CHECKPOINT,
        language=dict(mode='task_description',text_prompt='task'),
        external_process=dict(host='a100',port=5585,pid=123,start_ticks=456))


class TestJobControl(unittest.IsolatedAsyncioTestCase):
    def base_pose_request(self):
        from benchmarks.b1k2026.evaluation.stage_runner import BASE_POSE_CAPTURE, BASE_POSE_CHECKPOINT
        return dict(task='make_microwave_popcorn',protocol='b1k2026_websocket',
            use_existing_policy=True,engineering_only=True,native_diagnostics=False,
            capture_job_id=BASE_POSE_CAPTURE,checkpoint_sha256=BASE_POSE_CHECKPOINT,
            gpu_index=0,rollouts=3,seed=42,stage_budget_steps=858,policy_host='a100',policy_port=5585,
            stage_selection=dict(execution='independent',stage_ids=['task040_8f4e844fcf43']),
            stage_base_pose=dict(forward_m=.1,left_m=0,yaw_deg=0))

    def test_base_pose_public_request_is_fixed_and_exclusive(self):
        req=self.base_pose_request()
        from benchmarks.b1k2026.evaluation.stage_runner import BASE_POSE_CONDITIONS
        for values in BASE_POSE_CONDITIONS:
            config=dict(zip(('forward_m','left_m','yaw_deg'),values))
            self.assertEqual(_request_config('evaluation',dict(req,stage_base_pose=config))['stage_base_pose'],config)
        tail=_request_config('evaluation',dict(req,seed=43,rollouts=2))
        self.assertEqual((tail['seed'],tail['rollouts']),(43,2))
        for start,count in ((44,3),(45,2),(46,1)):
            admitted=_request_config('evaluation',dict(req,seed=start,rollouts=count))
            self.assertEqual((admitted['seed'],admitted['rollouts']),(start,count))
        for update in (dict(engineering_only=False),dict(stage_base_pose=None),dict(seed=45),
                       dict(seed=46,rollouts=2),dict(seed=41,rollouts=1),dict(seed=47,rollouts=1),
                       dict(seed=True),dict(rollouts=True),dict(rollouts=0),
                       dict(navigation_observation_mode='task40-navigation-door-window-v1'),
                       dict(rollouts=4),dict(stage_budget_steps=857),dict(device='a100'),
                       dict(capture_job_id='other'),dict(checkpoint_sha256='a'*64),
                       dict(recovery_mode='native-v1'),dict(environment_gpus=[0]),
                       dict(stage_gripper_intervention=dict(mode='empty_retry',hold_ticks=12)),
                       dict(stage_base_pose=dict(forward_m=.1,left_m=.1,yaw_deg=0)),
                       dict(stage_base_pose=dict(forward_m=float('nan'),left_m=0,yaw_deg=0)),
                       dict(stage_base_pose=dict(forward_m=True,left_m=0,yaw_deg=0))):
            with self.subTest(update=update),self.assertRaises(WorkbenchError):
                _request_config('evaluation',dict(req,**update))

    async def test_base_pose_preview_start_rejects_changed_resolved_sources(self):
        import copy
        from unittest.mock import AsyncMock
        from workbench.mcp.job_control import _preview_digest
        req=_request_config('evaluation',self.base_pose_request())
        plan=dict(checkpoint_sha256=req['checkpoint_sha256'],stage_plan=dict(
            selection=req['stage_selection'],engineering_only=True,research_denominator_eligible=False,task_prompt='task',
            checkpoint_sha256=req['checkpoint_sha256'],bundle_job=req['capture_job_id'],
            bundle_sha256='b'*64,stage_base_pose=req['stage_base_pose'],source_sha256={'worker':'a'*64},
            units=[dict(seed=42+i,stage_base_pose=req['stage_base_pose'],state_ref='state:780',budgets={'door':858}) for i in range(3)]))
        from benchmarks.b1k2026.evaluation.stage_runner import base_pose_binding
        plan.update(research_denominator_eligible=False,policy_identity=base_pose_policy_fixture())
        plan['stage_base_pose_sha256']=base_pose_binding(plan)
        receipt=dict(plan=plan)
        sha=_preview_digest('evaluation',req,receipt)
        changed=copy.deepcopy(receipt)
        changed['plan']['stage_plan']['source_sha256']['worker']='c'*64
        changed['plan']['stage_base_pose_sha256']=base_pose_binding(changed['plan'])
        self.assertNotEqual(sha,_preview_digest('evaluation',req,changed))
        with self.assertRaises(WorkbenchError): _preview_digest('evaluation',req,dict(plan={}))
        for mutate in ('seed','stage_base_pose','budgets'):
            bad=copy.deepcopy(receipt)
            bad['plan']['stage_plan']['units'][0][mutate]=None
            with self.assertRaises(WorkbenchError): _preview_digest('evaluation',req,bad)
        control=Fake()
        control._check_policy=AsyncMock(return_value=None)
        control._post=AsyncMock(return_value=receipt)
        public=await control.preview('evaluation',req)
        self.assertEqual(public['preview_sha256'],sha)
        control._post.return_value=changed
        with self.assertRaises(WorkbenchError):
            await control.start('evaluation',req,sha,submission_request_id='pose-cpu-contract')
        self.assertEqual([c.args[1] for c in control._post.call_args_list],['preview','preview'])

        # A re-prepared policy change is rejected before native start, even if
        # the new native response is internally self-consistent.
        for path,value in ((('external_process','pid'),124),(('external_process','start_ticks'),457),
                (('host',),'changed'),(('port',),5586),(('source','revision'),'other'),
                (('adapter_source',),'/changed'),(('language','text_prompt'),'changed')):
            changed=copy.deepcopy(receipt);policy=changed['plan']['policy_identity']
            target=policy
            for key in path[:-1]:target=target[key]
            target[path[-1]]=value
            if path==('host',):policy['external_process']['host']=value
            if path==('port',):policy['external_process']['port']=value
            if path==('language','text_prompt'):changed['plan']['stage_plan']['task_prompt']=value
            changed['plan']['stage_base_pose_sha256']=base_pose_binding(changed['plan'])
            control._post.reset_mock();control._post.return_value=changed
            with self.assertRaises(WorkbenchError):
                await control.start('evaluation',req,sha,submission_request_id='pose-changed')
            self.assertEqual([c.args[1] for c in control._post.call_args_list],['preview'])
        control._post.reset_mock()
        control._post.side_effect=[receipt,dict(id='pose-cpu',stage_base_pose_sha256=plan['stage_base_pose_sha256'])]
        await control.start('evaluation',req,sha,submission_request_id='pose-fixed')
        self.assertEqual(control._post.call_args.args[2]['expected_stage_base_pose_sha256'],plan['stage_base_pose_sha256'])


    def test_stage_gripper_intervention_request_is_scoped(self):
        req = dict(task="make_microwave_popcorn", protocol="b1k2026_websocket",
            use_existing_policy=True, engineering_only=True, native_diagnostics=False,
            capture_job_id="fixture", gpu_index=0, rollouts=2, seed=42,
            policy_host="a100", policy_port=5585,
            stage_selection=dict(execution="independent", stage_ids=["task040_8f4e844fcf43"]),
            stage_gripper_intervention=dict(mode="empty_retry",hold_ticks=12))
        self.assertEqual(_request_config("evaluation",req)["stage_gripper_intervention"], req["stage_gripper_intervention"])
        for bad in (dict(req, engineering_only=False), dict(req, stage_selection=None),
                    dict(req, recovery_mode="native-v1"), dict(req, device="a6000"),
                    dict(req, stage_gripper_intervention=dict(mode="oracle_release",hold_ticks=12,release_angle_deg=90)),
                    dict(req, stage_gripper_intervention=dict(mode="empty_retry",hold_ticks=0)),
                    dict(req, stage_selection=dict(execution="continuous",stage_ids=["task040_8f4e844fcf43"]))):
            with self.assertRaises(WorkbenchError): _request_config("evaluation",bad)

    async def test_stage_gripper_intervention_receipts_via_registered_artifact(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from workbench.mcp.operations import Operations
        config=dict(mode="empty_retry",hold_ticks=12)
        receipt=dict(status="trigger",mode="empty_retry",applied_tick=12,actual_gripper=1.,native_step_returned=True)
        ops=object.__new__(Operations)
        ops.jobs=SimpleNamespace(_find=AsyncMock(return_value=dict(stage_records=[
            dict(unit_id="a",seed=42,valid=True,steps=50,stage_gripper_intervention=config,stage_gripper_intervention_receipts=[receipt]),
            dict(unit_id="b",seed=43,valid=True,steps=50)])))
        result=await ops.artifact("evaluation","job","stage_gripper_intervention",limit=1)
        self.assertTrue(result["available"]); self.assertEqual(result["total"],1)
        self.assertEqual(result["items"][0]["receipts"],[receipt])
        ops.jobs._find.return_value=dict(stage_records=[])
        result=await ops.artifact("evaluation","job","stage_gripper_intervention")
        self.assertFalse(result["available"])

    def test_v04_velocity_lookahead_forwarded_only_for_v04(self):
        recipe = {"recipe": "sequence_lookahead_velocity_v1", "horizon": 8, "lookahead": 8}
        req = dict(version="V_0_4", run_id="b1k2026__v0__v04__train001",
                   initiator="user", gpus=[2], velocity_lookahead=recipe)
        self.assertEqual(_request_config("training", req)["velocity_lookahead"], recipe)
        for bad in (dict(req, version="V_0_2"), dict(req, run_id="b1k2026__v0__v02__train001")):
            with self.assertRaises(WorkbenchError):
                _request_config("training", bad)

    async def test_failed_training_detail_accepts_list_metrics_and_progress_schema(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        control = Fake()
        control.rows["training"][0].update(
            state="failed",
            worker_alive=False,
            error="saved relative quantile bounds differ from train-only reference",
        )
        control.workbench = SimpleNamespace(_request=AsyncMock(return_value={
            "metrics": [{"step": 10000, "loss": 0.05}],
            "progress": [{"step": 10000}],
            "log_tail": "ValueError: saved relative quantile bounds differ from train-only reference",
            "job": {"resume": {"available": False, "reason": "raw native checkpoint"}},
        }))
        result = await control.detail(
            "training", "b1k2026__v0__v00__train009")
        job = result["job"]
        self.assertEqual(job["metrics"], [{"step": 10000, "loss": 0.05}])
        self.assertFalse(job["resume"]["available"])
        self.assertEqual(
            job["failure_analysis"]["category"],
            "unclassified_terminal_failure",
        )

    async def test_resume_uses_exact_native_recovery_and_preview(self):
        from unittest.mock import AsyncMock
        control = Fake()
        run = "b1k2026__v0__v00__train010__preflight002"
        checkpoint = "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train010/preflight002/step000002/checkpoint"
        detail = {"job": {"id": run, "state": "failed", "worker_alive": False,
            "resume": {"available": True, "unsaved_steps": 2, "recovery_confirmation": {
                "expected_checkpoint": checkpoint, "expected_adapter_source_sha256": {"worker.py": "a"*64},
                "discard_unsaved_steps": True}}}}
        request = {"operation": "resume", "run_id": run, "reason": "retry verified storage recovery",
                   "discard_unsaved_steps": True}
        async def post(kind, action, payload):
            self.assertEqual((kind,action), ("training","resume"))
            self.assertEqual(payload["run"], run)
            self.assertEqual(payload["expected_checkpoint"], checkpoint)
            self.assertTrue(payload["discard_unsaved_steps"])
            control.calls.append(dict(payload))
            return {"state": "preview" if payload["preview"] else "queued", "run": run,
                    "optimizer_step": 2}
        with patch.object(control, "detail", new=AsyncMock(return_value=detail)), patch.object(control, "_post", side_effect=post):
            for bad in (dict(request, discard_unsaved_steps=False), dict(request, expected_checkpoint="/wrong")):
                with self.assertRaises(WorkbenchError):
                    await control.preview("training", bad)
            preview = await control.preview("training", request)
            result = await control.start("training", request, preview["preview_sha256"])
            self.assertEqual(result["job_id"], run)
            self.assertEqual([p["preview"] for p in control.calls], [True, True, False])
            detail["job"]["worker_alive"] = True
            with self.assertRaises(WorkbenchError):
                await control.start("training", request, preview["preview_sha256"])
            self.assertEqual(len(control.calls), 3)

    async def test_continuation_respects_native_direct_resume(self):
        from unittest.mock import AsyncMock
        control = Fake()
        run = "b1k2026__v0__v00__train010"
        detail = {"job": {"id": run, "state": "failed", "worker_alive": False,
            "resume": {"available": True, "unsaved_steps": 0,
                "default_enqueue": False, "enqueue_editable": False,
                "recovery_confirmation": {"expected_checkpoint": "/checkpoint",
                                         "expected_adapter_source_sha256": {"worker.py": "b"*64}}}}}
        async def post(kind, action, payload):
            self.assertEqual((kind, action), ("training", "resume"))
            self.assertIs(payload["enqueue"], False)
            self.assertEqual(payload["expected_adapter_source_sha256"], {"worker.py": "b"*64})
            return {"state": "preview" if payload["preview"] else "starting", "run": run}
        req = {"operation": "resume", "run_id": run, "reason": "approved source repair"}
        with patch.object(control, "detail", new=AsyncMock(return_value=detail)), patch.object(control, "_post", side_effect=post):
            preview = await control.preview("training", req)
            self.assertIs(preview["native_request"]["enqueue"], False)
            result = await control.start("training", req, preview["preview_sha256"])
            self.assertEqual(result["job_id"], run)

    async def test_resume_preview_accepts_native_http202_without_mutation(self):
        native_client = httpx.AsyncClient
        calls = []
        def handler(request):
            calls.append((request.url.path, json.loads(request.content)))
            return httpx.Response(202, json={"run": "b1k2026__v0__v00__train010", "state": "preview"})
        transport = httpx.MockTransport(handler)
        control = JobControl(WorkbenchClient("http://127.0.0.1:8765"))
        with patch("workbench.mcp.job_control.httpx.AsyncClient",
                   side_effect=lambda **kwargs: native_client(transport=transport, **kwargs)):
            await control._post("training", "resume", {"preview": True})
            with self.assertRaises(WorkbenchError):
                await control._post("inference", "resume", {"preview": True})
        self.assertEqual(calls, [("/api/training/resume", {"preview": True})])

    async def test_gr00t_start_rejects_wrong_native_training_identity(self):
        from unittest.mock import AsyncMock
        control = Fake()
        run = "b1k2026__v0__v00__train012"
        request = {"run_id":run,"initiator":"agent","agent_plan":{"version":"v001","node":"train"},"gpus":[0]}
        async def post(kind, action, config):
            return {"run":run if action=="preview" else "b1k2026__v0__v00__train013"}
        with patch.object(control,"_post",side_effect=post):
            preview=await control.preview("training",request)
            with self.assertRaisesRegex(WorkbenchError,"exact run identity"):
                await control.start("training",request,preview["preview_sha256"])
        with patch.object(control,"_post",new=AsyncMock(return_value={"run":run})):
            preview=await control.preview("training",request)
            self.assertEqual((await control.start("training",request,preview["preview_sha256"]))["job_id"],run)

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

    def test_explicit_gripper_te_scope_and_no_default_field(self):
        from benchmarks.b1k2026.inference.workbench import GRIPPER_TE_CHECKPOINT
        req = dict(version="V_0_2", task="make_microwave_popcorn", protocol="b1k2026_websocket",
            model_role="self_trained", checkpoint="/checkpoint", checkpoint_sha256=GRIPPER_TE_CHECKPOINT,
            use_existing_policy=True, engineering_only=True, native_diagnostics=False,
            capture_job_id="20261201-001920-c8eb0e81", stage_budget_steps=858,
            gpu_index=0, rollouts=2, seed=42, policy_host="a100", policy_port=5585,
            stage_selection=dict(execution="independent", language="task", stage_ids=["task040_8f4e844fcf43"]))
        for mode in ("latest-v1", "aligned-v1"):
            self.assertEqual(_request_config("inference", dict(inference(), gripper_te_mode=mode))["gripper_te_mode"], mode)
            selected = dict(req, gripper_te_mode=mode)
            self.assertEqual(_request_config("evaluation", selected)["gripper_te_mode"], mode)
            for bad in (dict(selected, engineering_only=False), dict(selected, native_diagnostics=True),
                        dict(selected, checkpoint_sha256="b"*64), dict(selected, stage_budget_steps=859),
                        dict(selected, execution_steps=4), dict(selected, stage_selection=None),
                        dict(selected, stage_base_pose={'dx_m':0.01}),
                        dict(selected, policy_endpoints=[]), dict(selected, gripper_te_mode="bogus")):
                with self.assertRaises(WorkbenchError):
                    _request_config("evaluation", bad)
        self.assertNotIn("gripper_te_mode", _request_config("inference", inference()))

    async def test_gripper_te_ready_endpoint_is_exact_and_never_legacy(self):
        from benchmarks.b1k2026.inference.workbench import GRIPPER_TE_CHECKPOINT
        control = Fake()
        control.rows["inference"][0].update(checkpoint_sha256=GRIPPER_TE_CHECKPOINT,
            serve_spec=dict(checkpoint_sha256=GRIPPER_TE_CHECKPOINT, gripper_te_mode="aligned-v1"))
        request = dict(policy_host="a100", policy_port=5585, checkpoint_sha256=GRIPPER_TE_CHECKPOINT,
                       gripper_te_mode="aligned-v1")
        await control._check_policy(request)
        with self.assertRaises(WorkbenchError):
            await control._check_policy({k:v for k,v in request.items() if k!="gripper_te_mode"})
        with self.assertRaises(WorkbenchError):
            await control._check_policy(dict(request, gripper_te_mode="latest-v1"))

    async def test_aa_preview_and_start_without_inference_dependencies(self):
        import sys
        from benchmarks.b1k2026.evaluation.full_scene_protocol import aa_service_binding
        from benchmarks.b1k2026.inference.behavior_seed import AA_CHECKPOINT, AA_RUN
        from benchmarks.b1k2026.inference.server import (
            BEHAVIOR_SEED_SCHEDULE, validate_action_mux_settings, validate_behavior_seed_spec)

        endpoint = dict(host="a100", port=5591)
        process = dict(endpoint, pid=123, start_ticks=456)
        req = dict(version="V_0_2", task="make_microwave_popcorn", protocol="b1k2026_websocket",
            model_role="self_trained", checkpoint="/checkpoint", checkpoint_sha256=AA_CHECKPOINT,
            engineering_only=True, native_diagnostics=False, use_existing_policy=True,
            language_mode="task_description", gpu_index=0, seed=760301, instance=0, rollouts=5,
            instances=[0, 1], environment_gpus=[0, 0], policy_endpoints=[endpoint, endpoint],
            policy_host="a100", policy_port=5591, action_mux=dict(enabled=True, mode="all_model"),
            paired_instance_seeds={str(i): 760000+i for i in range(301, 311)})
        spec = dict(endpoint, version=req["version"], task_name=req["task"], method=req["model_role"],
            gpu_index=0, env={"CUDA_VISIBLE_DEVICES": "0"}, checkpoint_sha256=AA_CHECKPOINT,
            checkpoint=dict(path="/checkpoint", model_horizon=40, max_action_dim=132,
                            valid_action_steps=16, physical_action_dim=23, raw_state_dim=61),
            training_identity=dict(run_id=AA_RUN, optimizer_step=20000, checkpoint_sha256=AA_CHECKPOINT),
            language=dict(mode="task_description", text_prompt="task"), control_mode="temporal_ensemble",
            rtc=False, session_isolation="connection-v1", source=dict(revision="fixture"), adapter_source="/src",
            action_mux=dict(output="/mux", **validate_action_mux_settings()), behavior_seed=42,
            behavior_seed_output="/noise", behavior_seed_schedule=BEHAVIOR_SEED_SCHEDULE)
        control = Fake()
        control.rows["inference"] = [dict(process, serve_spec=spec, state="ready")]
        resolved = dict(spec, external_process=process,
                        external_verifier=dict(ssh_host="fixture@a100", source="/src", project="/fixture"))

        async def post(kind, action, payload):
            binding = aa_service_binding(resolved)
            if action == "preview":
                return dict(plan=dict(policy_identity=resolved, aa_service_sha256=binding, request=payload,
                    checkpoint_sha256=AA_CHECKPOINT, engineering_only=True, research_denominator_eligible=False,
                    rollouts=10))
            self.assertEqual((kind, action, payload["expected_aa_service_sha256"]), ("evaluation", "start", binding))
            return dict(id="aa-cpu", checkpoint_sha256=AA_CHECKPOINT, aa_service_sha256=binding)

        with patch.dict(sys.modules, numpy=None, torch=None, msgpack=None), patch.object(control, "_post", post):
            # A previous test may have imported the legacy numerical diagnostic.
            sys.modules.pop("benchmarks.b1k2026.diagnostics.target_shift_service", None)
            preview = await control.preview("evaluation", req)
            result = await control.start("evaluation", req, preview["preview_sha256"])
            self.assertEqual(result["job_id"], "aa-cpu")
            self.assertEqual(result["native_receipt"]["aa_service_sha256"], aa_service_binding(resolved))
            for bad in (dict(spec, gpu_index=1, env={"CUDA_VISIBLE_DEVICES": "1"}), dict(spec, port=5586)):
                with self.assertRaises(ValueError):
                    validate_behavior_seed_spec(bad)

    async def test_explicit_action_chunk_steps_preview_start(self):
        control = Fake()
        request = dict(inference(), execution_steps=8)
        preview = await control.preview("inference", request)
        self.assertEqual(preview["request"]["execution_steps"], 8)
        with self.assertRaises(WorkbenchError):
            await control.start("inference", dict(request, execution_steps=4), preview["preview_sha256"])
        result = await control.start("inference", request, preview["preview_sha256"])
        self.assertEqual(result["job_id"], "123:456")
        self.assertEqual(control.calls[-1][2]["execution_steps"], 8)
        for invalid in (0, 17, True, "8", 8.0, None):
            with self.assertRaises(WorkbenchError):
                _request_config("inference", dict(request, execution_steps=invalid))
        self.assertNotIn("execution_steps", _request_config("inference", inference()))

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

    async def test_a6000_evaluation_preserves_explicit_device(self):
        control = Fake()
        request = dict(protocol="b1k2026_websocket", use_existing_policy=True,
                       gpu_index=0, rollouts=10, seed=42, policy_host="a100",
                       policy_port=5585, checkpoint_sha256=control.sha,
                       device="a6000")
        self.assertEqual(_request_config("evaluation", request)["device"], "a6000")
        await control.preview("evaluation", request)
        self.assertEqual(control.calls[-1][2]["device"], "a6000")
        control.rows["evaluation"][0].update(
            id="a6000eval",
            device="a6000",
            output="/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval004",
        )
        await control.stop("evaluation", "a6000eval")
        self.assertEqual(control.calls[-1][2]["device"], "a6000")
        with self.assertRaises(WorkbenchError):
            _request_config("evaluation", dict(request, device="remote"))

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


    def test_act_native_fields_are_scoped(self):
        training = dict(method_family="ACT", version="ACT", task=40,
            run_id="b1k2026__act__task40__engineering001", initiator="agent",
            agent_plan={"version":"v001","node":"ACT-ENG003"}, dataset="/dataset",
            checkpoint="from_scratch", steps=300, batch_size=16, gpu_index=0,
            enqueue=False, notes="ACT engineering baseline")
        self.assertEqual(_request_config("training",training)["device"],"a100")
        for bad in (dict(training, whole_body_fk={}),dict(training, enqueue=True),
                    dict(training,run_id="b1k2026__v0__v00__train009"),
                    dict(training,method_family="V0"),dict(training,task=0)):
            with self.assertRaises(WorkbenchError):
                _request_config("training",bad)
        req = dict(method_family="ACT",checkpoint="/checkpoint",gpu_index=0,
                   port=5585,task=40,lifecycle="temporary")
        self.assertEqual(_request_config("inference",req)["task"],40)
        with self.assertRaises(WorkbenchError):
            _request_config("inference",dict(req,source_dir="/unexpected"))

    async def test_act_policy_family_binding_and_stop_route(self):
        control = Fake()
        req = dict(method_family="ACT",version="ACT",task="make_microwave_popcorn",
                   protocol="b1k2026_websocket",use_existing_policy=True,
                   gpu_index=0,rollouts=10,seed=42,policy_host="a100",policy_port=5585,
                   model_role="act",language_mode="none",engineering_only=True,
                   checkpoint="/checkpoint",checkpoint_sha256=control.sha)
        with self.assertRaises(WorkbenchError):
            await control.preview("evaluation",req)
        control.rows["inference"][0]["method_family"]="ACT"
        await control.preview("evaluation",req)
        await control.stop("inference","123:456")
        self.assertEqual(control.calls[-1][2]["method_family"],"ACT")
        control.rows["evaluation"]=[dict(id="abcdef",state="running",method_family="ACT",
            output="/nvme3/projects/memory_vla/Output/B1k2026/engineering/act-workbench-integration/runs/b1k2026__act__task40__engineering001/evaluations/step000300/task040/eval001")]
        await control.stop("evaluation","abcdef")
        self.assertIn("act-workbench-integration",control.calls[-1][2]["run"])
        control.rows["evaluation"][0]["output"]="/tmp/other"
        with self.assertRaises(WorkbenchError):
            await control.stop("evaluation","abcdef")

    async def test_native_transport_uses_only_fixed_route_and_json(self):
        calls = []

        def handler(request):
            calls.append((request.method, request.url.path, json.loads(request.content)))
            return httpx.Response(200, json={"state": "preview"})

        native_client = httpx.AsyncClient
        transport = httpx.MockTransport(handler)
        control = JobControl(WorkbenchClient("http://127.0.0.1:8765"))
        with patch("workbench.mcp.job_control.httpx.AsyncClient",
                   side_effect=lambda **kwargs: native_client(transport=transport, **kwargs)):
            await control.preview("inference", inference())
            with self.assertRaises(WorkbenchError):
                await control._post("training", "delete", {})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0:2], ("POST", "/api/inference/preview"))
        self.assertEqual(calls[0][2]["device"], "a100")

    async def test_transport_timeout_does_not_retry_submission(self):
        calls = []

        def handler(request):
            calls.append(request.url.path)
            raise httpx.ReadTimeout("mock lost response", request=request)

        native_client = httpx.AsyncClient
        transport = httpx.MockTransport(handler)
        control = JobControl(WorkbenchClient("http://127.0.0.1:8765"))
        with patch("workbench.mcp.job_control.httpx.AsyncClient",
                   side_effect=lambda **kwargs: native_client(transport=transport, **kwargs)):
            with self.assertRaises(WorkbenchError) as cm:
                await control._post("inference", "start", inference())
        self.assertEqual(cm.exception.code, "submission_unknown")
        self.assertEqual(calls, ["/api/inference/start"])


    async def test_http_202_start_and_stop_are_accepted_not_completed(self):
        calls = []

        def handler(request):
            path = request.url.path
            calls.append(path)
            status = 200 if path.endswith("/preview") else 202
            return httpx.Response(status, json={
                "pid": 123, "start_ticks": 456, "port": 5585,
                "state": "loading" if path.endswith("/start") else "stopping",
                "checkpoint_sha256": "a" * 64})

        native_client = httpx.AsyncClient
        transport = httpx.MockTransport(handler)
        control = JobControl(WorkbenchClient("http://127.0.0.1:8765"))
        rows = Fake().rows["inference"]
        from unittest.mock import AsyncMock
        with patch("workbench.mcp.job_control.httpx.AsyncClient",
                   side_effect=lambda **kwargs: native_client(transport=transport, **kwargs)), \
             patch.object(control, "_rows", new=AsyncMock(return_value=rows)):
            preview = await control.preview("inference", inference())
            result = await control.start("inference", inference(), preview["preview_sha256"])
            self.assertTrue(result["ok"])
            self.assertEqual(result["status"], "submitted")
            self.assertEqual(result["job_id"], "123:456")
            stopped = await control.stop("inference", result["job_id"])
            self.assertTrue(stopped["ok"])
            self.assertEqual(stopped["status"], "stop_requested")
        self.assertEqual(calls, ["/api/inference/preview", "/api/inference/preview",
                                 "/api/inference/start", "/api/inference/stop"])

    async def test_http_202_other_native_mutations_and_error_receipts(self):
        calls = []
        responses = [
            (202, {"run": "train001", "state": "starting"}),
            (202, {"state": "pausing"}),
            (202, {"id": "eval001", "state": "starting"}),
            (202, {"state": "pausing"}),
            (202, {"error": "ambiguous receipt"}),
            (202, {}),
            (202, {"ok": False}),
            (409, {"error": "resource occupied"}),
            (500, {"error": "response lost"}),
            (201, {"state": "starting"}),
            (202, {"state": "preview"}),
        ]

        def handler(request):
            calls.append(request.url.path)
            status, body = responses[len(calls)-1]
            return httpx.Response(status, json=body)

        native_client = httpx.AsyncClient
        transport = httpx.MockTransport(handler)
        control = JobControl(WorkbenchClient("http://127.0.0.1:8765"))
        with patch("workbench.mcp.job_control.httpx.AsyncClient",
                   side_effect=lambda **kwargs: native_client(transport=transport, **kwargs)):
            for kind, action in (("training", "start"), ("training", "stop"),
                                 ("evaluation", "start"), ("evaluation", "pause")):
                self.assertIn("state", await control._post(kind, action, {}))
            for code in ("submission_unknown", "submission_unknown", "submission_unknown",
                         "native_rejected", "submission_unknown", "submission_unknown"):
                with self.assertRaises(WorkbenchError) as cm:
                    await control._post("inference", "start", {})
                self.assertEqual(cm.exception.code, code)
            with self.assertRaises(WorkbenchError):
                await control._post("inference", "preview", {})
        self.assertEqual(len(calls), len(responses))


class NativeInferenceDiagnosticsTests(unittest.TestCase):
    def test_native_sources_compile(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        for name in (
            "benchmarks/b1k2026/evaluation/native_diagnostics.py",
            "benchmarks/b1k2026/evaluation/native_diagnostic_client.py",
            "benchmarks/b1k2026/inference/workbench.py",
            "benchmarks/b1k2026/inference/server.py",
            "benchmarks/b1k2026/evaluation/runner.py",
            "benchmarks/b1k2026/evaluation/workbench.py",
            "benchmarks/b1k2026/evaluation/stage_native.py",
            "benchmarks/b1k2026/evaluation/progress.py",
            "benchmarks/b1k2026/evaluation/evaluator.py",
            "workbench/artifacts/native_inference_diagnostics.py",
            "workbench/artifacts/episode_diagnostics.py",
        ):
            compile((root/name).read_bytes(), name, "exec")

    def test_wire_scope_and_budget(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('requires NumPy in native inference runtime')
        from benchmarks.b1k2026.evaluation import native_diagnostics as nd
        obs = {f"camera{i}::rgb": np.zeros((2,2,3),dtype=np.uint8) for i in range(3)}
        obs.update({"robot::proprio":np.zeros(61,dtype=np.float32),
                    "robot::cam_rel_poses":np.zeros(21,dtype=np.float32)})
        identity=dict(job_id="job",scope="env01",episode="episode1",attempt=1,
                      nonce="1"*32,tick=60,checkpoint_sha256="a"*64,stride=60,max_samples=16)
        wire, req=nd.make_request(obs,identity)
        clean, actual=nd.receive(wire,"a"*64)
        self.assertEqual(set(clean),set(obs))
        self.assertEqual(actual,req)
        _, other=nd.make_request(obs,dict(identity,scope="env02"))
        self.assertNotEqual(nd.relative(req),nd.relative(other))
        with self.assertRaises(ValueError):nd.receive(wire,"b"*64)
        with self.assertRaises(ValueError):nd.make_request(obs,dict(identity,tick=61))
        with self.assertRaises(ValueError):nd.make_request(obs,dict(identity,tick=960))
        with self.assertRaises(ValueError):nd.config(dict(stride=0,max_samples=16))

    def test_diagnostic_quota_does_not_retry_action(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('requires NumPy in native inference runtime')
        import tempfile
        from types import SimpleNamespace
        from benchmarks.b1k2026.evaluation import native_diagnostics as nd
        obs = {f"camera{i}::rgb": np.zeros((2,2,3),dtype=np.uint8) for i in range(3)}
        obs.update({"robot::proprio":np.zeros(61,dtype=np.float32),
                    "robot::cam_rel_poses":np.zeros(21,dtype=np.float32)})
        wire,_=nd.make_request(obs,dict(job_id="job",scope="env01",episode="episode1",
            attempt=1,nonce="1"*32,tick=0,checkpoint_sha256="a"*64,stride=60,max_samples=16))
        calls=[]
        def fail(value):
            calls.append(value)
            raise RuntimeError("native failure")
        wrapper=SimpleNamespace(act=fail)
        with tempfile.TemporaryDirectory() as folder:
            nd.install(wrapper,folder,"a"*64,dict(samples=nd.MAX_SERVICE_SAMPLES,bytes=0))
            with self.assertRaises(RuntimeError):wrapper.act(wire)
        self.assertEqual(len(calls),1)
        self.assertNotIn(nd.TAG,calls[0])


def test_act_canonical_training_identity():
    from workbench.mcp.job_control import _identity
    from workbench.mcp.workbench_client import _normalise_training_job
    run="b1k2026__act__task40__engineering003"
    row=dict(method_family="ACT",version="ACT",id="engineering003",run=run,run_id=run,state="running",step=10,max_steps=400)
    assert _identity("training",row)==run
    assert _normalise_training_job(row,device="a100")["id"]==run
    row["run_id"]="b1k2026__act__task40__engineering004"
    assert _identity("training",row)=="unknown"


async def _exercise_exact_evaluation_lookup():
    from unittest.mock import AsyncMock
    client=WorkbenchClient("http://unused")
    with patch.object(client,"_request",new=AsyncMock(return_value={"jobs":[{"id":"abc","state":"complete"}]})) as read:
        control=JobControl(client)
        assert (await control._find("evaluation","abc"))["id"]=="abc"
        read.assert_awaited_once_with("/api/launch/jobs",params={"benchmark":"b1k2026","job_id":"abc","coverage":"0"})
        read.return_value={"jobs":[{"id":"abc"},{"id":"abc"}]}
        try:
            await control._find("evaluation","abc")
        except WorkbenchError as error:
            assert error.code=="job_not_unique"
        else:
            raise AssertionError("ambiguous identity accepted")
        read.return_value={"jobs":[{"id":"abc"}],"device_errors":{"a6000":"unavailable"}}
        try:
            await control._find("evaluation","abc")
        except WorkbenchError as error:
            assert error.code=="inventory_unavailable"
        else:
            raise AssertionError("partial inventory accepted")


def test_exact_evaluation_lookup_is_scoped_and_fails_closed():
    import asyncio
    asyncio.run(_exercise_exact_evaluation_lookup())
