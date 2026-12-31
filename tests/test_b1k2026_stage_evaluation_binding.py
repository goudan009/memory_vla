import json
import os
from pathlib import Path
import tempfile
import unittest
import pytest
from unittest.mock import patch

from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
from benchmarks.b1k2026.stages import StageRegistry


class EvaluationStageBoundaryTests(unittest.TestCase):
    def test_base_pose_requires_new_stage_before_allocation(self):
        manager=B1K2026EvaluationMixin()
        with self.assertRaisesRegex(ValueError,'stage_base_pose requires'):
            manager._v12_prepare(dict(task='make_microwave_popcorn',
                stage_base_pose=dict(forward_m=.1,left_m=0,yaw_deg=0)))

    def test_diagnostic_continuation_cannot_become_full_task(self):
        manager = B1K2026EvaluationMixin()
        manager.native_run = lambda _: (Path('/unused'), dict(stage_protocol='diagnostic-stage-v1'))
        with self.assertRaisesRegex(ValueError, 'refusing full-task fallback'):
            manager._native_resume(dict(resume_from='fixture'))

    def test_partial_and_stale_requests_rejected_before_policy_or_allocation(self):
        payload = dict(schema_version=1, task_id=40, dataset_revision='fixture',
            annotation_revision='fixture', task_prompt='task',
            stages=[dict(stage_id=x, label=x) for x in ('a', 'b')],
            episodes=[dict(source_episode_id=8180, length=20, occurrences=[
                dict(stage_id=x, occurrence_id=x, start=i*10, end=(i+1)*10)
                for i, x in enumerate(('a', 'b'))])])
        registry = StageRegistry(payload)
        request = dict(task='make_microwave_popcorn', sentinel='stop_before_native_prepare',
            stage_selection=dict(stage_ids=['a'], execution='independent', language='task',
                                 registry_sha256=registry.sha256))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'task040.json').write_text(json.dumps(payload))
            manager = B1K2026EvaluationMixin()
            manager.root = root
            with patch.dict(os.environ, B1K2026_STAGE_REGISTRY_ROOT=directory):
                with self.assertRaisesRegex(ValueError, 'sentinel'):
                    manager._v12_prepare(request)
                request['stage_selection']['registry_sha256'] = '0'*64
                with self.assertRaisesRegex(ValueError, 'registry changed'):
                    manager._v12_prepare(request)
                request['stage_selection'].update(stage_ids=['a', 'b'], execution='continuous',
                                                 registry_sha256=registry.sha256)
                # Both verified partial and full selections reject unknown launch
                # parameters before model or resource allocation.
                with self.assertRaisesRegex(ValueError, 'sentinel'):
                    manager._v12_prepare(request)
                self.assertEqual(sorted(p.name for p in root.iterdir()), ['task040.json'])

    def test_gripper_intervention_requires_independent_open_door_before_allocation(self):
        manager=B1K2026EvaluationMixin()
        request=dict(task="make_microwave_popcorn",stage_gripper_intervention=dict(mode="empty_retry",hold_ticks=12),
            engineering_only=True,native_diagnostics=False,capture_job_id="fixture",use_existing_policy=True)
        with self.assertRaisesRegex(ValueError,"stage gripper intervention requires"):
            manager._v12_prepare(request)



@pytest.mark.parametrize('base_pose,stage_chunk',[(False,None),(True,None),(False,'door'),(False,'grasp'),(False,'navigation')])
def test_navigation_window_native_prepare_binds_real_shaped_capture(monkeypatch,tmp_path,base_pose,stage_chunk):
    """Actual Workbench prepare route, with isolated checkpoint and mocked capture reads."""
    from test_v12_workbench_route import LaunchManager, _training_checkpoint, c
    from benchmarks.b1k2026.evaluation.stage_runner import NAVIGATION_WINDOW,NAVIGATION_STAGES,BASE_POSE_CHECKPOINT
    import benchmarks.b1k2026.evaluation.stage_bundle as bundles
    import pytest
    manager=LaunchManager(tmp_path,log_root=tmp_path/"logs")
    upstream=tmp_path/"upstream";upstream.mkdir()
    behavior=tmp_path/"behavior";behavior.mkdir()
    python=tmp_path/"python";python.touch()
    folder="v02/train001/step020000" if stage_chunk else "v00/train001/step000004"
    checkpoint=tmp_path/"Output/B1k2026/v0"/folder/"checkpoint";checkpoint.mkdir(parents=True)
    identity=_training_checkpoint(checkpoint)
    if stage_chunk:
        (tmp_path/"official").mkdir()
        identity.update(version="V_0_2",run_id="b1k2026__v0__v02__train001",optimizer_step=20000)
    if base_pose or stage_chunk:
        # Published metadata is mocked, no weights or simulator are involved.
        identity['checkpoint_sha256']=BASE_POSE_CHECKPOINT
        monkeypatch.setattr(c,'inspect_inference_checkpoint',lambda *a:identity)
    (checkpoint.parent.parent/"job.json").write_text(json.dumps(dict(run_id=identity["run_id"],data_manifest_sha256=identity["data_manifest_sha256"],request={})))
    monkeypatch.setattr(c,"inspect_upstream",lambda root:dict(root=str(root),revision=c.FORK_REVISION))
    monkeypatch.setattr(manager,"_v12_config",lambda:dict(python=python,upstream=upstream,behavior_python=python,
                behavior_root=behavior,checkpoint=(tmp_path/"official" if stage_chunk else checkpoint),checkpoint_sha256=identity["checkpoint_sha256"]))
    monkeypatch.setattr(manager,"_stage_gpu_preflight",lambda *a:dict(free_mb=35000))
    prompt=identity["task_prompts"]["40"]
    grasp = "task040_1967bff4ce71"
    ids = (*NAVIGATION_STAGES,grasp)
    episode = 8217 if stage_chunk == "grasp" else 8180
    payload=dict(schema_version=1,task_id=40,dataset_revision="fixture",annotation_revision="fixture",
        task_prompt=prompt,stages=[dict(stage_id=s,label=s) for s in ids],
        episodes=[dict(source_episode_id=episode,split="validation",length=1255,
            occurrences=[dict(stage_id=s,occurrence_id=f"skill_{i}",start=a,end=b)
            for i,(s,a,b) in enumerate(zip(ids,(0,780,1209),(780,1209,1255)))])])
    registry=StageRegistry(payload)
    catalog=tmp_path/"catalog";catalog.mkdir()
    (catalog/"task040.json").write_text(json.dumps(payload))
    monkeypatch.setenv("B1K2026_STAGE_REGISTRY_ROOT",str(catalog))
    req=dict(version="V_0_0",benchmark="b1k2026",protocol=c.B1K2026,task="make_microwave_popcorn",
        model_role="self_trained",engineering_only=True,checkpoint=str(checkpoint),
        checkpoint_sha256=identity["checkpoint_sha256"],instance=0,rollouts=5,gpu_index=1,
        policy_host="127.0.0.1",policy_port=8040,notes="Eval048 shaped isolated fixture",
        seed=20261223,attempt=1,language_mode="task_description",record_video=True)
    if stage_chunk:
        req["version"]="V_0_2"

    spec=manager._v12_prepare(req,policy_only=True)
    spec=dict(spec,control_mode="temporal_ensemble",rtc=False,adapter_source="fixture")
    if stage_chunk:
        spec.update(execution_steps=16,control_mode="receeding_horizon")
        spec.update(dict(task40_k16_ack=True,task40_gripper_open_confirm_ticks=0) if stage_chunk == "grasp" else dict(stage_chunk_ack=True))
    service=dict(spec,pid=42,start_ticks="123",state="ready",serve_spec=spec)
    manager.policy_resolver=lambda *a:service
    capture="20261201-001920-c8eb0e81" if episode == 8180 else "20261223-001920-a234aaaa"
    available={f"skill_{i}":dict(stage_id=s,state_ref="native-state:"+str(i),goal_ref="goal:"+str(i))
               for i,s in enumerate(ids)}
    bundle=dict(job_id=capture,sha256="a"*64,bundle=dict(source_episode_id=episode,settings=dict(hold_steps=3),
               entries={k:dict(truth={}) for k in available}),available=available)
    monkeypatch.setattr(bundles,"load_capture",lambda *a,**k:bundle)
    monkeypatch.setattr(bundles,"digest",lambda *a:"d"*64)
    monkeypatch.setattr(bundles,"capture_door_completion",lambda *a:dict(target_rad=1.55,start_rad=0.,tolerance_rad=.03))
    monkeypatch.setattr(bundles,"validate_capture_entry",lambda *a,**k:None)
    req.update(use_existing_policy=True,native_diagnostics=False,capture_job_id=capture,
        stage_selection=dict(stage_ids=list(NAVIGATION_STAGES),execution="continuous",language="task",registry_sha256=registry.sha256),
        navigation_observation_mode=NAVIGATION_WINDOW)
    if stage_chunk:
        from workbench.mcp.job_control import _request_config, _preview_digest
        from benchmarks.b1k2026.inference.workbench import NativeInferenceManager
        req.pop("navigation_observation_mode")
        chosen = {"door":ids[1],"navigation":ids[0],"grasp":grasp}[stage_chunk]
        repeats = 10 if stage_chunk == "grasp" else 2
        req.update(rollouts=repeats,stage_selection=dict(execution="independent",language="task",stage_ids=[chosen],registry_sha256=registry.sha256))
        flags = dict(task40_k16_ack=True) if stage_chunk == "grasp" else dict(stage_chunk_ack=True, execution_steps=16)
        req.update(flags)
        if stage_chunk != "grasp":
            req["stage_budget_steps"] = 858 if stage_chunk == "door" else 225
        inf=NativeInferenceManager(manager)
        monkeypatch.setattr(inf,"_gpus",lambda:[dict(index=1)])
        ireq=dict(task=req["task"],checkpoint=str(checkpoint),source_dir=str(upstream),
                  python_path=str(python),gpu_index=1,port=8044,lifecycle="temporary",**flags)
        ip=inf.prepare(ireq,check_port=False)
        assert ("--task40-k16-ack" if stage_chunk == "grasp" else "--stage-chunk-ack") in ip["argv"] and "--native-diagnostic-output" not in ip["argv"]
        assert _preview_digest("inference",_request_config("inference",ireq),ip)
        monkeypatch.setattr(bundles,"capture_door_completion",lambda *a:dict(start_frame=780,end_frame=1209,target_rad=1.55,start_rad=0.,tolerance_rad=.03))
        import benchmarks.b1k2026.data.manifest as manifest
        monkeypatch.setattr(manifest,"digest",lambda *a:"d"*64)
        plan=manager.prepare(req)["plan"]
        assert [u["seed"] for u in plan["stage_plan"]["units"]]==list(range(20261223,20261223+repeats))
        assert plan["stage_plan"]["source_episode_id"] == episode
        for unit in plan["stage_plan"]["units"]:
            assert unit["stages"][0]["stage_id"] == chosen
            assert list(unit["budgets"].values()) == [req.get("stage_budget_steps",92)]
        assert plan["research_denominator_eligible"] is False and plan["evaluator"]["stage_chunk_ack"] is True
        frozen=plan["stage_chunk_sha256"]
        assert manager.prepare(dict(req,expected_stage_chunk_sha256=frozen))["plan"]["stage_chunk_sha256"]==frozen
        assert _preview_digest("evaluation",_request_config("evaluation",req),dict(plan=plan))
        for invalid_selection in (dict(stage_ids=["unregistered"]),dict(registry_sha256="f"*64)):
            with pytest.raises(ValueError):
                manager.prepare(dict(req,stage_selection=req["stage_selection"]|invalid_selection))
        service["state"]="stopped"
        with pytest.raises(ValueError):
            manager.prepare(req)
        service["state"]="ready"
        # The same port with a different process cannot reuse the preview.
        service["pid"]=47
        with pytest.raises(ValueError,match="prepare binding changed"):
            manager.prepare(dict(req,expected_stage_chunk_sha256=frozen))
        service["pid"]=42
        # Both resume paths reject partial/legacy archives; a partially applied action
        # is never a license for repeating the physical rollout.
        import signal, asyncio, subprocess
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from benchmarks.b1k2026.evaluation.runner import stage_retry_decision
        for old in (dict(policy_identity=dict(stage_chunk_ack=True)),dict(stage_plan=dict(stage_chunk_ack=True)),plan):
            monkeypatch.setattr(manager,"native_run",lambda *a,old=old:(tmp_path,old))
            with pytest.raises(ValueError,match="one-shot"):
                manager._native_resume(dict(resume_from="fixture"))
            with pytest.raises(ValueError,match="one-shot"):
                manager._resume_stage_diagnostic({},tmp_path,old)
        for remaining in (0,1,2):
            assert stage_retry_decision(-signal.SIGSEGV,plan["stage_plan"],remaining,0,False)=="stop"
        # Exercise actual start->_start_prepared->_status and compact reconciliation;
        # only hardware allocation, process construction and the HTTP transport are faked.
        from test_mcp_job_control import Fake
        fake=Fake()
        fake.rows["inference"] = [service]
        def route(kind,action,payload,**_):
            payload={k:v for k,v in payload.items() if k!="device"}
            return manager.prepare(payload) if action=="preview" else manager.start(payload)
        fake._post=AsyncMock(side_effect=route)
        monkeypatch.setattr("benchmarks.b1k2026.evaluation.auto_evaluation.local_gpus",
                            lambda:[dict(index=1,used_mb=1000,total_mb=48000)])
        monkeypatch.setattr(manager,"_process_start",lambda pid:"1")
        original_popen=subprocess.Popen
        def fake_launch(argv,*args,**kwargs):
            if kwargs.get("start_new_session") is True:
                assert "--eval-spec" in argv and "--serve-spec" in argv
                return SimpleNamespace(pid=424242424,poll=lambda:None)
            assert Path(str(argv[0])).name in ("git","nvidia-smi")
            if Path(str(argv[0])).name=="nvidia-smi":
                raise FileNotFoundError("CPU-only contract")
            return original_popen(argv,*args,**kwargs)
        monkeypatch.setattr(subprocess,"Popen",fake_launch)
        async def submitted():
            receipt=await fake.preview("evaluation",req)
            return await fake.start("evaluation",req,receipt["preview_sha256"],submission_request_id="k16-contract")
        received=asyncio.run(submitted())
        assert received["status"]=="submitted" and received["native_receipt"]["stage_chunk_sha256"]==frozen
        assert manager._native_status_isolated(manager.jobs[-1],catalog=True)["stage_chunk_sha256"]==frozen
        assert json.loads((Path(plan["output"])/"evaluation.json").read_text())["stage_chunk_sha256"]==frozen
        with pytest.raises(ValueError,match="exact preview"):
            manager.start(req)
        for overrides in (dict(rollouts=0),dict(execution_steps=8),dict(stage_base_pose={}),dict(recovery_mode="native-v1"),
                          dict(gripper_te_mode="aligned-v1"),dict(engineering_only=False),dict(native_diagnostics=True),
                          dict(navigation_observation_mode=NAVIGATION_WINDOW),dict(stage_selection=None),dict(record_video=False)):
            from workbench.mcp.workbench_client import WorkbenchError
            with pytest.raises(WorkbenchError):
                _request_config("evaluation",dict(req,**overrides))
        return
    if base_pose:
        req.pop('navigation_observation_mode')
        req.update(seed=42,rollouts=1,stage_budget_steps=858,stage_base_pose=dict(forward_m=.1,left_m=0.,yaw_deg=0.),
            stage_selection=dict(stage_ids=[NAVIGATION_STAGES[1]],execution='independent',language='task',registry_sha256=registry.sha256))
        bundle['bundle']['entries']['skill_1']['source']=dict(start_action_index=780)
        plan=manager.prepare(req)['plan'];binding=plan['stage_base_pose_sha256']
        assert plan['research_denominator_eligible'] is False
        assert manager.prepare(dict(req,expected_stage_base_pose_sha256=binding))['plan']['stage_base_pose_sha256']==binding
        assert plan['evaluator']['stage_base_pose_sha256']==binding
        service['pid']=43
        with pytest.raises(ValueError,match='prepare binding changed'):
            manager.prepare(dict(req,expected_stage_base_pose_sha256=binding))
        service['pid']=42
        service['state']='loading'
        with pytest.raises(ValueError,match='actual ready'):
            manager.prepare(req)
        service['state']='ready'
        with pytest.raises(ValueError):
            manager.prepare(dict(req,navigation_observation_mode=NAVIGATION_WINDOW))
        return
    plan=manager.prepare(req)["plan"];binding=plan["navigation_observation_sha256"]
    assert plan["engineering_smoke"] is False and plan["research_denominator_eligible"] is False
    assert plan["stage_plan"]["units"][0]["budgets"]=={"skill_0":1560,"skill_1":858}
    assert [u["seed"] for u in plan["stage_plan"]["units"]]==list(range(20261223,20261228))
    assert manager.prepare(dict(req,expected_navigation_observation_sha256=binding))["plan"]["navigation_observation_sha256"]==binding
    bundle["sha256"]="b"*64
    with pytest.raises(ValueError,match="prepare binding changed"):
        manager.prepare(dict(req,expected_navigation_observation_sha256=binding))
    with pytest.raises(ValueError,match="requires.*engineering"):
        manager.prepare(dict(req,engineering_only=False))
