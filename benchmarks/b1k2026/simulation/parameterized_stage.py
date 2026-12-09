"""Reusable Task40 stage/frame starts and physically checked target perturbations.

A frame is reached by replaying the native recorded-action prefix from an
existing certified stage boundary. It is NOT asserted to be the exact recorded
state at that frame. Inspect publishes immutable per-condition scene snapshots.
Run consumes that receipt; no code changes or new capture are needed to reuse it.
No arbitrary scene files, joint teleports, commands or policy privileged inputs.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.request import urlopen

from .behavior_takeover import ROOT, sha
from .single_arm_pilot import gpu_available, SCHEDULE
from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS

MODE="parameterized_stage_eval"
SCHEMA=1
PICK=STAGE_IDS[3]
COMMON={"kind","mode","phase","gpu","episode","stage_id","frame","offsets_cm",
        "clearance_m","seed","max_steps","notes"}
RUN={"positive_job","port","checkpoint_sha256"}
CASE_RE=re.compile(r"case-\d{2}")
JOB_RE=re.compile(r"\d{8}-\d{6}-[a-f0-9]{8}")

def read(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("required immutable artifact missing: "+str(path))
    return json.loads(path.read_text())

def validate_request(r):
    if not isinstance(r,dict) or r.get("phase") not in ("inspect","run"):
        raise ValueError("inspect or run required")
    if set(r)!=(COMMON | (RUN if r["phase"]=="run" else set())):
        raise ValueError("unexpected frame evaluation fields")
    if (r["kind"]!="b1k2026_stage_restore" or r["mode"]!=MODE
        or type(r["gpu"]) is not int or r["gpu"] not in (0,1)
        or type(r["episode"]) is not int or r["stage_id"] not in STAGE_IDS
        or (r["frame"] is not None and (type(r["frame"]) is not int or r["frame"]<0))
        or type(r["seed"]) is not int or not 0<=r["seed"]<2**32
        or type(r["max_steps"]) is not int or not 1<=r["max_steps"]<=1200
        or not isinstance(r["notes"],str) or not 0<len(r["notes"].strip())<=500):
        raise ValueError("invalid source, stage, GPU, frame or budget")
    offsets=r["offsets_cm"]
    if (not isinstance(offsets,list) or not 1<=len(offsets)<=5
        or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>10 for x in offsets)
        or len(set(offsets))!=len(offsets) or 0 not in offsets):
        raise ValueError("1-5 unique offsets in cm, including zero, within +/-10cm")
    c=r["clearance_m"]
    if type(c) not in (int,float) or not math.isfinite(c) or not 0<=c<=0.6:
        raise ValueError("clearance must be 0..0.6m")
    if r["stage_id"]!=PICK and (offsets!=[0] or c!=0):
        raise ValueError("bag perturbation/clearance checks are specific to the pickup stage")
    if any(offsets) and c<0.20:
        raise ValueError("target perturbation requires at least 20cm initial gripper-center distance")
    if r["phase"]=="run" and (not isinstance(r["positive_job"],str)
        or not JOB_RE.fullmatch(r["positive_job"]) or type(r["port"]) is not int
        or not 1024<=r["port"]<=65535 or not isinstance(r["checkpoint_sha256"],str)
        or not re.fullmatch(r"[0-9a-f]{64}",r["checkpoint_sha256"])):
        raise ValueError("run requires exact inspected job and ready checkpoint identity")
    return r

def source_certificate(project,r):
    from benchmarks.b1k2026.stages.registry import StageRegistry
    from benchmarks.b1k2026.evaluation.stage_bundle import catalog_root, selected_bundle
    from .official_stage_store import FORMAT,PROTOCOL
    registry=StageRegistry(read(catalog_root(project)/"task040.json"))
    resolved=selected_bundle(project,registry,source_episode_id=r["episode"])
    bundle=resolved["bundle"]
    if bundle["protocol"]!=PROTOCOL:
        raise ValueError("native scene JSON stage certificate required")
    matches=[(oid,row) for oid,row in resolved["certified"].items()
             if row["stage_id"]==r["stage_id"]]
    if len(matches)!=1:raise ValueError("select a physically certified stage of this episode")
    oid,row=matches[0];entry=bundle["entries"][oid];source=entry["source"]
    frame=source["start_action_index"] if r["frame"] is None else r["frame"]
    if not source["start_action_index"]<=frame<source["end_action_index_exclusive"]:
        raise ValueError("frame must be in certified stage interval [%d,%d)"%(
            source["start_action_index"],source["end_action_index_exclusive"]))
    if entry["snapshot_format"]!=FORMAT:raise ValueError("native JSON snapshot required")
    return dict(job_id=resolved["job_id"],bundle_sha256=resolved["sha256"],
        entry=entry,goal=bundle["goals"][row["goal_ref"]],frame=frame,
        snapshot_path=str(resolved["root"]/"snapshots"/(entry["state_sha256"]+".scene.json")),
        source_start=source["start_action_index"],source_end=source["end_action_index_exclusive"])

def policy_service(r):
    with urlopen("http://127.0.0.1:8765/api/inference/jobs?device=a100&benchmark=b1k2026",timeout=90) as f:
        jobs=json.load(f)["jobs"]
    rows=[j for j in jobs if j.get("port")==r["port"] and j.get("state")=="ready"]
    if len(rows)!=1:raise ValueError("one ready A100 inference service required")
    j=rows[0];s=j["serve_spec"]
    if (j.get("checkpoint_sha256")!=r["checkpoint_sha256"] or not j.get("pid")
        or not j.get("start_ticks") or s["task_name"]!="make_microwave_popcorn"
        or s.get("control_mode")!="temporal_ensemble" or s.get("rtc") is not False
        or s.get("language",{}).get("mode")!="task_description"
        or s.get("spatial_diagnostics") or s.get("visual_grounding") is not None
        or s.get("residual_diagnostic") is not None):
        raise ValueError("normal native Task40 service/checkpoint identity differs")
    if len(r["offsets_cm"])>1 and (s.get("behavior_seed")!=r["seed"] or
                                    s.get("behavior_seed_schedule")!=SCHEDULE):
        raise ValueError("paired offsets require a dedicated service with verified resettable noise seed")
    return {k:v for k,v in j.items() if k!="log_tail"}

def inspected(project,r,cert):
    root=project/"outputs/benchmarks/web"/r["positive_job"]
    if root.resolve()!=root or not root.is_dir():raise ValueError("inspect job missing")
    state=read(root/"state.json");p=root/"frame-start.json";report=read(p)
    if (state.get("status")!="complete" or report.get("protocol")!=MODE or report.get("schema")!=SCHEMA
        or report.get("phase")!="inspect" or report.get("valid") is not True
        or report.get("certificate_sha256")!=cert["bundle_sha256"]
        or report.get("frame")!=cert["frame"] or report.get("episode")!=r["episode"]
        or report.get("stage_id")!=r["stage_id"] or report.get("offsets_cm")!=r["offsets_cm"]
        or report.get("clearance_m")!=r["clearance_m"] or report.get("seed")!=r["seed"]
        or report.get("source_hashes")!=source_hashes(project)
        or len(report.get("cases",{}))!=len(r["offsets_cm"])):
        raise ValueError("completed matching inspected receipt required")
    for i,offset in enumerate(r["offsets_cm"]):
        case=report["cases"]["case-%02d"%i];entry=case["entry"]
        path=root/"initial-scenes"/(entry["state_sha256"]+".scene.json")
        if case.get("valid") is not True or case["offset_cm"]!=offset or sha(path)!=entry["state_sha256"]:
            raise ValueError("inspected case snapshot changed")
    return dict(job_id=root.name,sha256=sha(p),path=str(p))

def source_hashes(project):
    # No dependency on unrelated UI changes or on another diagnostic script.
    files=["benchmarks/b1k2026/simulation/"+x+".py" for x in
           ("parameterized_stage","stage_scene","stage_states","official_stage_store",
            "official_replay","semantic_trace","behavior_capture","environment")]
    files+=["benchmarks/b1k2026/evaluation/"+x+".py" for x in
            ("stage_bundle","task40_predicates","evaluator","target_mask_capture","behavior_diagnostics")]
    return {p:sha(project/p) for p in files}

def prepare(manager,r):
    validate_request(r)
    cert=source_certificate(manager.root,r)
    gpu,uuid=gpu_available(r["gpu"])
    from .behavior_capture import asset_identity
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    native=B1K2026EvaluationMixin._v12_config()
    preflight=inspected(manager.root,r,cert) if r["phase"]=="run" else None
    policy=policy_service(r) if r["phase"]=="run" else None
    hashes=source_hashes(manager.root)
    spec=dict(r,protocol=MODE,certificate=cert,policy=policy,
        inspection=preflight,source_sha256=hashes,assets=asset_identity(),
        snapshot_sha256=cert["entry"]["state_sha256"],
        behavior_root=str(native["behavior_root"]),python=str(native["behavior_python"]),
        simulation_gpu_uuid=uuid,official_score=False,training_steps=0)
    return dict(config=dict(r,category="research_diagnostic"),gpu=gpu,
        ready=gpu["free_mb"]>=16000,required_free_mb=16000,
        title="指定帧评估 · %s · %s"%(r["episode"],"起点检查" if preflight is None else "闭环"),
        source_files=list(hashes),stages=[dict(name="Native frame "+r["phase"],
        argv=["python3","-m","benchmarks.b1k2026.simulation.parameterized_stage",
              "--spec","{run}/frame-start-spec.json","--output","{run}/frame-start.json"],
        report="frame-start.json",spec=spec,spec_file="frame-start-spec.json")])

def worker(spec,output):
    from workbench.jobs.benchmarks import atomic_json
    from .behavior_capture import measure,array
    report=dict(protocol=MODE,schema=SCHEMA,phase=spec["phase"],passed=False,valid=False,
        episode=spec["episode"],stage_id=spec["stage_id"],frame=spec["certificate"]["frame"],
        offsets_cm=spec["offsets_cm"],clearance_m=spec["clearance_m"],seed=spec["seed"],
        certificate_sha256=spec["certificate"]["bundle_sha256"],source_hashes=spec["source_sha256"],
        source_semantics="native original action prefix from certified stage, not exact recorded-frame replay",
        official_score=False,errors=[],cases={},actual_control_actions=0)
    atomic_json(output,report)
    og=None;evaluator=None;mask_capture=None
    try:
        from benchmarks.b1k2026.evaluation.evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
        preload_cffi();preload_numba();preload_transport();configure_simulation_app(output.parent)
        import numpy as np
        import torch
        import omnigibson as og
        from PIL import Image
        from omegaconf import OmegaConf
        from omnigibson.eval.evaluator import BatchedEvaluator
        from omnigibson.eval.utils.eval_utils import seed_everything
        from omnigibson.eval.utils.obs_utils import create_video_writer
        from .stage_scene import load_raw_scene
        from .stage_states import action_digest,certify_replay_state
        from .official_stage_store import OfficialSceneStore,FORMAT
        from .official_replay import pose_inventory,pose_errors,scene_bindings
        from .semantic_trace import physical_observation
        from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
        from benchmarks.b1k2026.diagnostics.target_shift_service import lateral,sha_json
        from benchmarks.b1k2026.diagnostics.visual_grounding_pair import fields
        from benchmarks.b1k2026.evaluation.target_mask_capture import TargetMaskCapture
        seed_everything(spec["seed"])
        cert=spec["certificate"];entry=cert["entry"];source=entry["source"];frame=cert["frame"]
        env,robot,identity,actions,roles=load_raw_scene(source,spec["behavior_root"],
            entry["identity"]["registry_sha256"],entry["identity"]["behavior_revision"])
        if identity!=entry["identity"] or action_digest(actions)!=source["source_action_sha256"]:
            raise ValueError("certified source/controller changed")
        def predicates():return Task40Predicates(env.scene,robot,{"goal:frame":cert["goal"]})
        def precondition():
            return predicates().precondition(dict(stage_id=spec["stage_id"],goal_ref="goal:frame"))
        def goal():return predicates().goal("goal:frame")
        def step(action):
            _,_,terminated,truncated,_=env.step(action)
            return bool(terminated[0] or truncated[0])
        settings={k:entry["verification"][k] for k in
            ("propagation_steps","roundtrip_atol","stability_atol")}
        hold_steps=entry["verification"]["hold_steps"]
        cfg=dict(num_envs=1,env_wrapper={},task=dict(name="make_microwave_popcorn"))
        if spec["phase"]=="run":
            s=spec["policy"]["serve_spec"]
            cfg.update(policy_name="websocket",model=dict(_target_="omnigibson.eval.policies.WebsocketPolicy",
                host=s["host"],port=s["port"],action_chunk_size=0))
        class Native(BatchedEvaluator):
            def load_env(self,env_wrapper):
                self.robot_name=robot.name;self.robot_eval_config={"camera_sensor_names":roles};return env
            def _apply_robot_eval_settings(self):return None
            def load_metrics(self,accessor):return []
            def load_policy(self):
                return super().load_policy() if spec["phase"]=="run" else None
        evaluator=Native(OmegaConf.create(cfg));state=evaluator.instance_eval_states[0]
        state.active=True;state.instance_id=spec["episode"]
        def observe():
            state.active=True;state.instance_id=spec["episode"]
            obs,_=env.get_obs();state.obs=evaluator._preprocess_obs(obs[0],state)
            return evaluator._batch_obs()
        def geometry(tick=0):
            ph=physical_observation(env,frame+tick);m=measure(env,robot)
            g=m["grasp_frames"].get("right")
            if g is None:raise ValueError("right measured grasp center unavailable")
            gp=np.asarray(g["position"],float);bp=np.asarray(ph["object_poses"]["bag"]["position"],float)
            fingers=[f for a in m["physical_contacts"].values() for f in a["fingers"]]
            contact_known=bool(fingers) and all(f["known"] for f in fingers)
            any_contact=any(bool(f["pairs"]) for f in fingers) if contact_known else None
            return ph,m,gp,bp,any_contact
        def check_clear():
            ph,m,gp,bp,contact=geometry()
            dist=float(np.linalg.norm(gp-bp))
            bag=predicates().objects["bag"]
            lo,hi=[np.asarray(v.detach().cpu(),float) for v in bag.aabb]
            gaps=[]
            for arm in robot.arm_names:
                for finger in robot.finger_links[arm]:
                    pts=np.asarray(array(finger.collision_boundary_points_world),float)
                    gap=np.maximum(np.maximum(lo-pts.max(axis=0),pts.min(axis=0)-hi),0)
                    gaps.append(float(np.linalg.norm(gap)))
            gap=min(gaps)
            if (contact is not False or ph["truth"]["held"] or ph["truth"]["grasp_unknown"]
                or dist<spec["clearance_m"] or gap<.05):
                raise ValueError("initial clearance rejected: center=%.4fm, finger AABB gap=%.4fm, contact=%s"%(dist,gap,contact))
            return dict(center_distance_m=dist,finger_aabb_gap_m=gap,any_finger_contact=False,
                        bag_world_m=bp.tolist(),grasp_world_m=gp.tolist())
        def save_entry(directory,src):
            import uuid
            tmp=directory/("pending-"+uuid.uuid4().hex+".scene.json")
            og.sim.save(json_paths=[str(tmp)])
            h=sha(tmp);dest=directory/(h+".scene.json")
            if dest.exists():
                if sha(dest)!=h:raise ValueError("snapshot hash collision")
                tmp.unlink()
            else:tmp.rename(dest)
            return dict(state_ref="native-state:"+h,state_sha256=h,snapshot_format=FORMAT,
                identity=identity,source=src,bindings=scene_bindings(env.scene,env.task),
                pose_inventory=pose_inventory(env.scene,robot),truth=physical_observation(env,frame)["truth"],
                restore_verified=False)
        if spec["phase"]=="inspect":
            directory=output.parent/"initial-scenes";directory.mkdir()
            src_store=OfficialSceneStore(Path(cert["snapshot_path"]).parent,og.sim,env,robot,identity)
            src_store.restore(entry)
            for n in range(cert["source_start"],frame):
                if goal() or step(actions[n]):raise ValueError("stage completed or terminated before requested frame")
            if not precondition() or goal():raise ValueError("requested frame is outside active physical stage")
            derived_source=dict(source,start_action_index=frame)
            anchor=save_entry(directory,derived_source)
            store=OfficialSceneStore(directory,og.sim,env,robot,identity)
            # A newly derived frame is independently checked by actual native
            # remainder replay. No success claim from a scene save alone.
            anchor=certify_replay_state(store,anchor,actions=actions,start=frame,end=cert["source_end"],
                step=step,goal=goal,precondition=precondition,hold_steps=hold_steps,**settings)
            report["original_control"]=anchor["verification"]
            atomic_json(output,report)
            if not anchor["restore_verified"]:raise ValueError("derived frame failed original-action positive control")
            report["anchor_sha256"]=anchor["state_sha256"]
            if spec["clearance_m"]>0:
                mask_capture=TargetMaskCapture(robot,predicates(),output.parent)
            baseline=None
            for i,offset in enumerate(spec["offsets_cm"]):
                key="case-%02d"%i;store.restore(anchor)
                before=pose_inventory(env.scene,robot)
                ph=physical_observation(env,frame)
                axis=lateral(ph["robot_pose"]["quaternion"])
                if offset:
                    bag=predicates().objects["bag"];p,q=bag.get_position_orientation()
                    bag.set_position_orientation(position=p+torch.as_tensor(axis*offset/100,
                        dtype=p.dtype,device=p.device),orientation=q)
                # Verify actual settled geometry, not render-only teleports.
                expected=pose_inventory(env.scene,robot)
                if spec["clearance_m"]>0:
                    for _ in range(8):og.sim.step_physics()
                    for obj in env.scene.objects:obj.clear_states_cache()
                for _ in range(3):og.sim.render()
                settled=pose_inventory(env.scene,robot)
                drift=pose_errors(expected,settled)
                if (drift["max_object_position_error"]>.002 or drift["max_object_quaternion_error"]>.01
                    or drift["max_robot_joint_error"]>.005):
                    raise ValueError(key+" failed 8-physics-tick stability: "+str(drift))
                if not precondition() or goal():raise ValueError(key+" physical stage precondition failed")
                if spec["clearance_m"]>0:
                    clear=check_clear()
                    bag=predicates().objects["bag"];bar=predicates().objects["bar"]
                    lo,hi=[np.asarray(v.detach().cpu(),float) for v in bag.aabb]
                    blo,bhi=[np.asarray(v.detach().cpu(),float) for v in bar.aabb]
                    if not (np.all(lo[:2]>=blo[:2]-1e-4) and np.all(hi[:2]<=bhi[:2]+1e-4)):
                        raise ValueError(key+" bag footprint is outside support")
                else:clear=None
                batch=observe()
                wire={k:v.detach().cpu().numpy() for k,v in batch.items()}
                f=fields(wire)
                if baseline is None:baseline=(offset,f,settled)
                else:
                    old_offset,old_f,old_pose=baseline
                    # Pairing is measured after settling; reject material change
                    # of non-target geometry or initial robot pose.
                    for name,row in old_pose["objects"].items():
                        if name==predicates().objects["bag"].name:continue
                        x=settled["objects"][name]
                        if np.linalg.norm(np.asarray(x["position"])-row["position"])>.003:
                            raise ValueError(key+" non-target object moved: "+name)
                        q=np.asarray(x["quaternion"]);p=np.asarray(row["quaternion"])
                        if min(np.linalg.norm(q-p),np.linalg.norm(q+p))>.01:
                            raise ValueError(key+" non-target rotation changed: "+name)
                    if np.max(np.abs(np.asarray(settled["robot_joints"])-old_pose["robot_joints"]))>.005:
                        raise ValueError(key+" initial robot joints changed")
                    bag_name=predicates().objects["bag"].name
                    actual=np.asarray(settled["objects"][bag_name]["position"])-old_pose["objects"][bag_name]["position"]
                    if np.linalg.norm(actual-axis*(offset-old_offset)/100)>.004:
                        raise ValueError(key+" actual settled offset differs from requested offset")
                visible=None
                if mask_capture is not None:
                    rid=sha_json(dict(case=key,fields=f,frame=frame))
                    receipt=mask_capture.capture(dict(request_id=rid,fields=f,identity=dict(case=key,frame=frame)))
                    visible={v["sensor"]:v["target_pixels"] for v in receipt["cameras"]}
                    if not any(v>=20 for v in visible.values()):raise ValueError(key+" target not visible")
                # Keep native camera evidence; never inject the mask or pose.
                for j,k in enumerate(sorted(k for k in wire if k.endswith("::rgb"))):
                    im=wire[k];im=im[0] if im.ndim==4 else im
                    Image.fromarray(im[...,:3]).save(output.parent/(key+"-camera%d.png"%j))
                case_entry=save_entry(directory,derived_source)
                proof=store.probe_restore(case_entry,**settings)
                if not proof["roundtrip"]["passed"] or not proof["stability"]["passed"]:
                    raise ValueError(key+" modified snapshot did not restore stably")
                # Modified states are physically inspected, not falsely
                # certified by replaying unmodified expert commands.
                if spec["clearance_m"]>0:check_clear()
                report["cases"][key]=dict(valid=True,offset_cm=offset,entry=case_entry,
                    physical_check=clear,visible_pixels=visible,restore_proof=proof,
                    stability_drift=drift,images=[key+"-camera%d.png"%j for j in range(3)])
                atomic_json(output,report);print("FRAME_INSPECT_VALID "+key,flush=True)
            report.update(valid=True,passed=True)
        else:
            inspected_report=read(Path(spec["inspection"]["path"]))
            store=OfficialSceneStore(Path(spec["inspection"]["path"]).parent/"initial-scenes",og.sim,env,robot,identity)
            report["inspection"]=spec["inspection"]
            for i,offset in enumerate(spec["offsets_cm"]):
                key="case-%02d"%i;case=inspected_report["cases"][key]
                proof=store.probe_restore(case["entry"],**settings)
                if not proof["roundtrip"]["passed"] or not proof["stability"]["passed"] or not precondition() or goal():
                    raise ValueError(key+" inspected scene no longer valid")
                if spec["clearance_m"]>0:check_clear()
                for _ in range(3):og.sim.render()
                observe();evaluator.policy.reset()
                metadata=evaluator.policy.policy.get_server_metadata()
                if len(spec["offsets_cm"])>1 and (not isinstance(metadata,dict)
                    or metadata.get("behavior_seed")!=spec["seed"] or metadata.get("behavior_seed_schedule")!=SCHEDULE):
                    raise ValueError("actual websocket noise schedule not verified")
                report["server_metadata"]=metadata
                evaluator._set_video_writer(state,create_video_writer(
                    fpath=str(output.parent/(key+".mp4")),resolution=(448,672),rate=30))
                ph0=physical_observation(env,frame);axis=lateral(ph0["robot_pose"]["quaternion"])
                origin=np.asarray(ph0["robot_pose"]["position"],float)
                initial_bag=np.asarray(ph0["object_poses"]["bag"]["position"],float)
                trace_path=output.parent/(key+".jsonl")
                rows=[];first_contact=None;first_motion=None;first_close=None;hold=0;success=False
                with trace_path.open("x") as stream:
                    def sample(tick,command):
                        nonlocal first_contact,first_motion
                        if spec["stage_id"]==PICK:
                            ph,m,gp,bp,contact=geometry(tick)
                            moved=float(np.linalg.norm(bp-initial_bag))
                            if first_contact is None and contact is not False:first_contact=tick
                            if first_motion is None and moved>.005:first_motion=tick
                            row=dict(tick=tick,command=command,physical_state=ph,contact=contact,
                                grasp_world_m=gp.tolist(),bag_world_m=bp.tolist(),
                                lateral_m=float((gp-origin)@axis),target_lateral_m=float((bp-origin)@axis),
                                distance_m=float(np.linalg.norm(gp-bp)),bag_motion_m=moved,
                                eef_world_m=robot.get_eef_position("right").detach().cpu().tolist())
                        else:row=dict(tick=tick,command=command,physical_state=physical_observation(env,frame+tick))
                        rows.append(row);stream.write(json.dumps(row,allow_nan=False)+"\n");stream.flush()
                    sample(0,None)
                    for n in range(spec["max_steps"]):
                        a=evaluator.policy.forward(obs=evaluator._batch_obs())
                        if tuple(a.shape)==(1,23):a=a[0]
                        if tuple(a.shape)!=(23,) or not torch.isfinite(a).all():raise ValueError("finite native 23d action required")
                        command=a.detach().cpu().tolist()
                        obs,_,terminated,truncated,_=env.step(a)
                        state.obs=evaluator._preprocess_obs(obs[0],state);evaluator._write_video(state)
                        sample(n+1,command);report["actual_control_actions"]+=1
                        if first_close is None and command[22]<0:first_close=n+1
                        hold=hold+1 if goal() else 0
                        if n%10==0:print(json.dumps(dict(step=n+1,case=key)),flush=True)
                        if hold>=hold_steps:success=True;break
                        if bool(terminated[0] or truncated[0]):break
                evaluator._set_video_writer(state,None)
                cut=min([len(rows)]+[v for v in (first_contact,first_motion,first_close) if v is not None])
                clean=rows[:cut]
                summary=dict(valid=True,offset_cm=offset,steps=len(rows)-1,success=success,
                    first_contact=first_contact,first_bag_motion=first_motion,first_close=first_close,
                    clean_precontact_steps=max(0,len(clean)-1),
                    trace_sha256=sha(trace_path),video_sha256=sha(output.parent/(key+".mp4")))
                if spec["stage_id"]==PICK:
                    summary["clean_samples"]=[{k:x[k] for k in ("tick","lateral_m","target_lateral_m","distance_m")}
                        for x in clean]
                report["cases"][key]=summary;atomic_json(output,report)
            if spec["stage_id"]==PICK and len(report["cases"])>1:
                cases=list(report["cases"].values())
                common=min(c["clean_precontact_steps"] for c in cases)
                report["common_clean_steps"]=common
                # Same tick, before ANY contact, closure or target drift; no
                # comparing unrelated stopping points or success-selected times.
                if common>=1 and all(c["clean_samples"] for c in cases):
                    gains=[]
                    for t in range(1,common+1):
                        x=np.asarray([c["clean_samples"][0]["target_lateral_m"] for c in cases])
                        y=np.asarray([c["clean_samples"][t]["lateral_m"] for c in cases])
                        k,b=np.polyfit(x,y,1);gains.append(dict(tick=t,gain=float(k),intercept_m=float(b)))
                    report["matched_tick_gain"]=gains
                else:report["scientific_limitation"]="no common contact-free approach interval; do not infer spatial gain"
            report.update(passed=True,valid=True)
    except Exception:
        import traceback
        report["errors"].append(traceback.format_exc());print(report["errors"][-1],flush=True)
    finally:
        if mask_capture is not None:mask_capture.close()
        if evaluator is not None:
            try:evaluator._set_video_writer(evaluator.instance_eval_states[0],None)
            except Exception:pass
        atomic_json(output,report)
    if og is not None:og.shutdown(due_to_signal=True)
    return 0 if report["valid"] else 1

def main():
    p=argparse.ArgumentParser();p.add_argument("--spec",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--worker",action="store_true")
    a=p.parse_args();spec=read(a.spec);directory=a.spec.resolve().parent
    if (directory.parent!=(ROOT/"outputs/benchmarks/web").resolve()
        or not JOB_RE.fullmatch(directory.name) or a.spec.name!="frame-start-spec.json"
        or a.output.resolve()!=directory/"frame-start.json"):
        raise ValueError("managed frame-start job directory required")
    keys=COMMON|(RUN if spec["phase"]=="run" else set())
    r={k:spec[k] for k in keys};validate_request(r)
    if source_certificate(ROOT,r)!=spec["certificate"] or source_hashes(ROOT)!=spec["source_sha256"]:
        raise ValueError("source certificate or implementation changed")
    from .behavior_capture import asset_identity
    if asset_identity()!=spec["assets"]:raise ValueError("assets changed")
    if r["phase"]=="run":
        if inspected(ROOT,r,spec["certificate"])!=spec["inspection"]:raise ValueError("inspection changed")
        current=policy_service(r)
        for k in ("pid","start_ticks","checkpoint","checkpoint_sha256","port","serve_spec"):
            if current.get(k)!=spec["policy"].get(k):raise ValueError("policy identity changed "+k)
    if a.worker:return worker(spec,a.output)
    from .environment import prepare_isolated_isaac_apps
    from workbench.jobs.benchmarks import atomic_json,process_start
    behavior=Path(spec["behavior_root"])
    env=dict(os.environ,OMNIGIBSON_DATA_PATH="/nvme3/datasets/b1k2026-assets/data",
        OMNIGIBSON_NO_OMNI_LOGS="True",CUDA_VISIBLE_DEVICES=str(spec["gpu"]),
        NUMBA_CACHE_DIR=str(directory/"numba-cache"),MPLCONFIGDIR=str(directory/"matplotlib-cache"))
    env["PYTHONPATH"]=os.pathsep.join([str(Path(spec["python"]).parent.parent/"lib/python3.11/site-packages"),
        str(behavior/"OmniGibson"),str(behavior),str(behavior/"bddl3"),str(behavior/"joylo"),
        str(ROOT/"evaluation/V_1_2/runtime_compat"),"/nvme3/projects/GR00T/lerobot-b1k-py311/src",
        "/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages",
        "/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages",str(ROOT)])
    prepare_isolated_isaac_apps(behavior,env)
    child=subprocess.Popen([spec["python"],"-u","-m","benchmarks.b1k2026.simulation.parameterized_stage",
        "--spec",str(a.spec),"--output",str(a.output),"--worker"],env=env,cwd=ROOT)
    atomic_json(directory/"frame-start-process.json",dict(pid=child.pid,start_ticks=process_start(child.pid),
        gpu=spec["gpu"],gpu_uuid=spec["simulation_gpu_uuid"],started_unix=time.time()))
    try:code=child.wait(timeout=7200)
    finally:
        if child.poll() is None:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
    return 0 if code==0 and a.output.is_file() and read(a.output).get("valid") is True else 1

if __name__=="__main__":sys.exit(main())
