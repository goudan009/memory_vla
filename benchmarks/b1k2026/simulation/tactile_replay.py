"""Bounded native motion/tactile dataset pilot. Never modifies raw HDF5.
Positive: certified TRAIN8000 original actions. Negative: exact completed
Eng037 trace (held-out 8180, kept in validation, not training).
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .behavior_takeover import ROOT, sha
from .behavior_earlier import certificate
MODE="motion_tactile_replay"
SENSOR_COMMIT="8ca5f86ca853f675188bdb26c4eab7d3ef33a887"
NEGATIVE_REL="Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval021"
NEGATIVE_UNIT="ep8180-f780-f1209-r001-a01"
NEGATIVE_SHA="5ba9ef1ebcdd1a7c592f43acc97d41dc477743fb6efb1e0df9658f8f8cc067e4"
NAMES=tuple(f"{side}_gripper_finger_link{i}" for side in ("left","right") for i in (1,2))
SOURCE="benchmarks/b1k2026/simulation/tactile_replay.py"

def negative_source():
    root=(ROOT/NEGATIVE_REL).resolve(strict=True)
    candidates=[root/"progress"/(NEGATIVE_UNIT+".jsonl")]
    candidates.extend(p/"progress"/(NEGATIVE_UNIT+".jsonl") for p in root.glob("env*") if p.is_dir() and not p.is_symlink())
    matches=[p for p in candidates if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root)]
    if len(matches)!=1 or sha(matches[0])!=NEGATIVE_SHA:
        raise ValueError("exact Eng037 trace missing or changed")
    return dict(path=str(matches[0]),sha256=NEGATIVE_SHA,job_id="cf46d1583771",episode=8180,split="validation")

def validate_request(request):
    if set(request)!={"kind","mode","gpu","seed","max_steps"} or request["kind"]!="b1k2026_stage_restore" or request["mode"]!=MODE or type(request["gpu"]) is not int or request["gpu"] not in (0,1) or request["seed"]!=42 or request["max_steps"]!=295:
        raise ValueError("bounded certified 295-step tactile pilot required")

def prepare(manager,request):
    validate_request(request)
    from .restore_workbench import SOURCES
    from .behavior_capture import asset_identity
    from workbench.jobs.benchmarks import local_gpus
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    from benchmarks.b1k2026.evaluation.benchmark_source import pin_source,BRANCH,SENSOR
    native=B1K2026EvaluationMixin._v12_config()
    gpu=next(g for g in local_gpus() if g["index"]==request["gpu"])
    sensor,_=pin_source(manager.root,BRANCH,SENSOR_COMMIT,[SENSOR])
    files=list(dict.fromkeys(SOURCES+[SOURCE,"benchmarks/b1k2026/simulation/behavior_earlier.py","benchmarks/b1k2026/simulation/behavior_takeover.py","benchmarks/b1k2026/simulation/behavior_capture.py","benchmarks/b1k2026/evaluation/benchmark_source.py","benchmarks/b1k2026/evaluation/spatial_truth.py"]))
    spec=dict(request,certificate=certificate(),negative=negative_source(),sensor=sensor,
        source_sha256={f:sha(manager.root/f) for f in files},assets=asset_identity(),
        behavior_root=str(native["behavior_root"]),python=str(native["behavior_python"]))
    return dict(config=dict(request,category="engineering_test",notes="Task40 motion/tactile original control replay, isolated HDF5 sidecars"),
        title="Motion + tactile · TRAIN8000 / VAL8180",gpu=gpu,ready=gpu["free_mb"]>=16000,
        required_free_mb=16000,source_files=files,stages=[dict(name="Native motion-tactile collection",
        argv=["python3","-m","benchmarks.b1k2026.simulation.tactile_replay","--spec","{run}/tactile-spec.json","--output","{run}/tactile.json"],
        report="tactile.json",spec=spec,spec_file="tactile-spec.json")])

def sensor_module(spec,root):
    from benchmarks.b1k2026.evaluation.benchmark_source import _git,SENSOR
    content=_git(ROOT,"show",spec["sensor"]["commit"]+":"+SENSOR)
    if hashlib.sha256(content).hexdigest()!=spec["sensor"]["sensor_sha256"]:
        raise ValueError("pinned FlexiTac module differs")
    path=root/"pinned_flexitac.py"
    with path.open("xb") as f:f.write(content)
    module_spec=importlib.util.spec_from_file_location("motion_tactile_pinned_sensor",path)
    module=importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name]=module
    module_spec.loader.exec_module(module)
    return module

def collect_row(tick,physical,spatial,tactile,action=None,source_frame=None):
    return dict(control_tick=tick,source_frame=source_frame,physical_state=physical,
        spatial_truth=dict(spatial,flexitac=tactile),action=action)

def write_episode(path,rows,identity):
    """N actions + N+1 states. No invented targets or missing tactile zeros."""
    import h5py
    import numpy as np
    if len(rows)<2 or [r["control_tick"] for r in rows]!=list(range(len(rows))):
        raise ValueError("noncontiguous control ticks")
    actions=np.asarray([r["action"] for r in rows[1:]],dtype=np.float32)
    if actions.shape!=(len(rows)-1,23) or not np.isfinite(actions).all():
        raise ValueError("invalid applied physical action")
    q=np.asarray([r["physical_state"]["joint_positions"] for r in rows],dtype=np.float32)
    dq=np.asarray([r["physical_state"]["joint_velocities"] for r in rows],dtype=np.float32)
    if q.ndim!=2 or dq.shape!=q.shape or not np.isfinite(q).all() or not np.isfinite(dq).all():raise ValueError("invalid joint state")
    poses=[];tactile=[];masks=[];truth=[];geometry=None
    for r in rows:
        p=r["physical_state"];s=r["spatial_truth"];v=s["flexitac"]
        e=s["eef_poses"]
        eef=np.array([e[arm]["position"]+e[arm]["quaternion"] for arm in ("left","right")],dtype=np.float32)
        if eef.shape!=(2,7) or not np.isfinite(eef).all() or not np.allclose(np.linalg.norm(eef[:,3:],axis=1),1,atol=.001):raise ValueError("invalid actual EEF poses")
        if v.get("available") is not True or v.get("schema")!="b1k_flexitac_taxels_v1" or v.get("shape")!=[4,12,32]:raise ValueError("invalid tactile frame")
        channels=[v["channels"][n] for n in NAMES]
        frame=np.array([c["normalized_values"] for c in channels],dtype=np.float32)
        if frame.shape!=(4,384) or not np.isfinite(frame).all() or np.any(frame<0) or np.any(frame>1):raise ValueError("invalid normalized taxels")
        g=[c["geometry"] for c in channels]
        if geometry is None:geometry=g
        if g!=geometry:raise ValueError("sensor geometry changed within episode")
        mask=np.array([np.unpackbits(np.frombuffer(bytes.fromhex(x["support_mask_hex"]),dtype=np.uint8),bitorder="little") for x in g],dtype=bool)
        if mask.shape!=(4,384) or np.any(frame[~mask]!=0):raise ValueError("invalid taxel support")
        poses.append(eef);tactile.append(frame.reshape(4,12,32));masks.append(mask.reshape(4,12,32))
        truth.append(json.dumps(dict(object_poses=p.get("object_poses"),truth=p.get("truth"),grasp_by_arm=p.get("grasp_by_arm"),
            physical_contacts=[c.get("physx_contact") for c in channels],interaction=s.get("task40_interaction")),allow_nan=False))
    tactile=np.asarray(tactile,dtype=np.float32);masks=np.asarray(masks,dtype=bool)
    indices=np.array([r.get("source_frame") if r.get("source_frame") is not None else -1 for r in rows],dtype=np.int64)
    with h5py.File(path,"x") as f:
        f.attrs["identity_json"]=json.dumps(identity,sort_keys=True,allow_nan=False)
        f.attrs["geometry_json"]=json.dumps(geometry,allow_nan=False)
        f.attrs["arm_order"]="left,right"
        f.attrs["channel_order_json"]=json.dumps(NAMES)
        f.attrs["time_convention"]="action[t] advances state[t] to state[t+1]; observed actual EEF, no fabricated target pose"
        f.attrs["control_hz"]=30
        for k,val in {"control_tick":np.arange(len(rows)),"source_frame":indices,"joint_position":q,"joint_velocity":dq,"eef_pose_world":np.asarray(poses),"tactile_normalized":tactile,"tactile_supported":masks}.items():
            f.create_dataset("state/"+k,data=val,compression="gzip",shuffle=True)
        f.create_dataset("action/physical23",data=actions,compression="gzip",shuffle=True)
        f.create_dataset("supervision/physics_truth_json",data=truth,dtype=h5py.string_dtype("utf-8"))
    return dict(path=path.name,sha256=sha(path),states=len(rows),actions=len(actions),
        positive_frames=(tactile>0).any(axis=(2,3)).sum(axis=0).tolist(),supported_taxels=masks[0].sum(axis=(1,2)).tolist(),split=identity["split"],source_episode_id=identity["episode"])

def export_failure(spec,root):
    src=negative_source()
    if src!=spec["negative"]:raise ValueError("negative source changed")
    rows=[]
    with open(src["path"],encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if r.get("event") not in ("restored","step"):continue
            rows.append(collect_row(r["control_tick"],r["physical_state"],r["spatial_truth"],r["spatial_truth"]["flexitac"],r.get("action")))
    if len(rows)!=401:raise ValueError("expected 401 finalized Eng037 states")
    return write_episode(root/"validation-8180-eng037.hdf5",rows,dict(src,episode=8180,source="failed_policy_rollout",terminal_success=False,frame_labels="unlabeled; failure not a per-frame state"))

def worker(spec,output):
    from workbench.jobs.benchmarks import atomic_json
    report=dict(passed=False,normal=None,failure=None,errors=[])
    atomic_json(output,report)
    og=None
    try:
        report["failure"]=export_failure(spec,output.parent)
        atomic_json(output,report)
        from benchmarks.b1k2026.evaluation.evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
        preload_cffi();preload_numba();preload_transport();configure_simulation_app(output.parent)
        import omnigibson as og
        from omnigibson.eval.utils.eval_utils import seed_everything
        from .stage_scene import load_raw_scene
        from .stage_states import action_digest
        from .official_stage_store import OfficialSceneStore
        from .semantic_trace import physical_observation
        from benchmarks.b1k2026.evaluation.spatial_truth import robot_spatial
        from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
        sensor=sensor_module(spec,output.parent)
        cert=spec["certificate"];entry=cert["entry"];source=entry["source"]
        seed_everything(42)
        env,robot,identity,actions,_=load_raw_scene(source,spec["behavior_root"],entry["identity"]["registry_sha256"],entry["identity"]["behavior_revision"])
        if identity!=entry["identity"] or action_digest(actions)!=source["source_action_sha256"]:raise ValueError("original action/scene identity changed")
        if abs(og.sim.get_sim_step_dt()-1/30)>1e-9 or abs(og.sim.get_physics_dt()-1/120)>1e-9:raise ValueError("native dt changed")
        store=OfficialSceneStore(Path(cert["snapshot_path"]).parent,og.sim,env,robot,identity)
        report["restore"]=store.restore(entry)
        predicates=Task40Predicates(env.scene,robot,{"goal:train":dict(stage_id=source["stage_id"])})
        if not predicates.precondition(dict(stage_id=source["stage_id"],goal_ref="goal:train")) or predicates.goal("goal:train"):raise ValueError("initial grasp precondition failed")
        for _ in range(3):og.sim.render()
        rows=[];hold=0
        def sample(tick,action=None):
            p=physical_observation(env,1740+tick)
            s=robot_spatial(robot)
            v=sensor.sample_robot(robot)
            if not v.get("available"):raise ValueError("tactile unavailable: "+str(v.get("reason")))
            rows.append(collect_row(tick,p,s,v,action,1740+tick))
        sample(0)
        for tick,action in enumerate(actions[1740:2035],1):
            _,_,terminated,truncated,_=env.step(action)
            sample(tick,action.detach().cpu().tolist())
            hold=hold+1 if predicates.goal("goal:train") else 0
            if tick%20==0:
                print("TACTILE_REPLAY_PROGRESS "+json.dumps(dict(tick=tick,total=295)),flush=True)
                report["control_steps"]=tick;atomic_json(output,report)
            if hold>=3 or bool(terminated[0] or truncated[0]):break
        report["normal"]=write_episode(output.parent/"train-8000-original.hdf5",rows,dict(episode=8000,split="train",source="native_original_action_replay",raw_path=source["raw_path"],raw_sha256=source["raw_sha256"],action_sha256=source["source_action_sha256"],source_start=1740,sensor=spec["sensor"],terminal_success=hold>=3,joint_names=list(robot.dof_names_ordered)))
        report["passed"]=hold>=3 and any(report["normal"]["positive_frames"])
    except Exception:
        import traceback
        report["errors"].append(traceback.format_exc());print(report["errors"][-1],flush=True)
    finally:
        atomic_json(output,report)
        if og is not None:og.shutdown(due_to_signal=True)
    return 0 if report["passed"] else 1

def main():
    p=argparse.ArgumentParser();p.add_argument("--spec",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--worker",action="store_true");a=p.parse_args()
    spec=json.loads(a.spec.read_text())
    validate_request({k:spec[k] for k in ("kind","mode","gpu","seed","max_steps")})
    from .behavior_capture import asset_identity
    if certificate()!=spec["certificate"] or negative_source()!=spec["negative"] or asset_identity()!=spec["assets"]:raise ValueError("source identity changed")
    for f,digest in spec["source_sha256"].items():
        if sha(ROOT/f)!=digest:raise ValueError("source changed: "+f)
    if a.worker:return worker(spec,a.output)
    from .environment import prepare_isolated_isaac_apps
    behavior=Path(spec["behavior_root"])
    env=dict(os.environ,OMNIGIBSON_DATA_PATH="/nvme3/datasets/b1k2026-assets/data",OMNIGIBSON_NO_OMNI_LOGS="True",CUDA_VISIBLE_DEVICES=str(spec["gpu"]))
    env["PYTHONPATH"]=os.pathsep.join([str(Path(spec["python"]).parent.parent/"lib/python3.11/site-packages"),str(behavior/"OmniGibson"),str(behavior),str(behavior/"bddl3"),str(behavior/"joylo"),str(ROOT/"evaluation/V_1_2/runtime_compat"),"/nvme3/projects/GR00T/lerobot-b1k-py311/src","/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages","/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages",str(ROOT)])
    prepare_isolated_isaac_apps(behavior,env)
    result=subprocess.run([spec["python"],"-u","-m","benchmarks.b1k2026.simulation.tactile_replay","--spec",str(a.spec),"--output",str(a.output),"--worker"],env=env,cwd=ROOT,timeout=1800)
    return 0 if result.returncode==0 and a.output.is_file() and json.loads(a.output.read_text()).get("passed") is True else 1

if __name__=="__main__":sys.exit(main())
