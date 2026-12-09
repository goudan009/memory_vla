"""Physical target-follow diagnostic: bounded, native, no training.
One certified initial state, separate restored episodes for A/B-/B+.
No command modification, no mask or pose given to the policy.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.request import urlopen
from .behavior_takeover import ROOT, SNAP_SHA, certificate, sha
from .single_arm_pilot import gpu_available, SCHEDULE
from benchmarks.b1k2026.diagnostics.target_shift_service import CHECKPOINT, lateral

MODE="grasp_follow_v007"
OFFSETS={"A":0.0,"B_minus":-0.05,"B_plus":0.05}
KEYS={"kind","mode","gpu","snapshot_sha256","seed","port","attempt","notes","max_steps"}

def validate_request(r):
    if (set(r)!=KEYS or r["kind"]!="b1k2026_stage_restore" or r["mode"]!=MODE
        or type(r["gpu"]) is not int or r["gpu"] not in (0,1)
        or r["snapshot_sha256"]!=SNAP_SHA or type(r["seed"]) is not int or r["seed"]!=42
        or r["port"]!=5591 or type(r["attempt"]) is not int or r["attempt"] not in (1,2) or r["max_steps"]!=90
        or not isinstance(r["notes"],str) or not 0<len(r["notes"])<=500):
        raise ValueError("registered v007 scope only")

def service():
    with urlopen("http://127.0.0.1:8765/api/inference/jobs?device=a100&benchmark=b1k2026",timeout=90) as f:
        jobs=json.load(f)["jobs"]
    rows=[j for j in jobs if j["port"]==5591 and j["state"]=="ready"]
    if len(rows)!=1:raise ValueError("one ready native A100 port5591 service required")
    j=rows[0];s=j["serve_spec"]
    if (j["checkpoint_sha256"]!=CHECKPOINT or s.get("behavior_seed")!=42
        or s.get("behavior_seed_schedule")!=SCHEDULE or s["gpu_index"] not in (0,1)
        or s["task_name"]!="make_microwave_popcorn" or s["control_mode"]!="temporal_ensemble"
        or s["rtc"] is not False or not j.get("pid") or not j.get("start_ticks")
        or s.get("spatial_diagnostics") or s.get("visual_grounding") is not None):
        raise ValueError("v007 policy identity differs")
    return {k:v for k,v in j.items() if k!="log_tail"}

def prepare(manager,request):
    validate_request(request)
    prior=[]
    for p in manager.runs.glob("*/grasp-follow-spec.json"):
        old=json.loads(p.read_text())
        if old.get("mode")!=MODE:continue
        if old.get("attempt")==request["attempt"]:raise ValueError("attempt already registered")
        prior.append(p)
    if request["attempt"]==2:
        if len(prior)!=1:raise ValueError("one prior failed attempt required")
        state=json.loads((prior[0].parent/"state.json").read_text())
        report=json.loads((prior[0].parent/"grasp-follow.json").read_text())
        if state.get("status")!="failed" or report.get("actual_control_actions")!=0 or report.get("conditions") or report.get("valid") is not False:
            raise ValueError("retry only after zero-control failed attempt")
    elif prior:raise ValueError("v007 already registered")
    cert=certificate();policy=service()
    gpu,uuid=gpu_available(request["gpu"])
    from .restore_workbench import SOURCES
    from .behavior_capture import asset_identity
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    native=B1K2026EvaluationMixin._v12_config()
    files=list(dict.fromkeys(SOURCES+["benchmarks/b1k2026/simulation/grasp_follow_v007.py",
        "benchmarks/b1k2026/simulation/single_arm_pilot.py","benchmarks/b1k2026/simulation/behavior_takeover.py",
        "benchmarks/b1k2026/simulation/behavior_capture.py",
        "benchmarks/b1k2026/diagnostics/target_shift_service.py"]))
    spec=dict(request,protocol=MODE,certificate=cert,policy=policy,assets=asset_identity(),
        source_sha256={p:sha(manager.root/p) for p in files},behavior_root=str(native["behavior_root"]),
        python=str(native["behavior_python"]),simulation_gpu_uuid=uuid,checkpoint_sha256=CHECKPOINT,
        official_score=False,training_steps=0)
    return dict(config=dict(request,category="research_diagnostic"),title="V0.0 · grasp target follow v007",
        gpu=gpu,ready=gpu["free_mb"]>=16000,required_free_mb=16000,source_files=files,
        stages=[dict(name="Three real target positions: closed-loop grasp follow",
            argv=["python3","-m","benchmarks.b1k2026.simulation.grasp_follow_v007",
                "--spec","{run}/grasp-follow-spec.json","--output","{run}/grasp-follow.json"],
            report="grasp-follow.json",spec=spec,spec_file="grasp-follow-spec.json")])

def worker(spec,output):
    from workbench.jobs.benchmarks import atomic_json
    report=dict(protocol=MODE,passed=False,valid=False,official_score=False,
                checkpoint_sha256=CHECKPOINT,source_job="20261209-114440-ab3c6655",
                spec=spec,errors=[],conditions={},actual_control_actions=0)
    atomic_json(output,report)
    og=None;evaluator=None
    try:
        from benchmarks.b1k2026.evaluation.evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
        preload_cffi();preload_numba();preload_transport();configure_simulation_app(output.parent)
        import numpy as np
        import torch
        import omnigibson as og
        from omegaconf import OmegaConf
        from omnigibson.eval.evaluator import BatchedEvaluator
        from omnigibson.eval.utils.eval_utils import seed_everything
        from omnigibson.eval.utils.obs_utils import create_video_writer
        from .stage_scene import load_raw_scene
        from .stage_states import action_digest
        from .official_stage_store import OfficialSceneStore
        from .semantic_trace import physical_observation
        from .official_replay import pose_inventory
        from .behavior_capture import measure
        from .behavior_takeover import policy_observation
        from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
        entry=spec["certificate"]["entry"];source=entry["source"]
        seed_everything(42)
        env,robot,identity,actions,roles=load_raw_scene(source,spec["behavior_root"],entry["identity"]["registry_sha256"],entry["identity"]["behavior_revision"])
        if identity!=entry["identity"] or action_digest(actions)!=source["source_action_sha256"]:
            raise ValueError("certified source changed")
        s=spec["policy"]["serve_spec"]
        cfg=dict(num_envs=1,env_wrapper={},task=dict(name="make_microwave_popcorn"),
            policy_name="websocket",model=dict(_target_="omnigibson.eval.policies.WebsocketPolicy",
                host=s["host"],port=s["port"],action_chunk_size=0))
        class Native(BatchedEvaluator):
            def load_env(self,env_wrapper):
                self.robot_name=robot.name;self.robot_eval_config={"camera_sensor_names":roles};return env
            def _apply_robot_eval_settings(self):return None
            def load_metrics(self,accessor):return []
        evaluator=Native(OmegaConf.create(cfg));state=evaluator.instance_eval_states[0]
        state.active=True;state.instance_id=8000
        store=OfficialSceneStore(Path(spec["certificate"]["snapshot_path"]).parent,og.sim,env,robot,identity)
        reference=None
        for name,offset in OFFSETS.items():
            restored=store.restore(entry)
            state.active=True;state.instance_id=8000
            pred=Task40Predicates(env.scene,robot,{"goal:train":dict(stage_id=source["stage_id"])})
            if not pred.precondition(dict(stage_id=source["stage_id"],goal_ref="goal:train")) or pred.goal("goal:train"):
                raise ValueError("initial certified pregrasp invalid")
            before=physical_observation(env,2012)
            axis=lateral(before["robot_pose"]["quaternion"])
            origin=np.asarray(before["robot_pose"]["position"],dtype=float)
            old=pose_inventory(env.scene,robot)
            bag=pred.objects["bag"];bar=pred.objects["bar"]
            p,q=bag.get_position_orientation()
            if offset:
                bag.set_position_orientation(position=p+torch.as_tensor(axis*offset,device=p.device,dtype=p.dtype),orientation=q)
            for _ in range(3):og.sim.render()
            after=pose_inventory(env.scene,robot)
            if old["robot_joints"]!=after["robot_joints"] or set(old["objects"])!=set(after["objects"]):
                raise ValueError("initial robot or topology changed")
            for k,row in old["objects"].items():
                a=after["objects"][k];delta=np.asarray(a["position"])-row["position"]
                if np.linalg.norm(delta-(axis*offset if k=="popcorn_bag_73" else 0))>1e-5:
                    raise ValueError("unexpected displacement "+k)
                x=np.asarray(a["quaternion"]);y=np.asarray(row["quaternion"])
                if min(np.linalg.norm(x-y),np.linalg.norm(x+y))>1e-5:raise ValueError("rotation changed "+k)
            lo,hi=[v.detach().cpu().numpy() for v in bag.aabb]
            blo,bhi=[v.detach().cpu().numpy() for v in bar.aabb]
            if not (np.all(lo[:2]>=blo[:2]-1e-4) and np.all(hi[:2]<=bhi[:2]+1e-4)):
                raise ValueError("target outside table support footprint")
            initial=physical_observation(env,2012);initial_bag=np.asarray(initial["object_poses"]["bag"]["position"])
            if initial["truth"]["held"] or initial["truth"]["grasp_unknown"]:
                raise ValueError("unexpected initial grasp")
            obs,_=env.get_obs();state.obs=evaluator._preprocess_obs(obs[0],state)
            batch=evaluator._batch_obs()
            np.savez_compressed(output.parent/(name+"-initial.npz"),**{k:v.detach().cpu().numpy() for k,v in batch.items()})
            signature=policy_observation(batch)
            if reference is None:reference=signature
            evaluator.policy.reset()
            metadata=evaluator.policy.policy.get_server_metadata()
            if not isinstance(metadata,dict) or metadata.get("behavior_seed")!=42 or metadata.get("behavior_seed_schedule")!=SCHEDULE:
                raise ValueError("native paired noise schedule missing after websocket reset: "+repr(metadata))
            report["server_metadata"]=metadata
            evaluator._set_video_writer(state,create_video_writer(fpath=str(output.parent/(name+".mp4")),resolution=(448,672),rate=30))
            rows=[];hold=0;first_held=None;first_close=None;success=False
            trace_path=output.parent/(name+".jsonl")
            with trace_path.open("x") as trace:
                def sample(tick,command):
                    ph=physical_observation(env,2012+tick);m=measure(env,robot)
                    g=m["grasp_frames"].get("right")
                    if g is None:raise ValueError("actual measured right gripper frame unavailable")
                    gp=np.asarray(g["position"],dtype=float)
                    bp=np.asarray(ph["object_poses"]["bag"]["position"],dtype=float)
                    row=dict(tick=tick,command=command,physical_state=ph,grasp_frame=g,
                        grasp_lateral_m=float((gp-origin)@axis),target_lateral_m=float((bp-origin)@axis),
                        signed_lateral_error_m=float((gp-bp)@axis),distance_m=float(np.linalg.norm(gp-bp)),
                        eef_world_m=robot.get_eef_position("right").detach().cpu().tolist(),
                        contacts=m["physical_contacts"].get("right"))
                    trace.write(json.dumps(row,allow_nan=False)+"\n");trace.flush()
                    rows.append(row)
                    return ph
                sample(0,None)
                for n in range(spec["max_steps"]):
                    proposed=evaluator.policy.forward(obs=evaluator._batch_obs())
                    if proposed.ndim==2 and tuple(proposed.shape)==(1,23):proposed=proposed[0]
                    if tuple(proposed.shape)!=(23,) or not torch.isfinite(proposed).all():
                        raise ValueError("native finite 23d action required")
                    command=proposed.detach().cpu().tolist()
                    obs,_,terminated,truncated,_=env.step(proposed)
                    state.obs=evaluator._preprocess_obs(obs[0],state);evaluator._write_video(state)
                    ph=sample(n+1,command);report["actual_control_actions"]+=1
                    if first_close is None and command[22]<0:first_close=n+1
                    if first_held is None and ph["truth"]["held"]:first_held=n+1
                    goal=pred.goal("goal:train");hold=hold+1 if goal else 0
                    if n%10==0:print("V007 "+name+" tick "+str(n+1),flush=True)
                    if hold>=3:success=True;break
                    if bool(terminated[0] or truncated[0]):break
            evaluator._set_video_writer(state,None)
            eligible=[x for x in rows[1:] if first_held is None or x["tick"]<=first_held]
            if not eligible:raise ValueError("no physical rollout")
            closest=min(eligible,key=lambda x:x["distance_m"])
            def metrics(x):
                return {k:x[k] for k in ("tick","grasp_lateral_m","target_lateral_m","signed_lateral_error_m","distance_m")}
            report["conditions"][name]=dict(offset_m=offset,initial_bag_world_m=initial_bag.tolist(),
                base_origin_world_m=origin.tolist(),lateral_axis_world=axis.tolist(),restore_receipt=restored,
                initial_observation=signature,initial=metrics(rows[0]),closest=metrics(closest),
                first_close=metrics(rows[first_close]) if first_close is not None else None,
                first_held=metrics(rows[first_held]) if first_held is not None else None,
                final=metrics(rows[-1]),success=success,steps=len(rows)-1,trace_sha256=sha(trace_path),
                video_sha256=sha(output.parent/(name+".mp4")))
            atomic_json(output,report)
        for point in ("closest","first_close","final"):
            x=[report["conditions"][n][point] for n in OFFSETS]
            if any(v is None for v in x):continue
            # Use the same initial base frame. Prefer first-close/closest over
            # final when a successful grasp has already moved the bag.
            y=np.array([v["grasp_lateral_m"] for v in x]);target=np.array([report["conditions"][n]["initial"]["target_lateral_m"] for n in OFFSETS])
            k,b=np.polyfit(target,y,1)
            report.setdefault("fit",{})[point]=dict(gain=float(k),intercept_m=float(b),
                signed_error_at_point_m=[v["signed_lateral_error_m"] for v in x],
                displacement_span_m=float(y[2]-y[1]))
        report.update(passed=True,valid=True)
    except Exception:
        import traceback
        report["errors"].append(traceback.format_exc());print(report["errors"][-1],flush=True)
    finally:
        if evaluator is not None:
            try:evaluator._set_video_writer(evaluator.instance_eval_states[0],None)
            except Exception:pass
        atomic_json(output,report)
    if og is not None:og.shutdown(due_to_signal=True)
    return 0 if report["valid"] else 1

def main():
    p=argparse.ArgumentParser();p.add_argument("--spec",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--worker",action="store_true");a=p.parse_args()
    spec=json.loads(a.spec.read_text());directory=a.spec.resolve().parent
    if (directory.parent!=(ROOT/"outputs/benchmarks/web").resolve()
        or not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}",directory.name)
        or a.spec.name!="grasp-follow-spec.json" or a.output.resolve()!=directory/"grasp-follow.json"):
        raise ValueError("managed v007 run directory required")
    validate_request({k:spec[k] for k in KEYS})
    if spec["protocol"]!=MODE or certificate()!=spec["certificate"]:
        raise ValueError("certificate/protocol changed")
    for name,h in spec["source_sha256"].items():
        if sha(ROOT/name)!=h:raise ValueError("execution source changed "+name)
    from .behavior_capture import asset_identity
    if asset_identity()!=spec["assets"]:raise ValueError("assets changed")
    current=service()
    for k in ("pid","start_ticks","checkpoint","checkpoint_sha256","port","serve_spec"):
        if current.get(k)!=spec["policy"].get(k):raise ValueError("policy changed "+k)
    if a.worker:return worker(spec,a.output)
    from .environment import prepare_isolated_isaac_apps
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
    child=subprocess.Popen([spec["python"],"-u","-m","benchmarks.b1k2026.simulation.grasp_follow_v007",
        "--spec",str(a.spec),"--output",str(a.output),"--worker"],env=env,cwd=ROOT)
    from workbench.jobs.benchmarks import atomic_json,process_start
    atomic_json(directory/"grasp-follow-process.json",dict(pid=child.pid,start_ticks=process_start(child.pid),
        gpu=spec["gpu"],gpu_uuid=spec["simulation_gpu_uuid"],started_unix=time.time()))
    try:code=child.wait(timeout=2400)
    finally:
        if child.poll() is None:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
    return 0 if code==0 and a.output.is_file() and json.loads(a.output.read_text()).get("valid") is True else 1

if __name__=="__main__":sys.exit(main())
