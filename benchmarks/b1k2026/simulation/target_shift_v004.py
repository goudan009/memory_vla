"""Typed real-render target shift on the existing B1K native benchmark worker.
One certified pregrasp state, no robot commands/physics steps after restoration.
The native policy receives only RGB counterfactuals; poses and masks are evidence.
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
from .behavior_takeover import ROOT, certificate, sha
from .single_arm_pilot import gpu_available
from benchmarks.b1k2026.diagnostics.target_shift_service import (
    MODE as POLICY_MODE, CHECKPOINT, SNAPSHOT, CERTIFICATE, OFFSETS, NAMES,
    TAG, PREFIX, sha_json, lateral, validate_bundle)
MODE="target_shift_v004"
REQUEST_KEYS={"kind","mode","gpu","snapshot_sha256","seed","port","attempt","notes"}
def validate_request(r):
    if (set(r)!=REQUEST_KEYS or r["kind"]!="b1k2026_stage_restore" or r["mode"]!=MODE
            or type(r["gpu"]) is not int or r["gpu"] not in (0,1)
            or r["snapshot_sha256"]!=SNAPSHOT or type(r["seed"]) is not int or r["seed"]!=42
            or type(r["port"]) is not int or r["port"]!=5589
            or type(r["attempt"]) is not int or r["attempt"]!=1
            or not isinstance(r["notes"],str) or not 0<len(r["notes"])<=500):
        raise ValueError("invalid v004 fixed real-render intervention request")

def service():
    with urlopen("http://127.0.0.1:8765/api/inference/jobs?device=a100&benchmark=b1k2026",timeout=90) as f:
        rows=json.load(f)["jobs"]
    matches=[x for x in rows if x.get("state")=="ready" and x.get("port")==5589]
    if len(matches)!=1: raise ValueError("exactly one ready v004 native service required")
    job=matches[0];s=job["serve_spec"]
    if (job["checkpoint_sha256"]!=CHECKPOINT or s.get("visual_grounding")!=POLICY_MODE
            or s.get("task_name")!="make_microwave_popcorn" or s.get("rtc") is not False
            or s.get("control_mode")!="temporal_ensemble" or s.get("gpu_index")!=1
            or not job.get("pid") or not job.get("start_ticks")):
        raise ValueError("v004 native service identity mismatch")
    return {k:v for k,v in job.items() if k!="log_tail"}

def prepare(manager,request):
    validate_request(request)
    for path in manager.runs.glob("*/target-shift-spec.json"):
        prior=json.loads(path.read_text())
        if prior.get("mode")==MODE and prior.get("attempt")==request["attempt"]:
            raise ValueError("v004 attempt already registered; inspect existing job, do not duplicate")
    cert=certificate(); policy=service()
    gpu,uuid=gpu_available(request["gpu"])
    from .restore_workbench import SOURCES
    from .behavior_capture import asset_identity
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    native=B1K2026EvaluationMixin._v12_config()
    files=list(dict.fromkeys(SOURCES+[
        "benchmarks/b1k2026/simulation/target_shift_v004.py",
        "benchmarks/b1k2026/diagnostics/target_shift_service.py",
        "benchmarks/b1k2026/diagnostics/visual_grounding_pair.py",
        "benchmarks/b1k2026/evaluation/target_mask_capture.py",
        "benchmarks/b1k2026/simulation/single_arm_pilot.py",
        "benchmarks/b1k2026/simulation/behavior_takeover.py",
        "benchmarks/b1k2026/simulation/behavior_capture.py"]))
    spec=dict(request,protocol=MODE,certificate=cert,policy=policy,assets=asset_identity(),
        source_sha256={p:sha(manager.root/p) for p in files},behavior_root=str(native["behavior_root"]),
        python=str(native["behavior_python"]),simulation_gpu_uuid=uuid,
        checkpoint_sha256=CHECKPOINT,official_score=False,training_steps=0)
    return dict(config=dict(request,category="engineering_test"),title="V0.0 · target shift v004",
        gpu=gpu,ready=gpu["free_mb"]>=16000,required_free_mb=16000,source_files=files,
        stages=[dict(name="Real-render target displacement",argv=["python3","-m",
        "benchmarks.b1k2026.simulation.target_shift_v004","--spec","{run}/target-shift-spec.json",
        "--output","{run}/target-shift.json"],report="target-shift.json",
        spec=spec,spec_file="target-shift-spec.json")])

def worker(spec,output):
    from workbench.jobs.benchmarks import atomic_json
    report=dict(protocol=MODE,passed=False,valid=False,official_score=False,worker_pid=os.getpid(),
                spec=spec,errors=[],forward_seeds_completed=[],control_steps=0)
    atomic_json(output,report)
    og=None; evaluator=None; masks=None; bag=None; original=None
    try:
        from benchmarks.b1k2026.evaluation.evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
        preload_cffi();preload_numba();preload_transport();configure_simulation_app(output.parent)
        import numpy as np
        import torch
        import omnigibson as og
        from omegaconf import OmegaConf
        from omnigibson.eval.evaluator import BatchedEvaluator
        from omnigibson.eval.utils.eval_utils import seed_everything
        from PIL import Image
        from .stage_scene import load_raw_scene
        from .stage_states import action_digest
        from .official_stage_store import OfficialSceneStore
        from .official_replay import pose_inventory
        from .semantic_trace import physical_observation
        from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
        from benchmarks.b1k2026.evaluation.target_mask_capture import TargetMaskCapture
        from benchmarks.b1k2026.diagnostics.visual_grounding_pair import fields,array,require_visual_only
        entry=spec["certificate"]["entry"];source=entry["source"]
        seed_everything(42)
        env,robot,identity,actions,roles=load_raw_scene(source,spec["behavior_root"],
            entry["identity"]["registry_sha256"],entry["identity"]["behavior_revision"])
        if identity!=entry["identity"] or action_digest(actions)!=source["source_action_sha256"]:
            raise ValueError("certified source changed")
        s=spec["policy"]["serve_spec"]
        cfg=dict(num_envs=1,env_wrapper={},task=dict(name="make_microwave_popcorn"),policy_name="websocket",
            model=dict(_target_="omnigibson.eval.policies.WebsocketPolicy",host=s["host"],port=s["port"],action_chunk_size=0))
        class Native(BatchedEvaluator):
            def load_env(self,env_wrapper):
                self.robot_name=robot.name;self.robot_eval_config={"camera_sensor_names":roles};return env
            def _apply_robot_eval_settings(self):return None
            def load_metrics(self,accessor):return []
        evaluator=Native(OmegaConf.create(cfg));state=evaluator.instance_eval_states[0]
        state.active=True;state.instance_id=8000
        store=OfficialSceneStore(Path(spec["certificate"]["snapshot_path"]).parent,og.sim,env,robot,identity)
        report["restore_receipt"]=store.restore(entry)
        pred=Task40Predicates(env.scene,robot,{"goal:train":dict(stage_id=source["stage_id"])})
        if not pred.precondition(dict(stage_id=source["stage_id"],goal_ref="goal:train")) or pred.goal("goal:train"):
            raise ValueError("initial certified unheld pregrasp not restored")
        physical=physical_observation(env,2012)
        if not physical["truth"]["on_bar"] or physical["truth"]["held"]:
            raise ValueError("initial bag must be unheld on bar")
        bag=pred.objects["bag"];bar=pred.objects["bar"]
        original=tuple(v.clone() for v in bag.get_position_orientation())
        axis=lateral(physical["robot_pose"]["quaternion"])
        masks=TargetMaskCapture(robot,pred,output.parent)
        conditions={}; rows={}; originals={}
        for name in NAMES:
            if name not in ("A","A_render"):
                displacement=torch.as_tensor(axis*OFFSETS[name],dtype=original[0].dtype,device=original[0].device)
                bag.set_position_orientation(position=original[0]+displacement,orientation=original[1])
            for _ in range(3):og.sim.render()
            obs,_=env.get_obs();state.obs=evaluator._preprocess_obs(obs[0],state)
            batch=evaluator._batch_obs()
            conditions[name]={k:array(v).copy() for k,v in batch.items()}
            originals[name]={k:v.detach().clone() if hasattr(v,"detach") else __import__("copy").deepcopy(v) for k,v in batch.items()}
            f=fields(conditions[name]);rid=sha_json(dict(name=name,fields=f,snapshot=SNAPSHOT))
            mask_receipt=masks.capture(dict(request_id=rid,fields=f,identity=dict(condition=name,snapshot=SNAPSHOT)))
            # Actual mask and RGB hash equality enforced by TargetMaskCapture.
            visible=sum(row["target_pixels"] for row in mask_receipt["cameras"])>0
            lo,hi=(array(v).astype(float) for v in bag.aabb)
            blo,bhi=(array(v).astype(float) for v in bar.aabb)
            support=bool(np.all(lo[:2]>=blo[:2]-1e-4) and np.all(hi[:2]<=bhi[:2]+1e-4))
            rows[name]=dict(fields=f,inventory=pose_inventory(env.scene,robot),
                robot_quaternion=physical["robot_pose"]["quaternion"],target_visible=visible,
                table_support_checked=support,bag_aabb=[lo.tolist(),hi.tolist()],
                bar_aabb=[blo.tolist(),bhi.tolist()],mask_receipt=mask_receipt,
                support_limitation="horizontal AABB footprint on same restored table; not dynamic stability")
            np.savez_compressed(output.parent/(name+"_input.npz"),**conditions[name])
            for i,k in enumerate(sorted(k for k in f if k.endswith("::rgb"))):
                im=conditions[name][k];im=im[0] if im.ndim==4 else im
                Image.fromarray(im[...,:3]).save(output.parent/("%s-camera%d.png"%(name,i)))
            if name!="A":require_visual_only(conditions["A"],conditions[name])
        receipt=dict(protocol=POLICY_MODE,snapshot_sha256=SNAPSHOT,certificate_sha256=CERTIFICATE,
            source_episode_id=8000,source_frame=2012,control_steps=0,conditions=rows,
            initial_eef_world_m={str(k):array(robot.get_eef_position(k)).tolist() for k in robot.arm_names})
        validate_bundle(conditions,receipt)
        bag.set_position_orientation(position=original[0],orientation=original[1])
        for _ in range(3):og.sim.render()
        restored=pose_inventory(env.scene,robot)
        from .official_replay import pose_errors
        if any(v>1e-5 for v in pose_errors(rows["A"]["inventory"],restored).values()):
            raise ValueError("original scene could not be restored after intervention")
        atomic_json(output.parent/"render-receipt.json",receipt)
        report["render_receipt_sha256"]=sha_json(receipt);report["capture_valid"]=True
        report["actual_offsets_m"]=OFFSETS;atomic_json(output,report)
        print("TARGET_SHIFT_CAPTURE_VALID "+report["render_receipt_sha256"],flush=True)
        # Reuse the existing native WebsocketPolicy packing boundary. No fake
        # or manually resized model image, no simulator step or robot action.
        policy=evaluator.policy
        for seed in (42,43):
            policy.reset()
            client=policy.policy
            if (client is None or client._action_chunk_size!=0 or client._allow_reconnect
                    or client._chunk_requests_supported or client._action_chunk is not None):
                raise ValueError("native unchunked non-reconnecting client required")
            packer=client._packer; used=False
            class ShiftPacker:
                def pack(self,request):
                    nonlocal used
                    if used or fields(request)!=fields(conditions["A"]):
                        raise ValueError("actual wire A differs from real rendered A")
                    used=True
                    data=dict(request)
                    data[TAG]=np.frombuffer(json.dumps(dict(seed=seed,receipt=receipt),
                        allow_nan=False).encode(),dtype=np.uint8).copy()
                    for name in NAMES[1:]:
                        for k,v in conditions[name].items():
                            if k.endswith("::rgb"):data[PREFIX+name+"__"+k]=v
                    return packer.pack(data)
                def __getattr__(self,name):return getattr(packer,name)
            client._packer=ShiftPacker()
            try: result=policy.forward(obs=originals["A"])
            finally: client._packer=packer
            if not used or tuple(result.shape)!=(1,23) or not torch.isfinite(result).all():
                raise ValueError("actual native shift response missing")
            report["forward_seeds_completed"].append(seed);atomic_json(output,report)
        report.update(passed=True,valid=True,forward_calls=10,
            remote_output=spec["policy"]["serve_spec"]["visual_grounding_output"],
            limitation="single certified training-state anchor; predicted actions only, no closed loop")
    except Exception:
        import traceback
        report["errors"].append(traceback.format_exc());print(report["errors"][-1],flush=True)
    finally:
        if bag is not None and original is not None:
            bag.set_position_orientation(position=original[0],orientation=original[1])
        if masks is not None:masks.close()
        atomic_json(output,report)
    if og is not None:og.shutdown(due_to_signal=True)
    return 0 if report["valid"] else 1

def main():
    p=argparse.ArgumentParser();p.add_argument("--spec",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--worker",action="store_true")
    a=p.parse_args();spec=json.loads(a.spec.read_text());directory=a.spec.resolve().parent
    if (directory.parent!=(ROOT/"outputs/benchmarks/web").resolve()
            or not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}",directory.name)
            or a.spec.name!="target-shift-spec.json" or a.output.resolve()!=directory/"target-shift.json"):
        raise ValueError("target shift requires existing managed job directory")
    validate_request({k:spec[k] for k in REQUEST_KEYS})
    if spec["protocol"]!=MODE or certificate()!=spec["certificate"]:
        raise ValueError("fixed certificate changed")
    for name,digest in spec["source_sha256"].items():
        if sha(ROOT/name)!=digest:raise ValueError("source changed: "+name)
    from .behavior_capture import asset_identity
    if asset_identity()!=spec["assets"]:raise ValueError("assets changed")
    current=service()
    for key in ("pid","start_ticks","checkpoint","checkpoint_sha256","port","serve_spec"):
        if current.get(key)!=spec["policy"].get(key):raise ValueError("service identity changed")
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
    argv=[spec["python"],"-u","-m","benchmarks.b1k2026.simulation.target_shift_v004",
        "--spec",str(a.spec),"--output",str(a.output),"--worker"]
    child=subprocess.Popen(argv,env=env,cwd=ROOT)
    atomic_json(directory/"target-shift-process.json",dict(pid=child.pid,start_ticks=process_start(child.pid),
        gpu=spec["gpu"],gpu_uuid=spec["simulation_gpu_uuid"],started_unix=time.time()))
    try:code=child.wait(timeout=1200)
    finally:
        if child.poll() is None:child.terminate();child.wait(timeout=30)
    return 0 if code==0 and a.output.is_file() and json.loads(a.output.read_text()).get("valid") is True else 1
if __name__=="__main__":sys.exit(main())
