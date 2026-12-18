"""Native V0.4 single-GPU training-only auxiliary loss adapter."""
import json
import math
import os
from pathlib import Path
import torch
from .v02_fk_runtime import qnext_statistics
from .r1pro_fk_action_decode import R1ProFKActionDecoder
from .whole_body_fk_loss import WholeBodyFK, fk_position_loss
from .kinematic_geometry_inputs import load_reference
from .v04_velocity_margin import AugmentedR1Pro
from .v04_lookahead import (lookahead_loss,gradient_calibration_terms,
                            calibrated_velocity_weight,HORIZON,LOOKAHEAD)

ENV="MEMORYVLA_V04_LOOKAHEAD_SPEC"
_RUNTIME=None

def initialize(spec_path,device):
    s=json.loads(Path(spec_path).read_text())
    expected={"geometry_reference","job_dir","fk_weight","target_ratio",
              "calibration_batches","velocity_tolerance","baseline_checkpoint_sha256",
              "data_manifest_sha256"}
    if set(s) not in (expected,expected|{"base_task_scale"}):
        raise ValueError("invalid V0.4 runtime spec")
    if "base_task_scale" in s and not (math.isfinite(s["base_task_scale"]) and .05<=s["base_task_scale"]<=1.):
        raise ValueError("invalid V0.4 task-base scale")
    if not (math.isfinite(s["fk_weight"]) and s["fk_weight"]>0
            and 0<s["target_ratio"]<1 and s["calibration_batches"]>=8
            and s["velocity_tolerance"]>=0):
        raise ValueError("invalid V0.4 calibration contract")
    geometry=load_reference(s["geometry_reference"])
    urdf=Path(geometry.spec["urdf"]["path"])
    if not urdf.is_absolute():urdf=geometry.path.parent/urdf
    fk=WholeBodyFK(geometry,tcp_links=("left_gripper_link","right_gripper_link"),
                   tcp_offsets=[[0,0,-.06],[0,0,-.06]],dt=1/30,
                   velocity_frame="body").to(device)
    robot=AugmentedR1Pro(urdf).to(device)
    decoder=R1ProFKActionDecoder(qnext_statistics()).to(device)
    job=Path(s["job_dir"]).resolve(strict=True)
    receipt_file=job/"v04_lookahead_calibration.json"
    weight=None
    if receipt_file.is_file():
        receipt=json.loads(receipt_file.read_text())
        if receipt.get("spec")!=s:raise ValueError("V0.4 calibration identity differs on resume")
        weight=float(receipt["velocity_weight"])
        if not math.isfinite(weight) or weight<=0:raise ValueError("invalid persisted velocity coefficient")
    return dict(spec=s,fk=fk,robot=robot,decoder=decoder,job=job,
                receipt_file=receipt_file,weight=weight,count=0,totals=None,calibration_count=0)

def training_loss(native_loss,prediction,noisy,clean,t,action_mask,action_input):
    global _RUNTIME
    if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size()!=1:
        raise ValueError("V0.4 first recipe is single GPU")
    if _RUNTIME is None:_RUNTIME=initialize(os.environ[ENV],prediction.device)
    r=_RUNTIME;s=r["spec"]
    raw,valid=action_input.get("v02_fk_raw"),action_input.get("v02_fk_valid")
    future,fvalid=action_input.get("v04_raw_future"),action_input.get("v04_future_valid")
    if any(x is None for x in (raw,valid,future,fvalid)):
        raise ValueError("V0.4 actual native batch lacks physical supervision")
    if prediction.ndim!=3 or prediction.shape[1]<16 or prediction.shape[2]<23 or valid.shape!=(prediction.shape[0],16):
        raise ValueError("V0.4 native action dimensions changed")
    if action_mask[:,16:].bool().any() or action_mask[...,23:].bool().any():
        raise ValueError("V0.4 effective native action mask changed")
    p=prediction[:,:16,:23];n=noisy[:,:16,:23];c=clean[:,:16,:23];m=action_mask[:,:16,:23]
    fk=fk_position_loss(fk=r["fk"],prediction=p,noisy=n,clean=c,tau_data=t,
        action_mask=m,raw_state=raw,step_valid=valid,decode_physical=lambda a:r["decoder"](a,raw),
        horizon=HORIZON,reference_m=1.)
    base=native_loss+s["fk_weight"]*fk
    vel,details=lookahead_loss(robot=r["robot"],decoder=r["decoder"],prediction=p,noisy=n,
        tau_data=t,action_mask=m,raw_state=raw,step_valid=valid,
        raw_future=future,future_valid=fvalid,horizon=HORIZON,lookahead=LOOKAHEAD,
        velocity_tolerance=s["velocity_tolerance"],base_task_scale=s.get("base_task_scale"))
    if r["weight"] is None:
        if details["eligible"]==0:raise RuntimeError("no valid future labels in calibration microbatch")
        terms=gradient_calibration_terms(base,vel,prediction)
        r["totals"]=terms if r["totals"] is None else r["totals"]+terms
        r["calibration_count"]+=1
        if r["calibration_count"]>=s["calibration_batches"]:
            r["weight"]=calibrated_velocity_weight(r["totals"],s["target_ratio"])
            receipt=dict(spec=s,velocity_weight=r["weight"],
                base_output_grad_norm=float(r["totals"][0].sqrt()),
                velocity_output_grad_norm=float(r["totals"][1].sqrt()),
                calibration_batches=r["calibration_count"])
            tmp=r["receipt_file"].with_suffix(".tmp")
            tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False));tmp.replace(r["receipt_file"])
        # Reuse fixed FK during the initial calibration microbatches.
        total=base
    else:
        total=base+r["weight"]*vel
    if not torch.isfinite(total).all():raise RuntimeError("nonfinite V0.4 loss")
    r["count"]+=1
    if r["count"]<=12 or r["count"]%100==0:
        row=dict(microbatch=r["count"],fm=float(native_loss.detach()),fk=float(fk.detach()),
            vel=float(vel.detach()),total=float(total.detach()),fk_weight=s["fk_weight"],
            velocity_weight=r["weight"],eligible=details["eligible"],batch=details["batch"],
            Cact_mean=float(details["Cact"].mean()) if details["eligible"] else None,
            C_mean=float(details["C"].detach().mean()) if details["eligible"] else None,
            position_overrun_count=int((details["position_overrun"]>0).sum()) if details["eligible"] else None,
            velocity_tolerance=s["velocity_tolerance"])
        if "base_task_scale" in s:
            a=details.get("base_alpha")
            row.update(base_task_scale=s["base_task_scale"],
                       base_alpha_mean=float(a.mean()) if a is not None else None,
                       base_alpha_min=float(a.min()) if a is not None else None,
                       base_alpha_max=float(a.max()) if a is not None else None)
        with (r["job"]/"v04_lookahead_rank0.jsonl").open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    return total
