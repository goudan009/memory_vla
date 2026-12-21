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
    if "hinge" in s and s["hinge"] is not True:
        raise ValueError("invalid hinge switch")
    if set(s) not in (expected,expected|{"base_task_scale"},expected|{"hinge"}):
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

def hinge_summary(costs, gradients):
    rho = torch.cat(costs).detach().float().cpu()
    norms = torch.stack(gradients).detach().double().cpu().sqrt()
    if not torch.isfinite(rho).all() or not torch.isfinite(norms).all():
        raise RuntimeError("nonfinite hinge calibration")
    active = rho > 1
    base, velocity = norms.norm(dim=0).tolist()
    ratio = velocity/base if base > 0 else 0.
    supported = int((norms[:,1] > 0).sum())
    # Avoid amplifying a single exceptional batch or a numerical residue.
    ok = supported >= 2 and float(active.float().mean()) >= .01 and ratio >= 1e-6
    return dict(eligible=rho.numel(), active=int(active.sum()),
                active_fraction=float(active.float().mean()),
                rho_p50_p90_p99=torch.quantile(rho,torch.tensor([.50,.90,.99])).tolist(),
                output_norms_base_velocity=norms.tolist(),nonzero_batches=supported,
                unweighted_grad_ratio=ratio,passed=ok)


def calibrate_before_update(trainer, model, seed):
    """Read eight training microbatches without an optimizer step or cursor drift."""
    import random
    import numpy as np
    global _RUNTIME
    dataset=trainer.train_dataset
    if dataset.cursor["samples"] or _RUNTIME is not None:
        raise RuntimeError("hinge calibration must start at a fresh training cursor")
    r=initialize(os.environ[ENV],trainer.args.device)
    if not r["spec"].get("hinge") or r["weight"] is not None:
        raise RuntimeError("hinge fresh calibration requires a clean job")
    _RUNTIME=r
    r.update(calibrating=True,costs=[],gradients=[])
    saved=dataset.state_dict()
    py,numpy=random.getstate(),np.random.get_state()
    was_training=model.training
    try:
        model.train()
        devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices), torch.enable_grad():
            loader=torch.utils.data.DataLoader(dataset,batch_size=trainer._train_batch_size,
                collate_fn=trainer.data_collator,num_workers=0,
                generator=torch.Generator().manual_seed(seed))
            batches=iter(loader)
            for _ in range(r["spec"]["calibration_batches"]):
                inputs=trainer._prepare_inputs(next(batches))
                with trainer.compute_loss_context_manager():
                    model(**inputs)
                del inputs
            if r["weight"] is None or r["calibration_count"]!=r["spec"]["calibration_batches"]:
                raise RuntimeError("hinge adapter did not complete pre-update calibration")
    finally:
        dataset.load_state_dict(saved)
        model.train(was_training)
        random.setstate(py)
        np.random.set_state(numpy)
        r["calibrating"]=False
    # Match T002: first eight real microbatches use FM+FK only.
    r.update(count=0,warmup=r["spec"]["calibration_batches"])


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
        velocity_tolerance=s["velocity_tolerance"],base_task_scale=s.get("base_task_scale"),
        hinge=s.get("hinge",False))
    if r["weight"] is None:
        if details["eligible"]==0:raise RuntimeError("no valid future labels in calibration microbatch")
        terms=gradient_calibration_terms(base,vel,prediction)
        if s.get("hinge"):
            if not r.get("calibrating"):
                raise RuntimeError("missing pre-update hinge calibration")
            r["costs"].append(details["C"].detach())
            r["gradients"].append(terms)
        r["totals"]=terms if r["totals"] is None else r["totals"]+terms
        r["calibration_count"]+=1
        if r["calibration_count"]>=s["calibration_batches"]:
            if s.get("hinge"):
                summary=hinge_summary(r["costs"],r["gradients"])
                (r["job"]/"v04_hinge_gate.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
                print("V04_HINGE_GATE", json.dumps(summary,allow_nan=False),flush=True)
                if not summary["passed"]:
                    raise RuntimeError("insufficient hinge support before optimizer update")
            r["weight"]=calibrated_velocity_weight(r["totals"],s["target_ratio"])
            receipt=dict(spec=s,velocity_weight=r["weight"],
                base_output_grad_norm=float(r["totals"][0].sqrt()),
                velocity_output_grad_norm=float(r["totals"][1].sqrt()),
                calibration_batches=r["calibration_count"])
            if s.get("hinge"):
                receipt["pre_update_gate"]=summary
                achieved=r["weight"]*summary["unweighted_grad_ratio"]
                if not math.isclose(achieved,s["target_ratio"],rel_tol=1e-5):
                    raise RuntimeError("hinge gradient ratio calibration failed")
            tmp=r["receipt_file"].with_suffix(".tmp")
            tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False));tmp.replace(r["receipt_file"])
        # Reuse fixed FK during the initial calibration microbatches.
        total=base
    else:
        total=base if r["count"]<r.get("warmup",0) else base+r["weight"]*vel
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
        if s.get("hinge"):
            row.update(pre_update_calibration=r.get("calibrating",False),
                       hinge_active=int((details["C"]>1).sum()) if details["eligible"] else 0,
                       hinge_applied=not r.get("calibrating",False) and r["count"]>r.get("warmup",0))
        if "base_task_scale" in s:
            a=details.get("base_alpha")
            row.update(base_task_scale=s["base_task_scale"],
                       base_alpha_mean=float(a.mean()) if a is not None else None,
                       base_alpha_min=float(a.min()) if a is not None else None,
                       base_alpha_max=float(a.max()) if a is not None else None)
        with (r["job"]/"v04_lookahead_rank0.jsonl").open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    return total
