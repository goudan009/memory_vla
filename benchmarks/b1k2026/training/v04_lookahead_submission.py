"""Independent V0.4 qnext lookahead training route; matched V0.2 position baseline."""
import json
import math
import os
from pathlib import Path
import sys
from . import v02_fk_submission as v02
from benchmarks.b1k2026.contracts import inspect_inference_checkpoint

VERSION="V_0_4"
BASELINE=Path("/nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001/step020000/checkpoint")
BASELINE_SHA="7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6"
RECIPE="sequence_lookahead_velocity_v1"
HINGE_RECIPE="sequence_lookahead_hinge_v1"
TASK_BASE_RECIPE="sequence_lookahead_task_base_v1"
# 180 train episodes, measured native base velocities, v002 audit.
TASK_BASE_SCALE=0.35271364450454723
SOURCE_FILES=tuple(dict.fromkeys((*v02.SOURCE_FILES,
    "benchmarks/b1k2026/training/v04_lookahead_submission.py",
    "benchmarks/b1k2026/v04_contract.py",
    "benchmarks/b1k2026/v04_lookahead.py",
    "benchmarks/b1k2026/v04_lookahead_overlay.py",
    "benchmarks/b1k2026/v04_lookahead_runtime.py",
    "benchmarks/b1k2026/v04_velocity_margin.py",
    "benchmarks/b1k2026/data/realized_a100.py")))

def validate_recipe(request,*,device):
    from benchmarks.b1k2026.identity import parse_run_id
    ident=parse_run_id(request["run_id"])
    if (device!="a100" or request.get("version")!=VERSION or ident["model_version_id"]!=VERSION
        or ident["preflight_id"] or request.get("engineering_only") is not False
        or request.get("formal_training_number")!=ident["train_number"]):
        raise ValueError("V0.4 requires explicit independent formal identity")
    cfg=request.get("velocity_lookahead")
    expected=dict(recipe=RECIPE,baseline_checkpoint=str(BASELINE),baseline_checkpoint_sha256=BASELINE_SHA,
                  horizon=8,lookahead=8,target_ratio=.10,calibration_batches=8,velocity_tolerance=1e-4)
    # Matched continuous-objective ablation. No change to hinge or base-prior calibration.
    if cfg not in (expected,dict(expected,target_ratio=.05),dict(expected,recipe=HINGE_RECIPE),dict(expected,recipe=TASK_BASE_RECIPE,base_task_scale=TASK_BASE_SCALE)):
        raise ValueError("V0.4 exact lookahead recipe required")
    fk=request.get("whole_body_fk",{})
    if fk.get("recipe")!=v02.QNEXT_FK or "orientation_ratio" in fk:
        raise ValueError("V0.4 requires qnext position FK baseline")
    # Only reuse the existing pure recipe validator; never use the shadow
    # identity for job allocation, persistence, loading, or submission.
    shadow=dict(request,version=v02.VERSION,run_id=request["run_id"].replace("__v04__","__v02__"))
    shadow.pop("velocity_lookahead")
    # Early recovery checkpoints are V0.4-only; match the baseline's actual
    # optimizer/data recipe without modifying V0.2 or its save policy.
    if request.get("checkpoint_steps")==[2000,5000,10000,15000,20000]:
        shadow["checkpoint_steps"]=[10000,15000,20000]
    v02.validate_fresh(shadow,device)
    return cfg

def verify_plan(plan):
    from benchmarks.b1k2026.data.realized_a100 import accepted
    from benchmarks.b1k2026.v04_contract import URDF_SHA
    import hashlib
    request=plan["request"]
    cfg=validate_recipe(request,device="a100")
    v02.verify_parent(request,verify_weights=False)
    geometry=v02.verify_data(plan)
    path=Path(geometry.spec["urdf"]["path"])
    if not path.is_absolute():path=geometry.path.parent/path
    if hashlib.sha256(path.read_bytes()).hexdigest()!=URDF_SHA:
        raise ValueError("V0.4 geometry URDF hash changed")
    identity=inspect_inference_checkpoint(BASELINE)
    if (identity["version"]!=v02.VERSION or identity["run_id"]!="b1k2026__v0__v02__train001"
        or identity["optimizer_step"]!=20000 or identity["checkpoint_sha256"]!=BASELINE_SHA
        or identity["base_sha256"]!=request["base_sha256"]
        or identity["data_manifest_sha256"]!=plan["data_manifest_sha256"]
        or identity["batch"]!=plan["batch"]):
        raise ValueError("V0.4 matched V0.2 baseline identity differs")
    old=identity["weight_initialization"]
    receipt=old["fk_calibration"]
    if (old["recipe"]!=v02.QNEXT_FK or receipt["target_ratio"]!=.15
        or receipt.get("orientation_weight") is not None
        or receipt["effective_bounds_sha256"]!=accepted()["effective_bounds_sha256"]):
        raise ValueError("V0.4 requires certified qnext position FK calibration")
    weight=float(receipt["weight"])
    if not math.isfinite(weight) or weight<=0:raise ValueError("invalid inherited FK weight")
    return dict(config=cfg,fk_weight=weight,fk_calibration=receipt,
                geometry_reference=request["whole_body_fk"]["geometry_reference"],
                data_manifest_sha256=plan["data_manifest_sha256"])

def runtime_spec(job,plan):
    bound=plan["velocity_lookahead"];cfg=bound["config"]
    spec=dict(geometry_reference=bound["geometry_reference"],job_dir=str(job.resolve()),
        fk_weight=bound["fk_weight"],target_ratio=cfg["target_ratio"],
        calibration_batches=cfg["calibration_batches"],velocity_tolerance=cfg["velocity_tolerance"],
        baseline_checkpoint_sha256=cfg["baseline_checkpoint_sha256"],
        data_manifest_sha256=bound["data_manifest_sha256"])
    if cfg["recipe"]==HINGE_RECIPE:spec["hinge"]=True
    if cfg["recipe"]==TASK_BASE_RECIPE:spec["base_task_scale"]=cfg["base_task_scale"]
    return spec

def checkpoint_method_receipt(job,plan):
    r=json.loads((job/"v04_lookahead_calibration.json").read_text())
    if r["spec"]!=runtime_spec(job,plan) or not math.isfinite(r["velocity_weight"]) or r["velocity_weight"]<=0:
        raise ValueError("V0.4 checkpoint calibration invalid")
    return dict(plan["velocity_lookahead"],velocity_calibration=r)

def prepare_worker(job,plan,*,resuming=False):
    from benchmarks.b1k2026.v04_lookahead_overlay import materialize,verify_materialized
    from benchmarks.b1k2026.v04_lookahead_runtime import ENV
    if verify_plan(plan)!=plan["velocity_lookahead"]:
        raise ValueError("V0.4 baseline binding changed")
    if resuming:
        checkpoint_method_receipt(job,plan)
    upstream=Path(plan["upstream"]).resolve()
    overlay=job/"v04_native_rank0"
    if not overlay.exists():materialize(upstream,overlay)
    root=verify_materialized(upstream,overlay)
    for name,module in tuple(sys.modules.items()):
        if name=="gr00t" or name.startswith("gr00t."):
            file=getattr(module,"__file__",None)
            if file and root not in Path(file).resolve().parents:
                raise ValueError("native package imported before V0.4 overlay: "+name)
    spec=job/"v04_lookahead_spec.json"
    value=runtime_spec(job,plan)
    if spec.exists() and json.loads(spec.read_text())!=value:
        raise ValueError("V0.4 frozen runtime spec changed")
    spec.write_text(json.dumps(value,sort_keys=True,indent=2))
    os.environ[ENV]=str(spec.resolve())
    return root
