"""V0.3 observation-only visual encoding, original or realized-action Task40 recipe.

Formal training requires actual completed GPU checkpoint/optimizer recovery.
Online inference acceptance remains a separate evaluation prerequisite.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

from .quantile_baseline import BASE, BASE_SHA, DATA_SHA, REFERENCE, REFERENCE_SHA, reference_statistics
from benchmarks.b1k2026.identity import parse_run_id

REFERENCE_GEOMETRY = {"path": "/nvme3/projects/memory_vla/outputs/artifact-93a57250ac2dff277e971e07/geometry-manifest.json",
                      "sha256": "d5e06dfcf29bfb7c0adf7ef966710375354b3ac9c62ef320b13ca33610b72f5e"}
SOURCE_FILES = tuple("benchmarks/b1k2026/" + p for p in (
    "training/v03_visual_submission.py", "kinematic_visual_overlay.py",
    "kinematic_visual_encoding.py", "kinematic_geometry_overlay.py",
    "kinematic_geometry_inputs.py", "kinematic_spatial_overlay.py",
    "kinematic_pixel_trace.py", "kinematic_camera_geometry.py",
    "training/quantile_baseline.py", "relative_quantile.py", "data/realized_a100.py"))
VISUAL = {"schema":"v03-kinematic-visual-encoding-v1", "width":128,
          "hand_links":["left_gripper_link","right_gripper_link"],
          "geometry_manifest_sha256":REFERENCE_GEOMETRY["sha256"]}
NORMALIZATION = {"mode":"relative_quantile_v1","reference":str(REFERENCE),
                 "reference_sha256":REFERENCE_SHA,
                 "scope":["torso","left_arm","right_arm"],"state_and_gripper_unchanged":True}
from benchmarks.b1k2026.data.realized_a100 import MANIFEST as QNEXT_MANIFEST, EXPECTED_BOUNDS
from benchmarks.b1k2026.data.realized_actions import VERSION as QNEXT_VERSION

QNEXT_NORMALIZATION = dict(mode="relative_quantile_v1", dataset_version=QNEXT_VERSION,
    reference=str(QNEXT_MANIFEST.parent / "train/meta/relative_stats.json"),
    effective_bounds_sha256=EXPECTED_BOUNDS, scope=["torso", "left_arm", "right_arm"],
    state_and_gripper_unchanged=True)

FT = dict(tune_llm=False,tune_visual=False,tune_projector=True,tune_diffusion_model=True,
          state_dropout_prob=.2,global_batch_size=32,gradient_accumulation_steps=2,
          dataloader_num_workers=0,learning_rate=1e-4,weight_decay=1e-5,warmup_ratio=.05,
          max_steps=20000,save_steps=2000,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000)
TR = dict(optim="adamw_torch_fused",lr_scheduler_type="cosine",max_grad_norm=1.,
          bf16=True,tf32=True,fp16=False,logging_steps=10,save_total_limit=5,
          save_only_model=False,eval_strategy="no",use_ddp=False)

def validate_recipe(request, *, device):
    ident = parse_run_id(request["run_id"])
    formal = request.get("engineering_only") is False
    if device != "a100" or ident["model_version_id"] != "V_0_3":
        raise ValueError("V0.3 requires an independent A100 identity")
    if formal:
        expected_preflight = request["run_id"] + "__preflight001"
        if (ident["preflight_id"] or request.get("preflight_only", False) is not False
                or request.get("formal_training_number") != ident["train_number"]
                or request.get("accept_preflight") != expected_preflight
                or request.get("depends_on") != [expected_preflight]
                or request.get("enqueue") is not True
                or request.get("cleanup_preflight", False) is not False
                or "pause_after_steps" in request or request.get("auto_resume_preflight")):
            raise ValueError("V0.3 formal training requires its own completed, retained preflight")
    elif (not ident["preflight_id"] or request.get("engineering_only") is not True
            or request.get("preflight_only") is not True):
        raise ValueError("V0.3 engineering route requires a bounded preflight")
    for key in ("whole_body_fk","paired_baseline","action_representation","kinematic_geometry",
                "stage_selection","performance_only","gpu_sharing_group","geometry_acceptance",
                "calibration_decision","supersedes_run"):
        if key in request:
            raise ValueError("V0.3 preflight cannot mix recipes: " + key)
    if request.get("kinematic_visual") != {"model_spec":VISUAL,"geometry_reference":REFERENCE_GEOMETRY}:
        raise ValueError("exact reviewed observation-only geometry required")
    # Explicit checkpoint_steps control actual writes. The 1000-step nominal
    # interval keeps legacy auto-evaluation metadata compatible with 5k/15k.
    # It does not change the optimizer, schedule or actual save points.
    expected_ft = dict(FT, save_steps=1000) if formal else FT
    corrected = request.get("action_normalization") == QNEXT_NORMALIZATION
    if (request.get("action_normalization") != (QNEXT_NORMALIZATION if corrected else NORMALIZATION)
            or request.get("finetune") != expected_ft or request.get("training") != TR):
        raise ValueError("V0.3 must match approved optimizer and normalization")
    if corrected and request.get("data_manifest") != str(QNEXT_MANIFEST):
        raise ValueError("V0.3 realized-action recipe requires corrected manifest")
    gpus = request.get("gpus")
    if corrected and (not isinstance(gpus, list) or len(gpus) != 1 or type(gpus[0]) is not int or gpus[0] not in range(4)):
        raise ValueError("V0.3 corrected recipe requires one A100 GPU")
    fixed = dict(base_checkpoint=BASE,base_sha256=BASE_SHA,gpus=gpus if corrected else [0],microbatch=32,
                 effective_batch=64,seed=42,gradient_checkpointing=True,video_backend="torchcodec",
                 decode_only_used_frames=True,data_preparation_workers=2,data_prefetch_shards=3,
                 video_decode_threads=0,sampling_mode="global_random",sampling_phase=0,observation_stride=1,
                 stop_after_steps=20000 if formal else 4,
                 checkpoint_steps=[2000,5000,10000,15000,20000] if formal else [2,4])
    if not formal:
        fixed["pause_after_steps"] = 2
        if "accept_preflight" in request or "cleanup_preflight" in request:
            raise ValueError("engineering preflight cannot consume another preflight")
    if any(request.get(k)!=v for k,v in fixed.items()) or request.get("minimum_free_mib",0)<44000:
        raise ValueError("V0.3 requires exact matched GPU recipe")
    if not formal and (request.get("enqueue") is not False or request.get("depends_on") or request.get("auto_resume_preflight")):
        raise ValueError("V0.3 preflight must be manually checked before resume")

def verify_plan(plan):
    validate_recipe(plan["request"],device="a100")
    request = plan["request"]
    if request.get("action_normalization") == QNEXT_NORMALIZATION:
        from benchmarks.b1k2026.data.realized_a100 import accepted
        if plan["data_manifest_sha256"] != accepted()["manifest_sha256"]:
            raise ValueError("V0.3 corrected data manifest mismatch")
    elif plan["data_manifest_sha256"] != DATA_SHA:
        raise ValueError("V0.3 must use original Train011 Task40 split")
    reference_statistics(request)
    from benchmarks.b1k2026.kinematic_geometry_inputs import load_reference
    from benchmarks.b1k2026.kinematic_visual_overlay import visual_model_spec
    provider=load_reference(REFERENCE_GEOMETRY)
    if visual_model_spec(provider)!=VISUAL or [provider.link_indices[n] for n in VISUAL["hand_links"]] != [44,46]:
        raise ValueError("verified hand transforms changed")
    if plan["request"]["engineering_only"] is False:
        verify_formal_preflight(plan)
    return dict(model_spec=VISUAL, geometry_reference=REFERENCE_GEOMETRY)


def verify_formal_preflight(plan):
    """Require the actual four-step preflight with strict continuation evidence."""
    from benchmarks.b1k2026.contracts import inspect_training_checkpoint
    from .quantile_baseline import verify_saved
    job = Path(plan["output"]) / "preflight001"
    saved = json.loads((job / "job.json").read_text())
    status = json.loads((job / "status.json").read_text())
    expected = plan["request"]["accept_preflight"]
    validate_recipe(saved["request"], device="a100")
    if (saved["run_id"] != expected or saved["request"]["engineering_only"] is not True
            or status.get("state") != "complete" or status.get("step") != 4
            or saved["data_manifest_sha256"] != plan["data_manifest_sha256"]
            or saved["source_revision"] != plan["source_revision"]
            or saved["request"].get("action_normalization") != plan["request"].get("action_normalization")
            or saved["request"].get("gpus") != plan["request"].get("gpus")):
        raise ValueError("V0.3 requires complete matching 2-to-4-step recovery")
    # Only the submission/manager policy changed; all executable model, processor,
    # worker, sampler and normalization implementation must match the preflight.
    excluded = {"benchmarks/b1k2026/training/v03_visual_submission.py",
                "benchmarks/b1k2026/training/workbench.py"}
    for name, sha in saved["adapter_source_sha256"].items():
        if name not in excluded and plan["adapter_source_sha256"].get(name) != sha:
            raise ValueError("V0.3 preflight source changed: " + name)
    checkpoint = job / "step000004" / "checkpoint"
    if Path(status["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError("V0.3 preflight checkpoint mismatch")
    identity = inspect_training_checkpoint(checkpoint)
    if (identity["run_id"] != expected or identity["optimizer_step"] != 4
            or identity.get("parameter_update_verified") is not True
            or identity["recipe_sha256"] != saved["recipe_sha256"]):
        raise ValueError("V0.3 preflight checkpoint identity mismatch")
    verify_saved_visual(checkpoint, dict(model_spec=VISUAL, geometry_reference=REFERENCE_GEOMETRY))
    verify_saved(checkpoint, saved["request"])
    metrics = [json.loads(line) for line in (job / "metrics.jsonl").read_text().splitlines() if line.strip()]
    by_step = {row["step"]: row for row in metrics if row.get("rank", 0) == 0}
    if any(step not in by_step or by_step[step].get("samples") != step * 64 for step in (1,2,3,4)):
        raise ValueError("V0.3 preflight cursor continuity missing")
    if not (job / "resume_attempts.jsonl").is_file():
        raise ValueError("V0.3 preflight strict resume receipt missing")
    return dict(run_id=expected, checkpoint_sha256=identity["checkpoint_sha256"], optimizer_step=4)

def prepare_worker(job,plan):
    verify_plan(plan)
    from benchmarks.b1k2026.kinematic_visual_overlay import materialize,verify_materialized
    source=Path(plan["upstream"]).resolve()
    overlay=Path(job)/"v03_native_rank0"
    if not overlay.exists():
        materialize(source,overlay)
    root=verify_materialized(source,overlay)
    for name,module in tuple(sys.modules.items()):
        if name=="gr00t" or name.startswith("gr00t."):
            file=getattr(module,"__file__",None)
            if file and root not in Path(file).resolve().parents:
                raise ValueError("native package imported before V0.3 isolated setup: "+name)
    os.environ["R1PRO_GEOMETRY_DATASET"]="verified-v1"
    return root

def verify_saved_visual(checkpoint, expected):
    if expected != dict(model_spec=VISUAL,geometry_reference=REFERENCE_GEOMETRY):
        raise ValueError("V0.3 checkpoint requires exact reviewed geometry identity")
    p=Path(checkpoint)
    config=json.loads((p/"config.json").read_text())
    processor=p if (p/"processor_config.json").is_file() else p/"processor"
    kwargs=json.loads((processor/"processor_config.json").read_text())["processor_kwargs"]
    if (config.get("kinematic_visual_config")!=VISUAL
            or config.get("kinematic_visual_geometry_spec")!=REFERENCE_GEOMETRY
            or kwargs.get("kinematic_visual_geometry_spec")!=REFERENCE_GEOMETRY):
        raise ValueError("V0.3 model/processor geometry missing or changed")
    from benchmarks.b1k2026.contracts import model_files
    # Check actual safetensors headers rather than trusting configuration alone.
    keys=set()
    for name in model_files(p):
        with (p/name).open("rb") as f:
            size=int.from_bytes(f.read(8),"little")
            if not 0<size<=100_000_000:
                raise ValueError("invalid safetensors header")
            keys.update(json.loads(f.read(size)))
    required={"action_head.kinematic_visual.encoder.0.weight",
              "action_head.kinematic_visual.encoder.0.bias",
              "action_head.kinematic_visual.encoder.2.weight"}
    if not required.issubset(keys):
        raise ValueError("V0.3 adapter tensors missing from published checkpoint")
