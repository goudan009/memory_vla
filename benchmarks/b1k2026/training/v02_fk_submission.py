"""Strict, independent V0.2 Train009 weight-initialization recipe.

Only the user-approved 2k FK pilot is accepted; existing native and V0.1
acceptance gates are unchanged. Never load the parent's optimizer/cursor.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

from benchmarks.b1k2026.v02_fk_runtime import PARENT_SHA, STAT_SHA, CONFIG_SHA, ENV
from benchmarks.b1k2026.contracts import inspect_inference_checkpoint, checkpoint_digest, file_sha256

VERSION = "V_0_2"
PARENT_RUN = "b1k2026__v0__v00__train009"
DATA_SHA = "2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786"
SOURCE_FILES = (
    "benchmarks/b1k2026/training/v02_fk_submission.py",
    "benchmarks/b1k2026/whole_body_fk_loss.py",
    "benchmarks/b1k2026/r1pro_fk_action_decode.py",
    "benchmarks/b1k2026/v02_fk_runtime.py",
    "benchmarks/b1k2026/v02_fk_overlay.py",
    "benchmarks/b1k2026/kinematic_geometry_inputs.py",
    "benchmarks/b1k2026/kinematic_camera_geometry.py",
    "benchmarks/b1k2026/kinematic_geometry_overlay.py",
    "benchmarks/b1k2026/kinematic_spatial_overlay.py",
    "benchmarks/b1k2026/offline_processor.py",
)


def validate_recipe(request, *, device):
    from benchmarks.b1k2026.identity import parse_run_id

    if device != "a100" or request.get("version") != VERSION:
        raise ValueError("V0.2 requires its own A100 training identity")
    identity = parse_run_id(request["run_id"])
    if identity["model_version_id"] != VERSION or identity["preflight_id"]:
        raise ValueError("V0.2 needs an independent formal run")
    if request.get("engineering_only") is not False or request.get("formal_training_number") != identity["train_number"]:
        raise ValueError("V0.2 requires its own explicit training ordinal")
    if any(key in request for key in ("stage_selection","paired_baseline","kinematic_geometry",
           "geometry_acceptance","calibration_decision","accept_preflight","supersedes_run",
           "stop_after_steps","pause_after_steps","depends_on","gpu_sharing_group")):
        raise ValueError("V0.2 is exclusively the original Train009 full-task FK pilot")
    if request.get("enqueue") or request.get("preflight_only") or request.get("performance_only"):
        raise ValueError("V0.2 requires immediate, bounded formal start on free GPUs")
    gpus = request.get("gpus")
    if not isinstance(gpus,list) or not gpus or len(set(gpus)) != len(gpus) or any(type(i) is not int or i not in (2,3) for i in gpus):
        raise ValueError("V0.2 may only use free A100 GPU2/3")
    world = len(gpus)
    expected = dict(tune_llm=False,tune_visual=False,tune_projector=True,tune_diffusion_model=True,
        state_dropout_prob=.2,global_batch_size=8*world,gradient_accumulation_steps=8//world,
        dataloader_num_workers=0,learning_rate=1e-5,weight_decay=1e-5,warmup_ratio=0,
        max_steps=2000,save_steps=500,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000)
    if request.get("finetune") != expected:
        raise ValueError("V0.2 locked fresh-optimizer recipe differs: "+str(expected))
    training = dict(optim="adamw_torch_fused",lr_scheduler_type="constant",max_grad_norm=1.,
        bf16=True,tf32=True,fp16=False,logging_steps=10,save_total_limit=5,
        save_only_model=False,eval_strategy="no",use_ddp=world>1)
    if request.get("training") != training:
        raise ValueError("V0.2 requires constant LR, native BF16 and full-state saves")
    if (request.get("microbatch")!=8 or request.get("effective_batch")!=64
            or request.get("sampling_mode")!="global_random" or request.get("observation_stride")!=1
            or request.get("sampling_phase",0)!=0 or request.get("seed")!=42
            or request.get("video_backend")!="torchcodec"
            or request.get("decode_only_used_frames") is not True
            or request.get("gradient_checkpointing") is not True
            or request.get("checkpoint_steps")!=[500,1000,2000]):
        raise ValueError("V0.2 must retain Train009 sampling/batch, and save 500/1000/2000")
    if request.get("base_sha256") != PARENT_SHA:
        raise ValueError("V0.2 parent is exclusively Train009 original 20k")
    fk = request.get("whole_body_fk")
    if not isinstance(fk,dict) or set(fk)!={"geometry_reference","target_ratio"}:
        raise ValueError("V0.2 requires an explicit verified geometry reference")
    if fk["target_ratio"]!=.075:
        raise ValueError("V0.2 initial gradient target is locked at 7.5%")
    return fk


def verify_parent(request, *, verify_weights):
    parent = Path(request["base_checkpoint"]).resolve(strict=True)
    expected = ("Output","B1k2026","v0","v00","train009","step020000","checkpoint")
    if parent.parts[-len(expected):] != expected:
        raise ValueError("V0.2 parent path must be original Train009 20k")
    identity = inspect_inference_checkpoint(parent)
    if (identity["run_id"] != PARENT_RUN or identity["optimizer_step"] != 20000
            or identity["checkpoint_sha256"] != PARENT_SHA
            or identity["data_manifest_sha256"] != DATA_SHA):
        raise ValueError("V0.2 parent checkpoint lineage mismatch")
    if verify_weights and checkpoint_digest(parent)!=PARENT_SHA:
        raise ValueError("V0.2 parent actual model digest mismatch")
    if file_sha256(parent/"statistics.json")!=STAT_SHA or file_sha256(parent/"processor_config.json")!=CONFIG_SHA:
        raise ValueError("V0.2 Train009 normalization identity mismatch")
    return identity


def verify_data(plan):
    from benchmarks.b1k2026.kinematic_geometry_inputs import load_reference
    request = plan["request"]
    if plan["data_manifest_sha256"]!=DATA_SHA:
        raise ValueError("V0.2 must use Train009 original data manifest")
    fk = request["whole_body_fk"]
    provider = load_reference(fk["geometry_reference"])
    if len(provider.action_to_node)!=23 or any(name not in provider.link_indices for name in ("left_gripper_link","right_gripper_link")):
        raise ValueError("V0.2 invalid R1Pro geometry contract")
    return provider


def prepare_worker(job, plan):
    from benchmarks.b1k2026.v02_fk_overlay import materialize, verify_materialized
    validate_recipe(plan["request"], device="a100")
    verify_data(plan)
    # Worker already verifies the actual parent weight digest.
    verify_parent(plan["request"], verify_weights=False)
    rank = int(os.environ.get("RANK","0"))
    upstream = Path(plan["upstream"]).resolve()
    overlay = job / f"v02_native_rank{rank}"
    if not overlay.exists():
        materialize(upstream, overlay)
    root = verify_materialized(upstream, overlay)
    for name,module in tuple(sys.modules.items()):
        if name=="gr00t" or name.startswith("gr00t."):
            file = getattr(module,"__file__",None)
            if file and root not in Path(file).resolve().parents:
                raise ValueError("native package imported before V0.2 overlay: "+name)
    fk = plan["request"]["whole_body_fk"]
    spec = job / f"v02_fk_spec_rank{rank}.json"
    value = dict(parent_checkpoint=plan["request"]["base_checkpoint"],
                 geometry_reference=fk["geometry_reference"],job_dir=str(job.resolve()),
                 target_ratio=fk["target_ratio"])
    spec.write_text(json.dumps(value,sort_keys=True,indent=2))
    os.environ[ENV] = str(spec.resolve())
    return root
