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

from benchmarks.b1k2026.relative_quantile import RECIPE as QUANTILE_RECIPE, MODE as QUANTILE_MODE

QNEXT_FK = "generic_fk_realized_qnext_v1"

def qnext_recipe(request):
    return request.get("whole_body_fk", {}).get("recipe") == QNEXT_FK


def certify_qnext_statistics(manifest_sha256, saved):
    """Verify a saved qnext checkpoint against the certified train split."""
    from benchmarks.b1k2026.data.realized_a100 import accepted, reference_statistics
    from benchmarks.b1k2026.relative_quantile import MODE, verify_effective

    receipt = accepted()
    if manifest_sha256 != receipt["manifest_sha256"]:
        raise ValueError("qnext FK checkpoint manifest mismatch")
    effective_sha = verify_effective(saved, reference_statistics())
    if effective_sha != receipt["effective_bounds_sha256"]:
        raise ValueError("qnext FK checkpoint bounds differ from certified train split")
    return dict(
        mode=MODE,
        effective_bounds_sha256=effective_sha,
        dataset_version="task40-realized-qnext-v001",
    )


def verify_saved_qnext_processor(config):
    """Verify the saved processor flags and per-group action representations."""
    kwargs = config.get("processor_kwargs") if isinstance(config, dict) else None
    if not isinstance(kwargs, dict):
        raise ValueError("qnext FK saved processor is missing")
    if not (kwargs.get("use_relative_action") is True
            and kwargs.get("use_percentiles") is True
            and kwargs.get("clip_outliers") is True):
        raise ValueError("qnext FK saved processor normalization flags changed")
    action = (((kwargs.get("modality_configs") or {}).get("new_embodiment") or {})
              .get("action") or {})
    keys = action.get("modality_keys")
    configs = action.get("action_configs")
    expected = ["base", "torso", "left_arm", "left_gripper",
                "right_arm", "right_gripper"]
    if keys != expected or not isinstance(configs, list) or len(configs) != len(expected):
        raise ValueError("qnext FK saved processor action order changed")
    representations = {}
    for key, item in zip(expected, configs):
        expected_rep = "RELATIVE" if key in ("torso", "left_arm", "right_arm") else "ABSOLUTE"
        if not isinstance(item, dict) or item.get("rep") != expected_rep:
            raise ValueError("qnext FK saved processor action representation changed: " + key)
        representations[key] = expected_rep
    return dict(
        use_relative_action=True,
        use_percentiles=True,
        clip_outliers=True,
        representations=representations,
    )


VERSION = "V_0_2"
PARENT_RUN = "b1k2026__v0__v00__train009"
FRESH_RECIPE = "generic_fk_20k_v1"
GENERIC_SHA = "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"
GENERIC_PATH = "/nvme3/models/GR00T-N1.7-3B-b1k2026"
STAT_REFERENCE = "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint"
DEPENDENCY = "b1k2026__v0__v00__train010"


def fresh_recipe(request):
    return request.get("whole_body_fk", {}).get("recipe") in (FRESH_RECIPE, QUANTILE_RECIPE, QNEXT_FK)


def quantile_recipe(request):
    return request.get("whole_body_fk", {}).get("recipe") in (QUANTILE_RECIPE, QNEXT_FK)


def initialization(request):
    if fresh_recipe(request):
        return dict(parent_run=None, parent_step=0, parent_sha256=request["base_sha256"],
                    fresh_optimizer=True, recipe=request["whole_body_fk"]["recipe"], **({"orientation_ratio":request["whole_body_fk"]["orientation_ratio"],"orientation_metric":"so3_half_squared_chordal"} if "orientation_ratio" in request["whole_body_fk"] else {}), statistics_reference=(request["data_manifest"] if qnext_recipe(request) else STAT_REFERENCE),
                    **({"action_normalization": QUANTILE_MODE} if quantile_recipe(request) else {}))
    return dict(parent_run=PARENT_RUN, parent_step=20000,
                parent_sha256=request["base_sha256"], fresh_optimizer=True)


def validate_fresh(request, device):
    from benchmarks.b1k2026.identity import parse_run_id
    ident = parse_run_id(request["run_id"])
    quantile = quantile_recipe(request)
    if (device != "a100" or request.get("version") != VERSION or ident["model_version_id"] != VERSION
            or ident["preflight_id"] or request.get("engineering_only") is not False
            or request.get("formal_training_number") != ident["train_number"]):
        raise ValueError("fresh FK requires an independent formal V0.2 identity")
    if any(k in request for k in ("stage_selection", "paired_baseline", "kinematic_geometry",
            "geometry_acceptance", "calibration_decision", "accept_preflight", "supersedes_run",
            "pause_after_steps", "gpu_sharing_group", "action_representation")):
        raise ValueError("fresh FK changes only loss, not action representation or other method")
    if (request.get("enqueue") is not True or request.get("depends_on") != ([] if qnext_recipe(request) else ["b1k2026__v0__v02__train002"] if quantile else [DEPENDENCY])
            or request.get("preflight_only") or request.get("performance_only")
            or request.get("auto_resume_preflight") or request.get("cleanup_preflight")):
        raise ValueError("fresh FK requires queue dependency on Train010")
    gpus = request.get("gpus")
    if (not isinstance(gpus,list) or len(gpus)!=(1 if quantile else 2) or len(set(gpus))!=len(gpus)
            or any(type(i) is not int or not 0<=i<=3 for i in gpus)):
        raise ValueError("fresh FK requires the recipe GPU topology")
    micro = request.get("microbatch")
    if quantile and (type(micro) is not int or micro not in (16, 32)):
        raise ValueError("single-GPU quantile FK requires microbatch 16 or 32")
    expected_micro = micro if quantile else 8
    global_batch = micro if quantile else 16
    accumulation = 64 // global_batch
    ft = dict(tune_llm=False,tune_visual=False,tune_projector=True,tune_diffusion_model=True,
        state_dropout_prob=.2,global_batch_size=global_batch,gradient_accumulation_steps=accumulation,
        dataloader_num_workers=0,learning_rate=1e-4,weight_decay=1e-5,warmup_ratio=.05,
        max_steps=20000,save_steps=5000,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000)
    tr = dict(optim="adamw_torch_fused",lr_scheduler_type="cosine",max_grad_norm=1.,
        bf16=True,tf32=True,fp16=False,logging_steps=10,save_total_limit=5,
        save_only_model=False,eval_strategy="no",use_ddp=not quantile)
    if qnext_recipe(request):
        from benchmarks.b1k2026.data.realized_a100 import MANIFEST
        if request.get("data_manifest") != str(MANIFEST) or request.get("stop_after_steps") != 20000:
            raise ValueError("qnext FK requires corrected manifest and 20k stop")
        tr["save_total_limit"] = 3
    if request.get("finetune") != ft or request.get("training") != tr:
        raise ValueError("fresh FK locked 20k Batch64 recipe differs")
    full_checkpoints = [5000, 10000, 15000, 20000]
    accepted_checkpoints = (full_checkpoints, [2000, *full_checkpoints]) if quantile else (full_checkpoints,)
    if qnext_recipe(request):
        accepted_checkpoints = ([10000,15000,20000],)
    if (request.get("base_sha256") != GENERIC_SHA or request.get("base_checkpoint") != GENERIC_PATH
            or request.get("effective_batch") != 64 or request.get("microbatch") != expected_micro
            or request.get("minimum_free_mib",0)<44000 or request.get("seed")!=42
            or request.get("gradient_checkpointing") is not True
            or request.get("sampling_mode")!="global_random" or request.get("observation_stride")!=1
            or request.get("sampling_phase",0)!=0 or request.get("video_backend")!="torchcodec"
            or request.get("decode_only_used_frames") is not True
            or request.get("checkpoint_steps") not in accepted_checkpoints
            or (quantile and (request.get("data_preparation_workers") != 2
                or request.get("data_prefetch_shards") != 3
                or request.get("video_decode_threads", 0) != 0))):
        raise ValueError("fresh FK requires exact base, sampling, batch, and checkpoint policy")
    fk=request["whole_body_fk"]
    expected_keys={"recipe","geometry_reference","target_ratio"}
    if "orientation_ratio" in fk:
        if not qnext_recipe(request) or fk["orientation_ratio"] != .075:
            raise ValueError("pose FK requires qnext and orientation gradient ratio .075")
        expected_keys.add("orientation_ratio")
    if set(fk)!=expected_keys or fk["target_ratio"]!=.15:
        raise ValueError("fresh FK requires 15% initial position output gradient ratio")
    return fk

DATA_SHA = "2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786"
SOURCE_FILES = (
    "benchmarks/b1k2026/training/v02_fk_submission.py",
    "benchmarks/b1k2026/whole_body_fk_loss.py",
    "benchmarks/b1k2026/r1pro_fk_action_decode.py",
    "benchmarks/b1k2026/v02_fk_runtime.py",
    "benchmarks/b1k2026/relative_quantile.py",
    "benchmarks/b1k2026/v02_fk_overlay.py",
    "benchmarks/b1k2026/kinematic_geometry_inputs.py",
    "benchmarks/b1k2026/kinematic_camera_geometry.py",
    "benchmarks/b1k2026/kinematic_geometry_overlay.py",
    "benchmarks/b1k2026/kinematic_spatial_overlay.py",
    "benchmarks/b1k2026/offline_processor.py",
)


def validate_recipe(request, *, device):
    if fresh_recipe(request):
        return validate_fresh(request, device)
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
    if fresh_recipe(request):
        from benchmarks.b1k2026.contracts import inspect_checkpoint
        base = Path(request["base_checkpoint"]).resolve(strict=True)
        if base != Path(GENERIC_PATH).resolve(strict=True) or request.get("base_sha256") != GENERIC_SHA:
            raise ValueError("fresh FK generic checkpoint identity mismatch")
        inspect_checkpoint(base, role="generic")
        if verify_weights and checkpoint_digest(base) != GENERIC_SHA:
            raise ValueError("fresh FK generic checkpoint digest mismatch")
        # Only normalization/processor evidence is reused, never weights or optimizer.
        if qnext_recipe(request):
            from benchmarks.b1k2026.data.realized_a100 import accepted
            return accepted()
        reference = dict(base_checkpoint=STAT_REFERENCE)
        return verify_parent(reference, verify_weights=False)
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
    expected_sha = DATA_SHA
    if qnext_recipe(request):
        from benchmarks.b1k2026.data.realized_a100 import accepted
        expected_sha = accepted()["manifest_sha256"]
    if plan["data_manifest_sha256"]!=expected_sha:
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
    quantile = quantile_recipe(plan["request"])
    if not overlay.exists():
        materialize(upstream, overlay, relative_quantile=quantile)
    root = verify_materialized(upstream, overlay, relative_quantile=quantile)
    for name,module in tuple(sys.modules.items()):
        if name=="gr00t" or name.startswith("gr00t."):
            file = getattr(module,"__file__",None)
            if file and root not in Path(file).resolve().parents:
                raise ValueError("native package imported before V0.2 overlay: "+name)
    fk = plan["request"]["whole_body_fk"]
    spec = job / f"v02_fk_spec_rank{rank}.json"
    value = fk_runtime_spec(job, plan)
    spec.write_text(json.dumps(value,sort_keys=True,indent=2))
    os.environ[ENV] = str(spec.resolve())
    return root


def fk_runtime_spec(job, plan):
    """Freeze the actual FK calibration inputs, including an opted-in tau law."""
    request = plan["request"]
    fk = request["whole_body_fk"]
    value = dict(parent_checkpoint=request["base_checkpoint"],
                 geometry_reference=fk["geometry_reference"],
                 job_dir=str(Path(job).resolve()), target_ratio=fk["target_ratio"])
    if "orientation_ratio" in fk:
        value["orientation_ratio"] = fk["orientation_ratio"]
    if fresh_recipe(request):
        value.update(parent_checkpoint=STAT_REFERENCE, recipe=fk["recipe"],
                     initialization_sha256=request["base_sha256"])
    if qnext_recipe(request):
        value["parent_checkpoint"] = request["base_checkpoint"]
    from .default_off_baselines import validate_flow_time_version
    schedule = validate_flow_time_version(plan["version"], request.get("flow_time_schedule"))
    if plan.get("flow_time_schedule") != schedule:
        raise ValueError("V0.2 plan flow-time identity differs from its request")
    if schedule is not None:
        value["flow_time_schedule"] = schedule
    return value
