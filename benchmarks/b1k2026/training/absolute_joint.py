"""One explicit Task40 absolute-joint screening recipe; no change to old runs."""
from copy import deepcopy
from dataclasses import replace
import math

MODE = "absolute_joint_v1"
DATA_SHA = "2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786"
BASE_SHA = "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"
PARENT = "b1k2026__v0__v00__train009"
JOINTS = {"torso":4, "left_arm":7, "right_arm":7}
SOURCE = "benchmarks/b1k2026/training/absolute_joint.py"


def selected(request):
    return request.get("action_representation") == MODE


def matching_preflight(run, attempt):
    """A later engineering attempt may certify the same formal training.
    The native Workbench still checks its exact receipt, source and recipe.
    """
    from benchmarks.b1k2026.identity import parse_run_id
    if not isinstance(attempt, str):
        return False
    try:
        identity = parse_run_id(attempt)
    except ValueError:
        return False
    suffix = identity["preflight_id"]
    return bool(suffix and int(suffix.removeprefix("preflight")) > 0
                and attempt == run + "__" + suffix)


def validate_recipe(request, world_size):
    from benchmarks.b1k2026.identity import parse_run_id
    ident = parse_run_id(request["run_id"])
    if not selected(request) or request.get("version") != "V_0_0" or ident["model_version_id"] != "V_0_0":
        raise ValueError("absolute-joint screening requires independent V0.0 identity")
    if any(k in request for k in ("stage_selection","paired_baseline","whole_body_fk",
            "kinematic_geometry","geometry_acceptance","calibration_decision","checkpoint_steps",
            "gpu_sharing_group","performance_only","supersedes_run")):
        raise ValueError("absolute-joint screening changes action representation only")
    gpus = request.get("gpus")
    if (world_size != 2 or not isinstance(gpus,list) or len(gpus)!=2
            or any(type(g) is not int or not 0 <= g <= 3 for g in gpus)
            or len(set(gpus)) != 2 or request.get("microbatch") != 8):
        raise ValueError("absolute-joint screen requires two distinct available A100 GPUs, microbatch8 per rank")
    ft = dict(tune_llm=False,tune_visual=False,tune_projector=True,tune_diffusion_model=True,
        state_dropout_prob=.2,global_batch_size=16,gradient_accumulation_steps=4,
        dataloader_num_workers=0,learning_rate=1e-4,weight_decay=1e-5,warmup_ratio=.05,
        max_steps=6000,save_steps=2000,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000)
    tr = dict(optim="adamw_torch_fused",lr_scheduler_type="cosine",max_grad_norm=1.,
        bf16=True,tf32=True,fp16=False,logging_steps=10,save_total_limit=5,
        save_only_model=False,eval_strategy="no",use_ddp=True)
    if request.get("finetune") != ft or request.get("training") != tr:
        raise ValueError("absolute-joint screen uses locked generic-init 6k Batch64 recipe")
    if (request.get("base_sha256") != BASE_SHA or request.get("effective_batch") != 64
            or request.get("minimum_free_mib",0) < 44000 or request.get("seed") != 42
            or request.get("gradient_checkpointing") is not True or request.get("sampling_mode") != "global_random"
            or request.get("observation_stride") != 1 or request.get("sampling_phase",0) != 0
            or request.get("video_backend") != "torchcodec" or request.get("decode_only_used_frames") is not True
            or request.get("enqueue") is not True):
        raise ValueError("absolute-joint screen requires Train009 base/data sampling, queue and Batch64")
    if request.get("engineering_only") is True:
        if (not ident["preflight_id"] or request.get("preflight_only") is not True
                or request.get("pause_after_steps") != 2 or request.get("stop_after_steps") != 4
                or request.get("auto_resume_preflight") is not True):
            raise ValueError("absolute-joint preflight requires exact 2->4 strict recovery")
    elif (request.get("engineering_only") is not False or ident["preflight_id"]
            or request.get("formal_training_number") != ident["train_number"]
            or request.get("preflight_only",False) is not False
            or not matching_preflight(request["run_id"], request.get("accept_preflight"))
            or request.get("depends_on") != [PARENT] or request.get("pause_after_steps") is not None
            or request.get("stop_after_steps") is not None or request.get("auto_resume_preflight")):
        raise ValueError("absolute-joint formal run must consume its matching accepted preflight")


def validate_continuation(plan, world_size, resume_checkpoint):
    """Continue only a bound absolute-joint checkpoint with inherited science."""
    import hashlib
    import json
    from pathlib import Path
    from benchmarks.b1k2026.training.continuation import phase_request, prior_plan_path

    phase = plan.get("continuation")
    request = plan["request"]
    if not phase or not resume_checkpoint or not selected(request):
        raise ValueError("absolute-joint continuation requires a verified resume checkpoint")
    checkpoint = Path(phase["parent_checkpoint"]).resolve(strict=True)
    parent = checkpoint.parents[1]
    archived = Path(phase.get("parent_job_path") or prior_plan_path(parent, phase["parent_step"]))
    if archived.is_symlink() or not archived.resolve().is_relative_to(parent.resolve()):
        raise ValueError("absolute-joint parent recipe outside training directory")
    content = archived.read_bytes()
    if hashlib.sha256(content).hexdigest() != phase["parent_job_sha256"]:
        raise ValueError("absolute-joint parent recipe digest mismatch")
    original = json.loads(content)
    previous = original["request"]
    if (not selected(previous) or not original.get("formal_training")
            or original["run_id"] != plan["run_id"]
            or original["recipe_sha256"] != phase["parent_recipe_sha256"]
            or original["optimizer_steps"] != phase["parent_step"]
            or original["data_manifest_sha256"] != plan["data_manifest_sha256"]
            or plan["data_manifest_sha256"] != DATA_SHA
            or previous.get("base_sha256") != BASE_SHA):
        raise ValueError("absolute-joint parent identity mismatch")
    if not original.get("continuation"):
        validate_recipe(previous, len(previous["gpus"]))
    if (request != phase_request(previous, phase, previous["notes"])
            or world_size != len(request["gpus"])
            or request["effective_batch"] != 64
            or plan["optimizer_steps"] != phase["parent_step"] + phase["additional_steps"]
            or phase.get("optimizer") != "retain"):
        raise ValueError("absolute-joint continuation changed inherited scientific recipe")


def configure(data_config):
    """Copy only the dataset modality map; never modify installed native registry."""
    from gr00t.data.types import ActionRepresentation
    modes = deepcopy(data_config.modality_configs)
    action = modes["new_embodiment"]["action"]
    if list(action.modality_keys) != ["base","torso","left_arm","left_gripper","right_arm","right_gripper"]:
        raise ValueError("unexpected R1Pro action order")
    if list(action.delta_indices) != list(range(16)):
        raise ValueError("unexpected R1Pro action horizon")
    for key,item in zip(action.modality_keys,action.action_configs):
        if item.rep != (ActionRepresentation.RELATIVE if key in JOINTS else ActionRepresentation.ABSOLUTE):
            raise ValueError("unexpected native action representation " + key)
    action.action_configs = [replace(item,rep=ActionRepresentation.ABSOLUTE) if key in JOINTS else item
                             for key,item in zip(action.modality_keys,action.action_configs)]
    data_config.modality_configs = modes
    data_config.override_pretraining_statistics = True


def verify_processor(processor):
    """Gate actual processor used by train dataloader, not just a YAML flag."""
    import numpy as np
    proc=processor.state_action_processor
    tag="new_embodiment"
    action=proc.modality_configs[tag]["action"]
    if not proc.use_percentiles or not proc.clip_outliers or not proc.use_relative_action:
        raise ValueError("native percentile/clip/group-wise conversion flags changed")
    if any(str(c.rep.value).lower() != "absolute" for c in action.action_configs):
        raise ValueError("actual training processor still contains relative action group")
    evidence={}
    for group,dim in JOINTS.items():
        stats=proc.statistics[tag]["action"][group]
        p=proc.norm_params[tag]["action"][group]
        lo,hi=np.asarray(p["min"]),np.asarray(p["max"])
        if (lo.shape!=(dim,) or hi.shape!=(dim,) or not np.isfinite(lo).all() or not np.isfinite(hi).all()
                or np.any(hi<lo) or not np.array_equal(lo,np.asarray(stats["q01"]))
                or not np.array_equal(hi,np.asarray(stats["q99"]))):
            raise ValueError("native absolute train-only percentile statistics mismatch "+group)
        evidence[group]={"q01":lo.tolist(),"q99":hi.tolist(),"degenerate_axes":np.flatnonzero(np.isclose(lo,hi)).tolist()}
    return evidence


def verify_saved_processor(pc):
    modes=pc["modality_configs"]["new_embodiment"]["action"]
    if modes["modality_keys"] != ["base","torso","left_arm","left_gripper","right_arm","right_gripper"]:
        raise ValueError("saved absolute checkpoint action order changed")
    if any(c.get("rep")!="ABSOLUTE" for c in modes["action_configs"]):
        raise ValueError("saved checkpoint is not absolute joint representation")
