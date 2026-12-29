"""Explicit V0.0 control: relative joint quantiles, native flow loss only."""
import hashlib
import json
from pathlib import Path
import numpy as np
from benchmarks.b1k2026.relative_quantile import (
    MODE, GROUPS, TAG, effective_statistics, verify_effective,
)

from .action_zscore import RECIPE as ZSCORE_RECIPE

RECIPE = "train009-relative-quantile-v1"
DROPOUT_RECIPE = "train011-relative-quantile-dropout50-v1"
QNEXT_RECIPE = "train011-realized-qnext-v001"
COMMAND_RECIPE = "issue117-command-q01q99-v1"
COMMAND_MANIFEST = Path("/nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json")
COMMAND_DEPENDENCY = "b1k2026__v0__v00__train012"
DROPOUT_DEPENDENCY = "b1k2026__v0__v00__train011"
SOURCE = "benchmarks/b1k2026/training/quantile_baseline.py"
ADAPTER = "benchmarks/b1k2026/relative_quantile.py"
BASE = "/nvme3/models/GR00T-N1.7-3B-b1k2026"
BASE_SHA = "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"
DATA_SHA = "2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786"
REFERENCE = Path("/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint/statistics.json")
REFERENCE_SHA = "57fd54b62217da1ce12fbf8011ff65e2129b0d85638637c8d00f6a9e156c5d59"
DEPENDENCY = "b1k2026__v0__v02__train002"


def selected(request):
    return request.get("paired_baseline") in (RECIPE, DROPOUT_RECIPE, QNEXT_RECIPE, COMMAND_RECIPE, ZSCORE_RECIPE)


def validate_recipe(request, device="a100"):
    from benchmarks.b1k2026.identity import parse_run_id
    ident = parse_run_id(request["run_id"])
    if request.get("paired_baseline") == ZSCORE_RECIPE:
        from benchmarks.b1k2026.data.realized_a100 import MANIFEST
        if request.get("data_manifest") != str(MANIFEST):
            raise ValueError("B requires the original T012 QNEXT manifest")
        return validate_command_recipe(dict(request, paired_baseline=COMMAND_RECIPE,
                                            data_manifest=str(COMMAND_MANIFEST)), device, ident)
    if request.get("paired_baseline") == COMMAND_RECIPE:
        return validate_command_recipe(request, device, ident)
    if request.get("paired_baseline") in (DROPOUT_RECIPE, QNEXT_RECIPE):
        return validate_dropout_recipe(request, device, ident)
    if request.get("performance_only") is True:
        return validate_performance_recipe(request, device, ident)
    if (not selected(request) or device != "a100" or request["version"] != "V_0_0"
            or ident["model_version_id"] != "V_0_0" or ident["preflight_id"]
            or request.get("engineering_only") is not False
            or request.get("formal_training_number") != ident["train_number"]):
        raise ValueError("relative quantile requires independent V0.0 formal run")
    if any(k in request for k in ("whole_body_fk", "action_representation", "stage_selection",
            "kinematic_geometry", "geometry_acceptance", "calibration_decision",
            "accept_preflight", "preflight_only", "pause_after_steps", "supersedes_run",
            "performance_only", "gpu_sharing_group", "auto_resume_preflight")):
        raise ValueError("relative quantile is native flow matching only")
    ft = dict(tune_llm=False,tune_visual=False,tune_projector=True,tune_diffusion_model=True,
        state_dropout_prob=.2,global_batch_size=8,gradient_accumulation_steps=8,
        dataloader_num_workers=0,learning_rate=1e-4,weight_decay=1e-5,warmup_ratio=.05,
        max_steps=20000,save_steps=2000,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000)
    tr = dict(optim="adamw_torch_fused",lr_scheduler_type="cosine",max_grad_norm=1.,
        bf16=True,tf32=True,fp16=False,logging_steps=10,save_total_limit=5,
        save_only_model=False,eval_strategy="no",use_ddp=False)
    if request.get("finetune") != ft or request.get("training") != tr:
        raise ValueError("relative quantile baseline requires native single-card Batch64")
    if (request.get("base_checkpoint") != BASE or request.get("base_sha256") != BASE_SHA
            or request.get("enqueue") is not True or request.get("depends_on") != [DEPENDENCY]
            or request.get("gpus") != [0] or request.get("microbatch") != 8
            or request.get("effective_batch") != 64 or request.get("minimum_free_mib",0)<44000
            or request.get("seed") != 42 or request.get("gradient_checkpointing") is not True
            or request.get("sampling_mode") != "global_random" or request.get("observation_stride") != 1
            or request.get("sampling_phase",0) != 0 or request.get("video_backend") != "torchcodec"
            or request.get("decode_only_used_frames") is not True
            or request.get("checkpoint_steps") != [2000,5000] or request.get("stop_after_steps") != 5000):
        raise ValueError("relative quantile baseline differs from approved single-GPU control")



def validate_dropout_recipe(request, device, ident):
    """Independent 20k controls: dropout or realized-action labels."""
    qnext = request.get("paired_baseline") == QNEXT_RECIPE
    if qnext:
        from benchmarks.b1k2026.data.realized_a100 import MANIFEST
        if request.get("data_manifest") != str(MANIFEST):
            raise ValueError("qnext recipe requires corrected A100 data manifest")
    if (device != "a100" or request.get("version") != "V_0_0"
            or ident["model_version_id"] != "V_0_0" or ident["preflight_id"]
            or request.get("engineering_only") is not False
            or request.get("formal_training_number") != ident["train_number"]):
        raise ValueError("dropout control requires independent V0.0 formal run")
    if any(k in request for k in ("whole_body_fk", "action_representation",
            "stage_selection", "kinematic_geometry", "geometry_acceptance",
            "calibration_decision", "accept_preflight", "preflight_only",
            "pause_after_steps", "supersedes_run", "performance_only",
            "gpu_sharing_group", "auto_resume_preflight")):
        raise ValueError("dropout control must be native relative quantile only")
    ft = dict(tune_llm=False,tune_visual=False,tune_projector=True,tune_diffusion_model=True,
        state_dropout_prob=.2 if qnext else .5,global_batch_size=32,gradient_accumulation_steps=2,
        dataloader_num_workers=0,learning_rate=1e-4,weight_decay=1e-5,warmup_ratio=.05,
        max_steps=20000,save_steps=2000,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000)
    tr = dict(optim="adamw_torch_fused",lr_scheduler_type="cosine",max_grad_norm=1.,
        bf16=True,tf32=True,fp16=False,logging_steps=10,save_total_limit=5,
        save_only_model=False,eval_strategy="no",use_ddp=False)
    if qnext and request.get("checkpoint_steps") == [10000,15000,20000]:
        ft["save_steps"] = 5000
        tr["save_total_limit"] = 3
    if request.get("finetune") != ft or request.get("training") != tr:
        raise ValueError("dropout control must match Train011 native optimizer and Batch64")
    if (request.get("base_checkpoint") != BASE or request.get("base_sha256") != BASE_SHA
            or request.get("enqueue") is not True
            or request.get("depends_on") != [DROPOUT_DEPENDENCY]
            or request.get("gpus") not in ([0], [1])
            or request.get("microbatch") != 32 or request.get("effective_batch") != 64
            or request.get("minimum_free_mib",0)<44000 or request.get("seed") != 42
            or request.get("gradient_checkpointing") is not True
            or request.get("sampling_mode") != "global_random" or request.get("observation_stride") != 1
            or request.get("sampling_phase",0) != 0 or request.get("video_backend") != "torchcodec"
            or request.get("decode_only_used_frames") is not True
            or request.get("data_preparation_workers") != 2
            or request.get("data_prefetch_shards") != 3
            or (request.get("checkpoint_steps") != [2000,5000,10000,15000,20000]
                and not (qnext and request.get("checkpoint_steps") == [10000,15000,20000]))
            or request.get("stop_after_steps") != 20000):
        raise ValueError("dropout control differs from authorized 20k recipe")

def validate_command_recipe(request, device, ident):
    """#117 C: T012 optimizer/data split and representation; raw command labels only."""
    if (request.get("paired_baseline") != COMMAND_RECIPE or device != "a100"
            or request.get("version") != "V_0_0" or ident["model_version_id"] != "V_0_0"
            or ident["preflight_id"] or request.get("engineering_only") is not False
            or request.get("formal_training_number") != ident["train_number"]
            or request.get("data_manifest") != str(COMMAND_MANIFEST)):
        raise ValueError("command-label control requires original Task40 V0.0 formal recipe")
    if any(k in request for k in ("whole_body_fk", "action_representation", "stage_selection",
            "kinematic_geometry", "geometry_acceptance", "calibration_decision",
            "kinematic_visual", "action_normalization", "velocity_lookahead",
            "accept_preflight", "preflight_only", "pause_after_steps", "supersedes_run",
            "performance_only", "gpu_sharing_group", "auto_resume_preflight")):
        raise ValueError("command-label control must be native relative quantile only")
    ft = dict(tune_llm=False,tune_visual=False,tune_projector=True,tune_diffusion_model=True,
        state_dropout_prob=.2,global_batch_size=32,gradient_accumulation_steps=2,
        dataloader_num_workers=0,learning_rate=1e-4,weight_decay=1e-5,warmup_ratio=.05,
        max_steps=20000,save_steps=5000,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000)
    tr = dict(optim="adamw_torch_fused",lr_scheduler_type="cosine",max_grad_norm=1.,
        bf16=True,tf32=True,fp16=False,logging_steps=10,save_total_limit=3,
        save_only_model=False,eval_strategy="no",use_ddp=False)
    if request.get("finetune") != ft or request.get("training") != tr:
        raise ValueError("command-label control must match T012 optimizer, dropout and Batch64")
    gpus = request.get("gpus")
    if (request.get("base_checkpoint") != BASE or request.get("base_sha256") != BASE_SHA
            or request.get("enqueue") is not True or request.get("depends_on") != [COMMAND_DEPENDENCY]
            or not isinstance(gpus, list) or len(gpus) != 1
            or type(gpus[0]) is not int or gpus[0] not in (0, 1, 2, 3)
            or request.get("microbatch") != 32 or request.get("effective_batch") != 64
            or request.get("minimum_free_mib",0)<44000 or request.get("seed") != 42
            or request.get("gradient_checkpointing") is not True
            or request.get("sampling_mode") != "global_random" or request.get("observation_stride") != 1
            or request.get("sampling_phase",0) != 0 or request.get("video_backend") != "torchcodec"
            or request.get("decode_only_used_frames") is not True
            or request.get("data_preparation_workers") != 2 or request.get("data_prefetch_shards") != 3
            or request.get("video_decode_threads",0) != 0
            or request.get("checkpoint_steps") != [10000,15000,20000]
            or request.get("stop_after_steps") != 20000):
        raise ValueError("command-label control differs from T012 20k protocol")


def _verify_command_quantiles(statistics, train_reference):
    """Verify the quantiles actually used for every input/output modality."""
    target = statistics[TAG]
    expected = train_reference[TAG]
    for modality in ("state", "action", "relative_action"):
        for key, values in expected[modality].items():
            for bound in ("q01", "q99"):
                observed = np.asarray(target[modality][key][bound])
                wanted = np.asarray(values[bound])
                if not np.isfinite(wanted).all() or not np.array_equal(observed, wanted):
                    raise ValueError("command-label train-only quantile mismatch: " + modality + "/" + key + "/" + bound)
    return verify_effective(effective_statistics(statistics), train_reference)


def _command_train_reference():
    """Read only the manifest-authenticated training view, never validation statistics."""
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.contracts import STATE_GROUPS_2026, ACTION_GROUPS
    if digest(COMMAND_MANIFEST) != DATA_SHA:
        raise ValueError("command-label original manifest identity changed")
    manifest = json.loads(COMMAND_MANIFEST.read_text())
    train = manifest["views"]["train"]
    if (manifest.get("statistics_scope") != "each split independently; training uses train statistics only"
            or train["tasks"] != [40] or len(train["episodes"]) != 180
            or len(manifest["views"]["validation"]["episodes"]) != 20
            or set(train["episodes"]) & set(manifest["views"]["validation"]["episodes"])
            or Path(train["path"]) != COMMAND_MANIFEST.parent / "train"):
        raise ValueError("command-label train-only split contract changed")
    root = Path(train["path"])
    files = ("meta/stats.json", "meta/relative_stats.json")
    for name in files:
        if digest(root/name) != train["files"][name]:
            raise ValueError("command-label train statistics identity changed: " + name)
    stats, relative = [json.loads((root/name).read_text()) for name in files]
    out = {}
    for group, source, slices in (("state", "observation.state", STATE_GROUPS_2026),
                                  ("action", "action", ACTION_GROUPS)):
        out[group] = {k: {field: values[a:b] for field, values in stats[source].items()
                         if field in ("min", "max", "mean", "std", "q01", "q99")}
                      for k, (a, b) in slices.items()}
    out["relative_action"] = {k: relative[k] for k in GROUPS}
    return {TAG: out}


def reference_statistics(request=None):
    request = request or {}
    visual_qnext = (request.get("version") == "V_0_3" and
                    (request.get("action_normalization") or {}).get("dataset_version") == "task40-realized-qnext-v001")
    if request.get("paired_baseline") == ZSCORE_RECIPE:
        from benchmarks.b1k2026.data import realized_a100
        from benchmarks.b1k2026.data.manifest import digest
        from . import action_zscore
        accepted = realized_a100.accepted()
        if accepted["manifest_sha256"] != action_zscore.QNEXT_DATA_SHA:
            raise ValueError("B QNEXT manifest differs from T012")
        manifest = json.loads(realized_a100.MANIFEST.read_text())
        train, validation = manifest["views"]["train"], manifest["views"]["validation"]
        if (manifest.get("statistics_scope") != "each split independently; training uses train statistics only"
                or train["tasks"] != [40] or len(train["episodes"]) != 180
                or len(validation["episodes"]) != 20 or set(train["episodes"]) & set(validation["episodes"])
                or Path(train["path"]) != realized_a100.MANIFEST.parent / "train"):
            raise ValueError("B train-only QNEXT split contract changed")
        for name in ("meta/stats.json","meta/relative_stats.json"):
            if digest(Path(train["path"])/name) != train["files"][name]:
                raise ValueError("B train statistics identity changed: " + name)
        return realized_a100.reference_statistics()
    if request.get("paired_baseline") == QNEXT_RECIPE or visual_qnext:
        from benchmarks.b1k2026.data.realized_a100 import accepted, reference_statistics as qnext_reference
        accepted()
        return qnext_reference()
    data = REFERENCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != REFERENCE_SHA:
        raise ValueError("Train009 statistics reference changed")
    result = json.loads(data)
    if request.get("paired_baseline") == COMMAND_RECIPE:
        _verify_command_quantiles(result, _command_train_reference())
    return result


def verify_plan(plan, device="a100"):
    validate_recipe(plan["request"], device)
    if plan["request"].get("paired_baseline") == ZSCORE_RECIPE:
        from . import action_zscore
        if plan["data_manifest_sha256"] != action_zscore.QNEXT_DATA_SHA:
            raise ValueError("B QNEXT data identity changed")
        reference = reference_statistics(plan["request"])
        return dict(action_zscore.receipt(reference,raw_reference=True),
                    comparison="Train012", loss="native_flow_matching",
                    dataset_version="task40-realized-qnext-v001")
    if plan["request"].get("paired_baseline") == QNEXT_RECIPE:
        from benchmarks.b1k2026.data.realized_a100 import accepted, MANIFEST, RECEIPT
        receipt = accepted()
        if plan["data_manifest_sha256"] != receipt["manifest_sha256"]:
            raise ValueError("qnext manifest mismatch")
        return dict(mode=MODE, reference=str(MANIFEST.parent/"train/meta/relative_stats.json"),
                    effective_bounds_sha256=receipt["effective_bounds_sha256"],
                    data_receipt_sha256=hashlib.sha256(RECEIPT.read_bytes()).hexdigest(),
                    loss="native_flow_matching", comparison="Train011", dataset_version="task40-realized-qnext-v001")
    if plan["data_manifest_sha256"] != DATA_SHA:
        raise ValueError("relative quantile requires original Train009 split")
    if plan["request"].get("paired_baseline") == COMMAND_RECIPE:
        raw = reference_statistics(plan["request"])
        return dict(mode=MODE, reference=str(REFERENCE), reference_sha256=REFERENCE_SHA,
                    effective_bounds_sha256=verify_effective(effective_statistics(raw), raw),
                    loss="native_flow_matching", comparison="Train012",
                    dataset_version="task40-original-control-command-v1")
    reference_statistics()
    return dict(mode=MODE, reference=str(REFERENCE), reference_sha256=REFERENCE_SHA,
                loss="native_flow_matching", comparison=("Train011" if plan["request"].get("paired_baseline") == DROPOUT_RECIPE else "Train009"))


def install_processor():
    # Process-local training-only patch; native serialization contains effective
    # bounds, so inference uses the original unmodified GR00T processor.
    from gr00t.data.state_action.state_action_processor import StateActionProcessor
    original = StateActionProcessor.set_statistics
    if getattr(original, "_relative_quantile_v1", False):
        return
    def set_statistics(self, statistics, override=False):
        return original(self, effective_statistics(statistics), override=override)
    set_statistics._relative_quantile_v1 = True
    StateActionProcessor.set_statistics = set_statistics


def verify_processor(processor, request=None):
    proc = processor.state_action_processor
    reference = reference_statistics(request)
    receipt = verify_effective(proc.statistics, reference)
    if not (proc.use_relative_action and proc.use_percentiles and proc.clip_outliers):
        raise ValueError("native relative percentile flags changed")
    config = proc.modality_configs[TAG]["action"]
    if (request or {}).get("paired_baseline") == COMMAND_RECIPE:
        _verify_command_quantiles(proc.statistics, reference)
        if (config.mean_std_embedding_keys or proc.modality_configs[TAG]["state"].mean_std_embedding_keys
                or config.delta_indices != list(range(16))):
            raise ValueError("command-label native quantile/H16 contract changed")
        for modality in ("state", "action"):
            for key in reference[TAG][modality]:
                if modality == "action" and key in GROUPS:
                    continue
                for bound, source in (("min", "q01"), ("max", "q99")):
                    if not np.array_equal(proc.norm_params[TAG][modality][key][bound],
                                          reference[TAG][modality][key][source]):
                        raise ValueError("command-label runtime native bounds changed: " + key)
    for key, item in zip(config.modality_keys, config.action_configs):
        if str(item.rep.value).lower() != ("relative" if key in GROUPS else "absolute"):
            raise ValueError("unexpected action representation: " + key)
    expected = effective_statistics(reference)[TAG]["relative_action"]
    for key in GROUPS:
        for b in ("min", "max"):
            if not np.array_equal(np.asarray(proc.norm_params[TAG]["action"][key][b]),
                                  np.asarray(expected[key][b])):
                raise ValueError("native relative quantile bounds mismatch: " + key)
    if (request or {}).get("paired_baseline") == ZSCORE_RECIPE:
        from . import action_zscore
        return action_zscore.verify_loaded_processor(processor, action_zscore.receipt(reference,raw_reference=True))
    return dict(mode=MODE, effective_bounds_sha256=receipt, loss="native_flow_matching")


def verify_saved(checkpoint, request=None):
    stats = json.loads((checkpoint/"statistics.json").read_text())
    reference = reference_statistics(request)
    if (request or {}).get("paired_baseline") == ZSCORE_RECIPE:
        from . import action_zscore
        verify_effective(stats, reference)
        cfg = json.loads((checkpoint/"processor_config.json").read_text())["processor_kwargs"]
        actual = action_zscore.verify_serialized(cfg,stats)
        if actual != action_zscore.receipt(reference,raw_reference=True):
            raise ValueError("B saved statistics differ from authenticated training values")
        return actual
    if (request or {}).get("paired_baseline") == COMMAND_RECIPE:
        _verify_command_quantiles(stats, reference)
        cfg = json.loads((checkpoint/"processor_config.json").read_text())["processor_kwargs"]
        groups = cfg["modality_configs"][TAG]
        if (cfg.get("use_relative_action") is not True or cfg.get("use_percentiles") is not True
                or cfg.get("clip_outliers") is not True
                or groups["action"].get("mean_std_embedding_keys")
                or groups["state"].get("mean_std_embedding_keys")
                or groups["action"]["delta_indices"] != list(range(16))
                or groups["action"]["modality_keys"] != ["base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"]
                or [entry["rep"] for entry in groups["action"]["action_configs"]]
                != ["ABSOLUTE", "RELATIVE", "RELATIVE", "ABSOLUTE", "RELATIVE", "ABSOLUTE"]
                or [entry.get("state_key") for entry in groups["action"]["action_configs"]]
                != [None, "torso", "left_arm", None, "right_arm", None]):
            raise ValueError("command-label serialized native quantile/H16 contract changed")
    return dict(mode=MODE, effective_bounds_sha256=verify_effective(stats, reference),
                loss="native_flow_matching")


def validate_performance_recipe(request, device, ident):
    """Bounded engineering child of Train011; no formal weights or new Train slot."""
    from .performance import validate_performance
    validate_performance(request)
    micro = request.get("microbatch")
    effective = request.get("effective_batch")
    if (not selected(request) or device != "a100" or ident["model_version_id"] != "V_0_0"
            or ident["train_number"] != 11 or not ident["preflight_id"]
            or request.get("gpus") != [1] or micro not in (32,64)
            or effective not in (64,128) or effective % micro
            or request.get("formal_training_number") is not None
            or any(k in request for k in ("whole_body_fk","action_representation","stage_selection",
                   "checkpoint_steps","depends_on","gpu_sharing_group","accept_preflight"))):
        raise ValueError("quantile performance test requires Train011 engineering child on GPU1")
    ft = dict(tune_llm=False,tune_visual=False,tune_projector=True,tune_diffusion_model=True,
        state_dropout_prob=.2,global_batch_size=micro,gradient_accumulation_steps=effective//micro,
        dataloader_num_workers=0,learning_rate=1e-4,weight_decay=1e-5,warmup_ratio=.05,
        max_steps=20000,save_steps=2000,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000)
    tr = dict(optim="adamw_torch_fused",lr_scheduler_type="cosine",max_grad_norm=1.,
        bf16=True,tf32=True,fp16=False,logging_steps=10,save_total_limit=5,
        save_only_model=False,eval_strategy="no",use_ddp=False)
    if (request.get("finetune") != ft or request.get("training") != tr
            or request.get("base_checkpoint") != BASE or request.get("base_sha256") != BASE_SHA
            or request.get("minimum_free_mib",0)<70000 or request.get("seed") != 42
            or request.get("gradient_checkpointing") is not True
            or request.get("sampling_mode") != "global_random" or request.get("observation_stride") != 1
            or request.get("sampling_phase",0) != 0 or request.get("video_backend") != "torchcodec"
            or request.get("decode_only_used_frames") is not True
            or request.get("data_preparation_workers") != 2 or request.get("data_prefetch_shards") != 3):
        raise ValueError("quantile performance test must retain Train011 scientific recipe and prefetch")
