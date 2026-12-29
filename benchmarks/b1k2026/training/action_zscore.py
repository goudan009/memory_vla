"""Opt-in issue #117 B: native action-only Z-score, without action clipping.

The pinned native StateActionProcessor has one global clip_outliers flag.
Training/label validation uses a shallow, call-local copy for apply_action
only, keeping the original state processor and all native transforms intact.
No upstream files or model modules are modified. Native inference already
inverts mean/std without clipping; declared project checkpoints reload this
small adapter for action encodes (including validation/diagnostic use).
"""
from copy import copy, deepcopy
import hashlib
import json
import math
from pathlib import Path

RECIPE = "issue117-qnext-action-zscore-unclipped-v1"
MODE = "qnext_action_zscore_unclipped_v1"
SOURCE = "benchmarks/b1k2026/training/action_zscore.py"
TAG = "new_embodiment"
QNEXT_DATA_SHA = "535e06e685a67ce333e70eeacc9590d1ff70fae9842fa41c78eaa1654cc4cf13"
ACTION_DIMS = {"base":3, "torso":4, "left_arm":7, "left_gripper":1, "right_arm":7, "right_gripper":1}
RELATIVE = ("torso", "left_arm", "right_arm")
STATE_DIMS = {"base_qvel":3, "torso":4, "left_arm":7, "left_gripper":2, "right_arm":7, "right_gripper":2}
UPSTREAM_BLOBS = {
    "gr00t/data/state_action/state_action_processor.py":"3bebaca6db900f6b5d0637451009ab7251869b90",
    "gr00t/data/utils.py":"ade5ea6309359542bcbea4b60b7b61810950ab57",
    "gr00t/data/types.py":"e2582e8de2aeb83369a287733d3955e8cc5ad2e1",
    "gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py":"2620df6bbd65057edd5725da1ceaeef3fea6223e",
    "gr00t/model/gr00t_n1d7/setup.py":"2fe33a9e93516f3fe78279452d282d63afe45eeb",
    "gr00t/configs/data/data_config.py":"ba1ff74b4c1724127ff795f7a895ef4219d1a4c6",
}


def verify_upstream(upstream):
    for name, expected in UPSTREAM_BLOBS.items():
        payload = (Path(upstream)/name).read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
        if blob != expected:
            raise ValueError("B pinned native processor source changed: " + name)


def _sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _array(value, shape):
    if not isinstance(value, (tuple,list)) or len(value) != shape[0]:
        raise ValueError("B normalization statistics shape changed")
    if len(shape) > 1:
        return [_array(item,shape[1:]) for item in value]
    if any(type(item) not in (int,float) or not math.isfinite(item) for item in value):
        raise ValueError("B normalization statistics must be finite")
    return [float(item) for item in value]


def _flat(value):
    for item in value:
        if isinstance(item,list):
            yield from _flat(item)
        else:
            yield item


def _action_parameters(statistics, *, raw_reference=False):
    table=statistics[TAG]
    result={}
    for key,dim in ACTION_DIMS.items():
        relative=key in RELATIVE
        entry=table["relative_action" if relative else "action"][key]
        shape=(16,dim) if relative else (dim,)
        mean,std=(_array(entry[k],shape) for k in ("mean","std"))
        if any(s < 0 for s in _flat(std)):
            raise ValueError("B action standard deviations must be nonnegative")
        if raw_reference:
            lo,hi=(_array(entry[k],shape) for k in ("min","max"))
            if any(a > b or (s == 0 and not (a == b == m))
                   for a,b,m,s in zip(_flat(lo),_flat(hi),_flat(mean),_flat(std))):
                raise ValueError("B zero variance must denote a constant train feature")
        result[key]={"mean":mean,"std":std}
    return result


def _state_quantiles(statistics):
    result={}
    for key,dim in STATE_DIMS.items():
        entry=statistics[TAG]["state"][key]
        lo,hi=(_array(entry[k],(dim,)) for k in ("q01","q99"))
        if any(a > b for a,b in zip(lo,hi)):
            raise ValueError("B state quantile bounds changed")
        result[key]={"q01":lo,"q99":hi}
    return result


def receipt(statistics, *, raw_reference=False):
    return dict(mode=MODE, action_clip_outliers=False, state_clip_outliers=True,
                zero_std="native_passthrough",
                action_mean_std_sha256=_sha(_action_parameters(statistics,raw_reference=raw_reference)),
                state_quantiles_sha256=_sha(_state_quantiles(statistics)))


def configure_train(config):
    """Deep-copy the process registry before modifying only action settings."""
    modes=deepcopy(config.data.modality_configs)
    action,state=modes[TAG]["action"],modes[TAG]["state"]
    if (action.modality_keys!=list(ACTION_DIMS) or state.modality_keys!=list(STATE_DIMS)
            or action.delta_indices!=list(range(16)) or state.delta_indices!=[0]
            or action.mean_std_embedding_keys or state.mean_std_embedding_keys):
        raise ValueError("B requires the original native R1Pro modality config")
    action.mean_std_embedding_keys=list(ACTION_DIMS)
    config.data.modality_configs=modes
    # Native setup forwards and serializes this existing (currently metadata)
    # field. State-action normalization actually uses each modality's keys.
    config.model.use_mean_std=True


def _is_action_mode(proc, tag):
    return (tag == TAG and TAG in proc.modality_configs
            and proc.modality_configs[TAG]["action"].mean_std_embedding_keys == list(ACTION_DIMS))


def install_native_adapter(upstream=None, *, train_reference=None):
    from gr00t.data.state_action import state_action_processor as native
    source_root=Path(native.__file__).resolve().parents[3]
    if upstream is not None and source_root != Path(upstream).resolve():
        raise ValueError("B imported the wrong native processor")
    verify_upstream(source_root)
    cls=native.StateActionProcessor
    original=cls.apply_action
    if not getattr(original,"_issue117_action_zscore",False):
        def apply_action(self, action, embodiment_tag, state=None):
            if not _is_action_mode(self,embodiment_tag):
                return original(self,action,embodiment_tag,state)
            if (self.clip_outliers is not True or self.use_percentiles is not True
                    or self.use_relative_action is not True
                    or self.modality_configs[TAG]["state"].mean_std_embedding_keys):
                raise ValueError("B state/action normalization contract changed")
            # Pinned upstream reads configuration/stats and deepcopies input.
            # Never temporarily mutate self.clip_outliers: apply_state may
            # execute concurrently in a data-preparation thread.
            view=copy(self)
            view.clip_outliers=False
            return original(view,action,embodiment_tag,state)
        apply_action._issue117_action_zscore=True
        cls.apply_action=apply_action

    if train_reference is None:
        return
    expected=_action_parameters(train_reference,raw_reference=True)
    state_expected=_state_quantiles(train_reference)
    expected_sha=_sha(expected)
    original_set=cls.set_statistics
    previous=getattr(original_set,"_issue117_action_zscore_stats",None)
    if previous is not None:
        if previous != expected_sha:
            raise ValueError("B cannot rebind different training statistics in one worker")
        return
    def set_statistics(self, statistics, override=False):
        if override and TAG in statistics and _is_action_mode(self,TAG):
            # Dataset merging of a single dataset recomputes variance via
            # E[x²]-E[x]². Use the exact authenticated train mean/std for the
            # changed action transform instead, without changing state stats.
            if _state_quantiles(statistics) != state_expected:
                raise ValueError("B attempted to change the native state statistics")
            stats=deepcopy(statistics)
            for key, values in expected.items():
                source="relative_action" if key in RELATIVE else "action"
                target=stats[TAG][source][key]
                target.update(deepcopy(values))
            statistics=stats
        return original_set(self,statistics,override=override)
    set_statistics._issue117_action_zscore_stats=expected_sha
    cls.set_statistics=set_statistics


def serialized_signature(config):
    """Identify the exact native saved marker, never match a legacy recipe."""
    modes=config.get("modality_configs",{}).get(TAG,{})
    return (config.get("use_mean_std") is True
            and modes.get("action",{}).get("mean_std_embedding_keys")==list(ACTION_DIMS))


def verify_serialized(config, stats):
    modes=config["modality_configs"][TAG]
    action,state=modes["action"],modes["state"]
    if (not serialized_signature(config) or config.get("clip_outliers") is not True
            or config.get("use_relative_action") is not True or config.get("use_percentiles") is not True
            or state.get("mean_std_embedding_keys") or state["modality_keys"]!=list(STATE_DIMS)
            or state["delta_indices"]!=[0] or action["modality_keys"]!=list(ACTION_DIMS)
            or action["delta_indices"]!=list(range(16))
            or [a["rep"] for a in action["action_configs"]]
                != ["ABSOLUTE" if k not in RELATIVE else "RELATIVE" for k in ACTION_DIMS]
            or [a.get("state_key") for a in action["action_configs"]]
                != [k if k in RELATIVE else None for k in ACTION_DIMS]):
        raise ValueError("B serialized native state/action normalization contract changed")
    return receipt(stats)


def verify_loaded_processor(processor, expected):
    proc=processor.state_action_processor
    if (processor.use_mean_std is not True or not _is_action_mode(proc,TAG)
            or proc.clip_outliers is not True or proc.use_percentiles is not True
            or proc.use_relative_action is not True or proc.modality_configs[TAG]["state"].mean_std_embedding_keys
            or proc.modality_configs[TAG]["action"].delta_indices != list(range(16))
            or not getattr(type(proc).apply_action,"_issue117_action_zscore",False)):
        raise ValueError("B runtime is missing action-only unclipped Z-score adapter")
    if receipt(proc.statistics) != expected:
        raise ValueError("B runtime statistics differ from the verified train/saved values")
    import numpy as np
    for key, values in _action_parameters(proc.statistics).items():
        for field in ("mean","std"):
            if not np.array_equal(proc.norm_params[TAG]["action"][key][field],values[field]):
                raise ValueError("B runtime action parameters differ: " + key)
    for key, values in _state_quantiles(proc.statistics).items():
        for field, source in (("min","q01"),("max","q99")):
            if not np.array_equal(proc.norm_params[TAG]["state"][key][field],values[source]):
                raise ValueError("B runtime state parameters differ: " + key)
    return expected


def checkpoint_contract(checkpoint, identity, config=None):
    """Read-signed contract; marker with wrong/missing values fails closed."""
    checkpoint=Path(checkpoint)
    processor=checkpoint if (checkpoint/"processor_config.json").is_file() else checkpoint/"processor"
    config=config if config is not None else json.loads((processor/"processor_config.json").read_text())["processor_kwargs"]
    binding=identity.get("action_normalization") or {}
    if binding.get("mode") != MODE:
        if serialized_signature(config):
            raise ValueError("B serialized marker lacks exact training identity")
        return None
    if (identity.get("version")!="V_0_0" or identity.get("tasks")!=[40]
            or identity.get("data_manifest_sha256")!=QNEXT_DATA_SHA
            or identity.get("adapter_source_sha256",{}).get(SOURCE)
                !=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError("B checkpoint data/source identity changed")
    actual=verify_serialized(config,json.loads((processor/"statistics.json").read_text()))
    if actual != binding:
        raise ValueError("B checkpoint normalization receipt changed")
    return actual


def activate_checkpoint(checkpoint):
    checkpoint=Path(checkpoint)
    marker=checkpoint/"b1k2026_training.json"
    if not marker.is_file():
        return None  # official/legacy model, not a B checkpoint
    expected=checkpoint_contract(checkpoint,json.loads(marker.read_text()))
    if expected is not None:
        install_native_adapter()
    return expected
