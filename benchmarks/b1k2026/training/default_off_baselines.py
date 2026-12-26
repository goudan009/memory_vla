"""Independent, default-off engineering baselines for Issue #108.

Each option is activated only by its own explicit training request field.
The native path is left untouched when the field is absent/false.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

SYMMETRIC_MODE = "symmetric_zero_quantile_v1"
FLOW_BETA = "beta_1.5_1.0"


def validate_symmetric_request(value):
    if type(value) is not bool:
        raise ValueError("symmetric_zero_quantile must be an explicit boolean")
    return value


def validate_flow_time_schedule(value):
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != {"distribution", "m", "s"}
            or value.get("distribution") != "logit_normal"):
        raise ValueError("flow_time_schedule must be {distribution: logit_normal, m, s}")
    m, s = value["m"], value["s"]
    if (type(m) not in (int, float) or not math.isfinite(float(m))
            or type(s) not in (int, float) or not math.isfinite(float(s))
            or float(s) <= 0):
        raise ValueError("logit_normal m must be finite and s must be positive finite")
    return {"distribution": "logit_normal", "m": float(m), "s": float(s)}


def validate_flow_time_version(version, schedule):
    """Keep the opt-in sampler independent while allowing its V0.2 FK pairing."""
    normalized = validate_flow_time_schedule(schedule)
    if normalized is not None and version not in ("V_0_0", "V_0_2"):
        raise ValueError("flow_time_schedule is supported only for V0.0 and V0.2 FK")
    return normalized


def symmetric_statistics(statistics):
    """Replace only relative torso/arm min/max with [-M,+M], M=max(|q01|,|q99|)."""
    if statistics is None:
        return None
    result = deepcopy(statistics)
    groups = result.get("new_embodiment", {}).get("relative_action", {})
    dims = {"torso": 4, "left_arm": 7, "right_arm": 7}
    import numpy as np
    for name, dim in dims.items():
        item = groups.get(name)
        if not isinstance(item, dict):
            raise ValueError("missing relative action statistics: " + name)
        lo = np.asarray(item.get("q01"), dtype=np.float64)
        hi = np.asarray(item.get("q99"), dtype=np.float64)
        if (lo.shape != (16, dim) or hi.shape != lo.shape or not np.isfinite(lo).all()
                or not np.isfinite(hi).all() or (hi < lo).any()):
            raise ValueError("invalid relative quantile statistics: " + name)
        magnitude = np.maximum(np.abs(lo), np.abs(hi))
        if not np.isfinite(magnitude).all() or (magnitude <= 0).any():
            raise ValueError("symmetric relative quantile is degenerate: " + name)
        item["min"] = (-magnitude).tolist()
        item["max"] = magnitude.tolist()
    return result


def symmetric_bounds_digest(stats):
    groups = stats["new_embodiment"]["relative_action"]
    value = {name: {bound: groups[name][bound] for bound in ("min", "max")}
             for name in ("torso", "left_arm", "right_arm")}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def verify_symmetric_statistics(saved, reference):
    expected = symmetric_statistics(reference)
    actual_sha, expected_sha = symmetric_bounds_digest(saved), symmetric_bounds_digest(expected)
    if actual_sha != expected_sha:
        raise ValueError("saved symmetric relative bounds differ from train-only reference")
    return actual_sha


def install_symmetric_processor():
    """Training-process-only hook; saved effective stats drive native inference reload."""
    from gr00t.data.state_action.state_action_processor import StateActionProcessor
    original = StateActionProcessor.set_statistics
    if getattr(original, "_symmetric_zero_quantile_v1", False):
        return

    def set_statistics(self, statistics, override=False):
        return original(self, symmetric_statistics(statistics), override=override)

    set_statistics._symmetric_zero_quantile_v1 = True
    StateActionProcessor.set_statistics = set_statistics


def install_logit_normal(action_head_class, schedule):
    """Patch only the explicitly opted-in training action head's time sampler."""
    normalized = validate_flow_time_schedule(schedule)
    if normalized is None:
        return
    original = action_head_class.sample_time
    marker = getattr(original, "_issue108_logit_normal", None)
    if marker is not None:
        if marker != normalized:
            raise ValueError("conflicting logit-normal schedule already installed")
        return

    def sample_time(self, batch_size, device, dtype):
        import torch
        z = torch.randn((batch_size,), device=device, dtype=dtype)
        tau = torch.sigmoid(float(normalized["s"]) * z - float(normalized["m"]))
        return tau * self.config.noise_s

    sample_time._issue108_logit_normal = normalized
    action_head_class.sample_time = sample_time


def symmetric_receipt(reference_path, reference):
    data = Path(reference_path).read_bytes()
    return {"mode": SYMMETRIC_MODE,
            "reference": str(reference_path),
            "reference_sha256": hashlib.sha256(data).hexdigest(),
            "effective_bounds_sha256": symmetric_bounds_digest(symmetric_statistics(reference))}


def verify_symmetric_plan(plan, manifest):
    if plan.get("request", {}).get("symmetric_zero_quantile") is not True:
        raise ValueError("symmetric normalization was not explicitly requested")
    if plan.get("version") != "V_0_0":
        raise ValueError("symmetric normalization requires an independent V0.0 identity")
    from benchmarks.b1k2026.training.quantile_baseline import QNEXT_RECIPE
    if plan["request"].get("paired_baseline") != QNEXT_RECIPE:
        raise ValueError("symmetric zero quantile requires the certified qnext training recipe")
    from benchmarks.b1k2026.data.realized_a100 import MANIFEST, reference_statistics
    if Path(plan["request"].get("data_manifest", "")).resolve() != MANIFEST.resolve():
        raise ValueError("symmetric zero quantile requires the certified qnext manifest")
    reference_path = MANIFEST.parent / "train/meta/relative_stats.json"
    raw = reference_path.read_bytes()
    reference = reference_statistics()
    receipt = symmetric_receipt(reference_path, reference)
    if plan.get("symmetric_zero_quantile") != receipt:
        raise ValueError("symmetric normalization statistics receipt changed")
    return receipt


def verify_symmetric_processor(processor, reference):
    from benchmarks.b1k2026.relative_quantile import TAG
    if not (processor.use_relative_action and processor.use_percentiles and processor.clip_outliers):
        raise ValueError("symmetric normalization processor flags changed")
    expected = symmetric_statistics(reference)
    actual = processor.statistics
    receipt = verify_symmetric_statistics(actual, reference)
    return {"mode": SYMMETRIC_MODE,
            "effective_bounds_sha256": receipt,
            "reference_sha256": hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()}
