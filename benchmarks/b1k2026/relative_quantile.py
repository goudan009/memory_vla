"""Versioned R1Pro relative-action percentile bounds, compatible with native reload.

Only a fresh, explicitly selected training recipe may call this adapter.
The native processor uses relative_action.min/max even when use_percentiles
is true. Store effective bounds there, retaining original q01/q99 and source
statistics separately. No inference monkeypatch or old checkpoint migration.
"""
from copy import deepcopy
import hashlib
import json
import numpy as np

RECIPE = "generic_fk_relative_quantile_v1"
MODE = "relative_quantile_v1"
TAG = "new_embodiment"
GROUPS = {"torso": 4, "left_arm": 7, "right_arm": 7}


def effective_statistics(statistics):
    if statistics is None:
        return None
    result = deepcopy(statistics)
    if TAG not in result:
        return result
    groups = result[TAG]["relative_action"]
    for key, dim in GROUPS.items():
        item = groups[key]
        lo, hi = (np.asarray(item[k], dtype=np.float64) for k in ("q01", "q99"))
        if lo.shape != (16, dim) or hi.shape != lo.shape:
            raise ValueError("relative quantile shape: " + key)
        if not np.isfinite(lo).all() or not np.isfinite(hi).all() or (hi < lo).any():
            raise ValueError("invalid relative quantiles: " + key)
        # Native normalize_values_minmax maps np.isclose bounds to zero.
        # Widen only numerically degenerate bins, symmetrically around the
        # percentile midpoint, enough to avoid that branch and float32 loss.
        mid = (lo + hi) * .5
        near = np.isclose(lo, hi)
        half = np.maximum(5e-7, np.abs(mid) * 2e-5)
        effective_lo = np.where(near, mid - half, lo)
        effective_hi = np.where(near, mid + half, hi)
        if np.isclose(effective_lo, effective_hi).any():
            raise ValueError("degenerate relative quantile bounds: " + key)
        item["min"], item["max"] = effective_lo.tolist(), effective_hi.tolist()
    return result


def bounds_digest(stats):
    groups = stats[TAG]["relative_action"]
    data = {k: {b: np.asarray(groups[k][b], dtype=np.float64).tolist()
                for b in ("min", "max")} for k in GROUPS}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def verify_effective(stats, reference):
    expected = effective_statistics(reference)
    if bounds_digest(stats) != bounds_digest(expected):
        raise ValueError("saved relative quantile bounds differ from train-only reference")
    return bounds_digest(expected)
