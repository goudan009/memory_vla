"""Read-only global demonstration configuration novelty diagnostic.

Uses a published train-only calibration receipt. Not a stage-conditioned
out-of-distribution classifier, collision detector or policy input.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

SCHEMA = "task40-global-configuration-reference-v1"
REFERENCE = Path(__file__).with_name("task40_configuration_reference.json")
NAMES = tuple(f"torso_joint{i}" for i in range(1, 5)) + tuple(
    f"{side}_arm_joint{i}" for side in ("left", "right") for i in range(1, 8)
)
GROUP_SLICES = (
    ("torso", 0, 4),
    ("left_arm", 4, 11),
    ("right_arm", 11, 18),
)
JOINT_GROUP = {
    NAMES[i]: group
    for group, lo, hi in GROUP_SLICES
    for i in range(lo, hi)
}
# Physical angular standard-deviation floor (2.0 deg):
# Matches R1Pro position-tracking noise scale (stationary_span=1.0 deg,
# tracking_candidate_error=2.5 deg in failure_timeline.CONFIG) and prevents
# near-zero-variance joints (e.g. torso_joint4 demo span 0.12 deg, std 0.03 deg)
# from producing singular precision weights (~1834x inflation) that drown out
# real multi-joint torso/arm excursions.
MIN_JOINT_STD_DEG = 2.0
MIN_JOINT_STD_RAD = math.radians(MIN_JOINT_STD_DEG)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def vector(x, n):
    return isinstance(x, (tuple, list)) and len(x) == n and all(finite(v) for v in x)


def _symmetric_matrix(matrix, n):
    if not isinstance(matrix, list) or len(matrix) != n or not all(vector(row, n) for row in matrix):
        return False
    return all(
        math.isclose(matrix[i][j], matrix[j][i], abs_tol=1e-7, rel_tol=1e-7)
        for i in range(n)
        for j in range(n)
    )


def _invert_matrix(matrix):
    """Pure-Python Gauss-Jordan matrix inversion for small SPD matrices (n <= 18)."""
    n = len(matrix)
    aug = [
        [float(matrix[i][j]) for j in range(n)] + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-15:
            raise ValueError("singular configuration matrix")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        row_c = aug[col]
        for j in range(col, 2 * n):
            row_c[j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            for j in range(col, 2 * n):
                row_r[j] -= factor * row_c[j]
    inv = [row[n:] for row in aug]
    # Symmetrize floating-point rounding residuals.
    return [[0.5 * (inv[i][j] + inv[j][i]) for j in range(n)] for i in range(n)]


def regularized_reference(reference, *, min_joint_std_rad=MIN_JOINT_STD_RAD):
    """Ensure the precision matrix respects the physical angular std floor.

    Published references built with ``min_joint_std_rad >= MIN_JOINT_STD_RAD``
    and precomputed ``group_precisions`` are returned directly. Legacy or
    synthetic references without the floor are regularized in covariance space
    by adding ``diag(max(0, (sigma_min / s_i)^2 - (sigma_prev / s_i)^2))``
    before inverting back to precision.
    """
    n = len(NAMES)
    prev_floor = reference.get("min_joint_std_rad")
    has_floor = finite(prev_floor) and prev_floor >= min_joint_std_rad - 1e-12
    has_groups = (
        isinstance(reference.get("group_precisions"), dict)
        and all(
            _symmetric_matrix(reference["group_precisions"].get(g), hi - lo)
            for g, lo, hi in GROUP_SLICES
        )
    )
    if has_floor and has_groups:
        return reference

    cov = _invert_matrix(reference["precision"])
    prev = float(prev_floor) if finite(prev_floor) and prev_floor > 0.0 else 0.0
    scales = reference["scale_rad"]
    if not has_floor:
        for i in range(n):
            s = float(scales[i])
            target_var = (min_joint_std_rad / s) ** 2
            prev_var = (prev / s) ** 2
            add_var = max(0.0, target_var - prev_var)
            cov[i][i] += add_var
    precision = _invert_matrix(cov) if not has_floor else reference["precision"]
    group_precisions = {}
    for g, lo, hi in GROUP_SLICES:
        sub_cov = [[cov[r][c] for c in range(lo, hi)] for r in range(lo, hi)]
        group_precisions[g] = _invert_matrix(sub_cov)
    updated = dict(reference)
    updated["precision"] = precision
    updated["group_precisions"] = group_precisions
    updated["min_joint_std_rad"] = max(prev, float(min_joint_std_rad))
    updated["min_joint_std_deg"] = math.degrees(updated["min_joint_std_rad"])
    return updated


@lru_cache(maxsize=1)
def load_reference():
    raw = REFERENCE.read_bytes()
    data = json.loads(raw)
    n = len(NAMES)
    if data.get("schema") != SCHEMA or tuple(data.get("joint_names", [])) != NAMES:
        raise ValueError("configuration reference identity mismatch")
    for key in ("center_rad", "scale_rad", "normalized_mean", "q01_rad", "q99_rad"):
        if not vector(data.get(key), n):
            raise ValueError("invalid reference " + key)
    if min(data["scale_rad"]) <= 0 or not finite(data.get("calibration_q99")) or data["calibration_q99"] <= 0:
        raise ValueError("invalid configuration scale/threshold")
    matrix = data.get("precision")
    if not _symmetric_matrix(matrix, n):
        raise ValueError("invalid or asymmetric configuration precision")
    if (
        not data.get("fit_episodes")
        or not data.get("calibration_episodes")
        or set(data["fit_episodes"]) & set(data["calibration_episodes"])
    ):
        raise ValueError("configuration fit/calibration overlap")
    if "group_precisions" in data:
        gp = data["group_precisions"]
        if not isinstance(gp, dict) or any(
            not _symmetric_matrix(gp.get(g), hi - lo) for g, lo, hi in GROUP_SLICES
        ):
            raise ValueError("invalid group_precisions")
    if "joint_thresholds" in data:
        jt = data["joint_thresholds"]
        req = ("global",) + tuple(g for g, _, _ in GROUP_SLICES)
        if not isinstance(jt, dict) or any(not finite(jt.get(k)) or jt[k] <= 0 for k in req):
            raise ValueError("invalid joint_thresholds")
    ref = dict(data, reference_sha256=hashlib.sha256(raw).hexdigest())
    return regularized_reference(ref)


def _thresholds(ref):
    jt = ref.get("joint_thresholds")
    if isinstance(jt, dict) and finite(jt.get("global")) and jt["global"] > 0:
        out = {"global": float(jt["global"])}
        for g, _, _ in GROUP_SLICES:
            if finite(jt.get(g)) and jt[g] > 0:
                out[g] = float(jt[g])
        return out
    return {"global": float(ref["calibration_q99"])}


def _quad_form(z, matrix):
    pz = [sum(a * b for a, b in zip(row, z)) for row in matrix]
    quad = sum(x * y for x, y in zip(z, pz))
    return quad, pz


def score(q, reference):
    if not vector(q, len(NAMES)):
        return None
    ref = regularized_reference(reference)
    z = [
        (v - c) / s - m
        for v, c, s, m in zip(q, ref["center_rad"], ref["scale_rad"], ref["normalized_mean"])
    ]
    value, _ = _quad_form(z, ref["precision"])
    return math.sqrt(max(0.0, value)) if finite(value) else None


def score_breakdown(q, reference):
    """Compute global score, per-group scores, and additive per-joint contributions."""
    if not vector(q, len(NAMES)):
        return None
    ref = regularized_reference(reference)
    z = [
        (v - c) / s - m
        for v, c, s, m in zip(q, ref["center_rad"], ref["scale_rad"], ref["normalized_mean"])
    ]
    quad, pz = _quad_form(z, ref["precision"])
    if not finite(quad):
        return None
    quad_pos = max(0.0, quad)
    global_score = math.sqrt(quad_pos)
    thresholds = _thresholds(ref)
    global_thr = thresholds["global"]
    global_ratio = global_score / global_thr if global_thr > 0 else 0.0

    # Exact additive decomposition of global squared Mahalanobis distance:
    # sum_i z_i * (P z)_i == z^T P z == global_score^2.
    joint_contributions = {}
    group_contributions = {}
    for g, lo, hi in GROUP_SLICES:
        g_sq = 0.0
        for i in range(lo, hi):
            name = NAMES[i]
            sq = z[i] * pz[i]
            g_sq += sq
            mean_rad = ref["center_rad"][i] + ref["scale_rad"][i] * ref["normalized_mean"][i]
            dev_deg = math.degrees(q[i] - mean_rad)
            oob_rad = max(0.0, ref["q01_rad"][i] - q[i], q[i] - ref["q99_rad"][i])
            joint_contributions[name] = dict(
                group=g,
                squared=sq,
                fraction=(sq / quad_pos) if quad_pos > 1e-12 else 0.0,
                deviation_deg=dev_deg,
                oob_deg=math.degrees(oob_rad),
            )
        group_contributions[g] = dict(
            squared=g_sq,
            fraction=(g_sq / quad_pos) if quad_pos > 1e-12 else 0.0,
        )

    group_scores = {}
    triggered = []
    if global_ratio > 1.0:
        triggered.append("global")
    max_ratio = global_ratio
    gp = ref.get("group_precisions") or {}
    for g, lo, hi in GROUP_SLICES:
        sub_p = gp.get(g)
        if sub_p is None:
            continue
        sub_q, _ = _quad_form(z[lo:hi], sub_p)
        g_score = math.sqrt(max(0.0, sub_q)) if finite(sub_q) else 0.0
        g_thr = thresholds.get(g)
        g_ratio = (g_score / g_thr) if (g_thr is not None and g_thr > 0) else None
        exceeded = bool(g_ratio is not None and g_ratio > 1.0)
        if exceeded:
            triggered.append(g)
        if g_ratio is not None and g_ratio > max_ratio:
            max_ratio = g_ratio
        group_scores[g] = dict(
            score=g_score,
            threshold=g_thr,
            ratio=g_ratio,
            exceeded=exceeded,
        )

    top_joints = [
        dict(joint=name, **vals)
        for name, vals in sorted(
            joint_contributions.items(),
            key=lambda item: item[1]["squared"],
            reverse=True,
        )[:5]
    ]
    return dict(
        score=global_score,
        squared_score=quad_pos,
        global_threshold=global_thr,
        global_ratio=global_ratio,
        max_threshold_ratio=max_ratio,
        triggered_groups=triggered,
        group_scores=group_scores,
        group_contributions=group_contributions,
        joint_contributions=joint_contributions,
        top_joints=top_joints,
    )


def _compact_peak(tick, bd):
    return dict(
        tick=tick,
        score=bd["score"],
        max_threshold_ratio=bd["max_threshold_ratio"],
        triggered_groups=list(bd["triggered_groups"]),
        group_scores=bd["group_scores"],
        group_contributions=bd["group_contributions"],
        top_joints=bd["top_joints"],
        joint_contributions=bd["joint_contributions"],
    )


def diagnose(samples, controls, provenance, *, minimum_ticks=15, max_gap=8, reference=None):
    if not controls:
        return {"available": False, "reason": "joint state mapping unavailable"}, []
    try:
        ref = regularized_reference(reference or load_reference())
    except (OSError, ValueError, KeyError, TypeError) as e:
        return {"available": False, "reason": str(e)}, []
    mapping = {
        c["id"]: c["state_indices"][0]
        for c in controls
        if c.get("kind") == "angle" and len(c.get("state_indices", [])) == 1
    }
    if not all(k in mapping for k in NAMES):
        return {"available": False, "reason": "18-joint reference mapping unavailable"}, []
    ids = [mapping[k] for k in NAMES]
    thresholds = _thresholds(ref)
    threshold = thresholds["global"]

    peak = None
    peak_ratio = None
    group_peaks = {
        g: dict(
            tick=None,
            score=None,
            threshold=thresholds.get(g),
            ratio=None,
            above_threshold_samples=0,
        )
        for g, _, _ in GROUP_SLICES
    }
    count = 0
    above = 0
    run = None
    intervals = []

    def close():
        if run is not None and run["end_tick"] - run["start_tick"] >= minimum_ticks:
            item = dict(run)
            item["triggered_groups"] = sorted(item["triggered_groups"])
            intervals.append(item)

    for sample in samples:
        q = sample.get("q")
        if not vector(q, 28):
            continue
        angles = [q[i] for i in ids]
        bd = score_breakdown(angles, ref)
        if bd is None:
            continue
        tick = sample["tick"]
        v = bd["score"]
        ratio = bd["max_threshold_ratio"]
        count += 1
        if peak is None or v > peak["score"]:
            peak = _compact_peak(tick, bd)
        if peak_ratio is None or ratio > peak_ratio["max_threshold_ratio"]:
            peak_ratio = _compact_peak(tick, bd)
        for g, ginfo in bd["group_scores"].items():
            gp = group_peaks[g]
            if gp["score"] is None or ginfo["score"] > gp["score"]:
                gp["tick"] = tick
                gp["score"] = ginfo["score"]
                gp["ratio"] = ginfo["ratio"]
            if ginfo["exceeded"]:
                gp["above_threshold_samples"] += 1

        if ratio <= 1.0:
            close()
            run = None
            continue
        above += 1
        if run is not None and (tick - run["end_tick"] > max_gap or sample.get("stage") != run["stage"]):
            close()
            run = None
        if run is None:
            run = dict(
                start_tick=tick,
                end_tick=tick,
                stage=sample.get("stage"),
                peak_score=v,
                peak_tick=tick,
                peak_ratio=ratio,
                peak_ratio_tick=tick,
                samples=1,
                triggered_groups=set(bd["triggered_groups"]),
                peak_group_scores=bd["group_scores"],
                peak_group_contributions=bd["group_contributions"],
                peak_top_joints=bd["top_joints"],
            )
        else:
            run["end_tick"] = tick
            run["samples"] += 1
            run["triggered_groups"].update(bd["triggered_groups"])
            if v > run["peak_score"]:
                run["peak_score"] = v
                run["peak_tick"] = tick
            if ratio > run["peak_ratio"]:
                run["peak_ratio"] = ratio
                run["peak_ratio_tick"] = tick
                run["peak_group_scores"] = bd["group_scores"]
                run["peak_group_contributions"] = bd["group_contributions"]
                run["peak_top_joints"] = bd["top_joints"]
    close()

    for g, gp in group_peaks.items():
        gp["above_threshold_fraction"] = gp["above_threshold_samples"] / count if count else None

    return (
        dict(
            available=bool(count),
            scope=ref["scope"],
            reference_sha256=ref.get("reference_sha256"),
            manifest_sha256=ref.get("manifest_sha256"),
            joint_mapping=provenance,
            min_joint_std_deg=ref.get("min_joint_std_deg", MIN_JOINT_STD_DEG),
            global_calibration_q99=ref["calibration_q99"],
            threshold=threshold,
            thresholds=thresholds,
            fit_episodes=len(ref["fit_episodes"]),
            calibration_episodes=len(ref["calibration_episodes"]),
            samples=count,
            above_threshold_samples=above,
            above_threshold_fraction=above / count if count else None,
            peak=peak,
            peak_ratio=peak_ratio,
            group_peaks=group_peaks,
            persistent_intervals=len(intervals),
            limitation="Global configuration novelty only; not a phase-conditioned or object-relative OOD result, not a causal error.",
        ),
        intervals,
    )
