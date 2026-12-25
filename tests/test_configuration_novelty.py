"""Unit tests for configuration_novelty near-zero-variance stability and group breakdown."""
import copy
import math

import pytest

from workbench.artifacts.configuration_novelty import (
    MIN_JOINT_STD_DEG,
    NAMES,
    diagnose,
    load_reference,
    regularized_reference,
    score,
    score_breakdown,
)
from workbench.artifacts.failure_timeline import analyze
from workbench.artifacts.r1pro_control_pose import NAMES as R1PRO_NAMES, layout


def _mean_q28(ref):
    q = [0.0] * 28
    for name, c, s, m in zip(ref["joint_names"], ref["center_rad"], ref["scale_rad"], ref["normalized_mean"]):
        q[R1PRO_NAMES.index(name)] = c + s * m
    return q


def _mean_q18(ref):
    return [c + s * m for c, s, m in zip(ref["center_rad"], ref["scale_rad"], ref["normalized_mean"])]


def test_published_reference_eliminates_torso_joint4_singularity():
    ref = load_reference()
    assert ref["min_joint_std_deg"] == pytest.approx(MIN_JOINT_STD_DEG)
    j4 = NAMES.index("torso_joint4")
    # Previously ~1833.9; with 2.0 deg floor in radian space and scale >= 2.0 deg,
    # diagonal precision weight is O(1).
    assert ref["precision"][j4][j4] < 5.0
    assert set(ref["group_precisions"]) == {"torso", "left_arm", "right_arm"}
    assert set(ref["joint_thresholds"]) == {"global", "torso", "left_arm", "right_arm"}


def test_small_drift_on_near_zero_variance_joint_does_not_dominate_or_false_alarm():
    ref = load_reference()
    base18 = _mean_q18(ref)
    j4 = NAMES.index("torso_joint4")

    # 1.3 deg drift on torso_joint4 alone (historically caused score ~51.5 / d^2=2713).
    drifted_j4 = base18[:]
    drifted_j4[j4] += math.radians(1.3)
    bd_j4 = score_breakdown(drifted_j4, ref)
    assert bd_j4["score"] < 1.5
    assert bd_j4["max_threshold_ratio"] < 0.5
    assert bd_j4["triggered_groups"] == []

    # Combined with real 15 deg multi-joint torso_joint1..3 drift:
    # torso_joint4 must NOT dominate (>95%); torso_joint1..3 must carry the signal.
    combined = base18[:]
    for j in range(3):
        combined[j] += math.radians(15.0)
    combined[j4] += math.radians(1.3)
    bd_comb = score_breakdown(combined, ref)
    assert bd_comb["joint_contributions"]["torso_joint4"]["fraction"] < 0.05
    j1_3_frac = sum(bd_comb["joint_contributions"][f"torso_joint{i}"]["fraction"] for i in (1, 2, 3))
    assert j1_3_frac > 0.85
    assert bd_comb["group_contributions"]["torso"]["fraction"] > 0.85
    assert "torso" in bd_comb["triggered_groups"]


def test_legacy_unregularized_near_zero_variance_reference_is_stabilized_at_runtime():
    # Construct a synthetic legacy reference WITHOUT min_joint_std_rad where
    # torso_joint4 has std = 0.03 deg (precision diagonal ~ 1834 in 1-deg scaled coords).
    n = len(NAMES)
    scales = [math.radians(30.0)] * n
    scales[3] = math.radians(1.0)
    precision = [[0.0] * n for _ in range(n)]
    for i in range(n):
        precision[i][i] = 1833.9 if i == 3 else 40.0
    legacy_ref = dict(
        schema="task40-global-configuration-reference-v1",
        scope="synthetic legacy test",
        joint_names=list(NAMES),
        center_rad=[0.0] * n,
        scale_rad=scales,
        normalized_mean=[0.0] * n,
        q01_rad=[-0.5] * n,
        q99_rad=[0.5] * n,
        precision=precision,
        calibration_q99=10.0,
        fit_episodes=[1],
        calibration_episodes=[2],
    )
    reg = regularized_reference(legacy_ref)
    assert reg["precision"][3][3] < 2.0

    # 1.3 deg drift on torso_joint4 + 15 deg drift on torso_joint1..3:
    q = [0.0] * n
    q[0] = q[1] = q[2] = math.radians(15.0)
    q[3] = math.radians(1.3)
    bd = score_breakdown(q, legacy_ref)
    assert bd["joint_contributions"]["torso_joint4"]["fraction"] < 0.05
    assert sum(bd["joint_contributions"][f"torso_joint{i}"]["fraction"] for i in (1, 2, 3)) > 0.90
    assert score(q, legacy_ref) == pytest.approx(bd["score"])


def test_multi_joint_torso_and_right_arm_drift_reliably_detected_with_breakdown():
    ref = load_reference()
    q_healthy = _mean_q28(ref)

    # Healthy baseline remains far below threshold.
    healthy_rows = [dict(tick=t, q=q_healthy[:]) for t in range(1, 30)]
    cfg_ok, intervals_ok = diagnose(healthy_rows, layout(), "runtime_joint_names", reference=ref)
    assert cfg_ok["available"] is True
    assert cfg_ok["above_threshold_samples"] == 0
    assert intervals_ok == []
    assert cfg_ok["peak"]["max_threshold_ratio"] < 0.1

    # Persistent 15 deg off-manifold torso_joint1..3 slump + 1.3 deg torso_joint4 drift.
    q_torso = q_healthy[:]
    for j in ("torso_joint1", "torso_joint2", "torso_joint3"):
        q_torso[R1PRO_NAMES.index(j)] += math.radians(15.0)
    q_torso[R1PRO_NAMES.index("torso_joint4")] += math.radians(1.3)
    rows_torso = [dict(tick=t, q=q_torso[:]) for t in range(1, 30)]
    out = analyze(rows_torso, steps=29, success=False, controls=layout(), configuration_reference=True)
    ev = next(e for e in out["events"] if e["kind"] == "configuration_novelty")
    assert "torso" in ev["evidence"]["triggered_groups"]
    assert ev["evidence"]["group_contributions"]["torso"]["fraction"] > 0.80
    assert ev["evidence"]["top_joints"][0]["joint"] != "torso_joint4"
    assert out["configuration_novelty"]["group_peaks"]["torso"]["ratio"] > 1.0
    assert out["configuration_novelty"]["group_peaks"]["left_arm"]["ratio"] < 1.0

    # Persistent right-arm excursion is attributed specifically to right_arm.
    q_rarm = q_healthy[:]
    q_rarm[R1PRO_NAMES.index("right_arm_joint3")] -= math.radians(75.0)
    q_rarm[R1PRO_NAMES.index("right_arm_joint7")] += math.radians(60.0)
    rows_rarm = [dict(tick=t, q=q_rarm[:]) for t in range(1, 30)]
    cfg_r, intervals_r = diagnose(rows_rarm, layout(), "runtime_joint_names", reference=ref)
    assert len(intervals_r) == 1
    assert "right_arm" in intervals_r[0]["triggered_groups"]
    assert cfg_r["peak"]["group_contributions"]["right_arm"]["fraction"] > 0.70
    assert cfg_r["group_peaks"]["right_arm"]["above_threshold_fraction"] == pytest.approx(1.0)
    assert cfg_r["group_peaks"]["left_arm"]["above_threshold_fraction"] == pytest.approx(0.0)
