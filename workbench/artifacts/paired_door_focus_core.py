"""In-process, read-only kinematic screen for the one archived Task40 ep8180 receipt.

No simulator/model service is launched. Even a numeric pass is NOT evidence of
contact, clearance, physical speed improvement, or permission to run.
"""
import hashlib

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from benchmarks.b1k2026.evaluation.recovery_controller import NAMES, URDF_SHA, _residual
from benchmarks.b1k2026.simulation.paired_door_speed import diff_q, DT
from benchmarks.b1k2026.simulation.p1_recovery import SNAPSHOT, CAPTURE

JOB = "20261219-232653-c8aee1a3"
TRACE_SHA256 = "63d903b9f67d22d9939c6a977914360347598734134c37594442b8c576d978af"
TCP_REFERENCE_SHA256 = "2f19af96950a37d78785290cd6fa04ebb4de8940ff39a826c05e79982013aa09"
PULL = 197, 395                 # inclusive action 197, exclusive action 395
COUNT, PREP = 429, 84
POSITION_M, ROT_RAD = 0.015, 0.08
PAD, KNOTS, MAX_OFFSET = 30, 8, 0.08
GAIN = 0.10
EPS = 1e-8
CHANNELS = ("body_vx", "body_vy", "body_wz", *NAMES)


def column(rows, key, tail):
    x = np.asarray([r[key] for r in rows], dtype=float)
    if x.shape != (len(rows), *tail) or not np.isfinite(x).all():
        raise ValueError(f"incomplete finite {key} trace")
    return x


def velocity(q):
    return np.asarray([diff_q(q[i - 1], q[i]) for i in range(1, len(q))])


def body_slope(yaw, axis):
    """d(body velocity)/d(world scalar increment), with yaw path frozen."""
    d = np.arctan2(np.sin(np.diff(yaw)), np.cos(np.diff(yaw)))
    mid = yaw[:-1] + d / 2
    ex = np.column_stack((np.cos(mid), np.sin(mid)))
    ey = np.column_stack((-np.sin(mid), np.cos(mid)))
    return np.column_stack((ex @ axis, ey @ axis)) / (DT * np.sinc(d[:, None] / (2 * np.pi)))


def net_interval(base, sensitivity, limits):
    """Free increment relaxation; exact for these body limits plus end closure only."""
    zero = np.abs(sensitivity) <= 1e-12
    if np.any(zero & (np.abs(base) > limits + EPS)):
        return {"possible": False, "reason": "unadjustable_body_component_above_limit"}
    denominator = np.where(zero, 1., sensitivity)
    t = (-limits - base) / denominator
    b = (limits - base) / denominator
    lo = np.where(zero, -np.inf, np.minimum(t, b)).max(axis=1)
    hi = np.where(zero, np.inf, np.maximum(t, b)).min(axis=1)
    if np.any(lo > hi + EPS):
        return {"possible": False, "reason": "per_tick_body_constraint_intersection_empty"}
    interval = [float(lo.sum()), float(hi.sum())]
    return {"possible": interval[0] <= EPS and interval[1] >= -EPS,
            "additional_net_displacement_interval_m": interval,
            "required_net_displacement_m": 0.0}


def basis_solve(base, sensitivity, limits):
    n = len(base) + 1
    if n < KNOTS:
        raise ValueError("affected interval too short for frozen basis")
    tr = np.linspace(0, 1, n)
    eye = np.eye(KNOTS)[:, 1:-1]
    spl = CubicSpline(np.linspace(0, 1, KNOTS), eye, axis=0, bc_type="clamped")
    s = spl(tr)
    d = (np.diff(s, axis=0)[:, None, :] * sensitivity[:, :, None]).reshape(-1, KNOTS-2)
    k = KNOTS - 2
    smooth_and_small = np.concatenate((spl(tr, 2) / n, .01 * np.eye(k)), axis=0)
    m = len(smooth_and_small)
    a = np.block([[d, np.zeros((len(d), m))], [-d, np.zeros((len(d), m))],
                  [s, np.zeros((n, m))], [-s, np.zeros((n, m))],
                  [smooth_and_small, -np.eye(m)], [-smooth_and_small, -np.eye(m)]])
    b = np.r_[(limits - base).ravel(), (limits + base).ravel(),
              np.full(2*n, MAX_OFFSET), np.zeros(2*m)]
    r = linprog(np.r_[np.zeros(k), np.ones(m)], A_ub=a, b_ub=b,
                bounds=[(-MAX_OFFSET, MAX_OFFSET)]*k + [(0, None)]*m,
                method="highs", options={"primal_feasibility_tolerance": 1e-9})
    if not r.success:
        return None, {"basis_solve_status": int(r.status), "message": str(r.message)}
    shift = s @ r.x[:k]
    shift[[0, -1]] = 0.
    return shift, {"max_offset_m": float(np.abs(shift).max())}


def errors(model, path, goals):
    measured = [model.fk(q) for q in path]
    p = np.stack([a[0]-b[0] for a, b in zip(measured, goals)])
    r = np.stack([a[1] @ b[1].transpose(0,2,1) for a, b in zip(measured, goals)])
    er = Rotation.from_matrix(r.reshape(-1,3,3)).magnitude().reshape(-1, 2)
    return {"per_hand_peak_m": np.linalg.norm(p,axis=2).max(axis=0).tolist(),
            "per_wrist_peak_rad": er.max(axis=0).tolist()}


def compensate(model, q, axis, s, a, b, goals):
    out = q.copy()
    scaling = np.tile([1.,1.,1.,.25,.25,.25], 2)
    x = np.zeros(18)
    for i in range(a+1, b):
        if abs(s[i-a]) <= EPS:
            x = np.zeros(18)
            continue
        trial = q[i].copy()
        trial[:2] += s[i-a] * axis
        trial[3:] += x
        trial[3:] = np.clip(trial[3:], model.lower, model.upper)
        for _ in range(15):
            fk = model.fk(trial)
            err = _residual(goals[i], fk)
            if np.linalg.norm(err) <= 5e-5:
                break
            j = scaling[:,None] * fk[2][:,3:]
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-6*np.eye(12), scaling * err)
            trial[3:] = np.clip(trial[3:] + dq, model.lower, model.upper)
        err = _residual(goals[i], model.fk(trial)).reshape(2,6)
        if (np.linalg.norm(err[:,:3],axis=1).max() > 0.001
            or np.linalg.norm(err[:,3:],axis=1).max() > 0.005):
            return None, {"ik_failure_at_action_tick": i,
                          "position_residual_m": np.linalg.norm(err[:,:3],axis=1).tolist(),
                          "orientation_residual_rad": np.linalg.norm(err[:,3:],axis=1).tolist()}
        out[i] = trial
        x = trial[3:] - q[i,3:]
    return out, {}


def peaks(v, action_start=1):
    ti, ci = np.unravel_index(np.argmax(v),v.shape)
    return {"all_peak": float(v[ti,ci]), "all_peak_channel": CHANNELS[ci], "all_peak_action_tick": int(ti)+action_start,
            "joint_peak": float(v[:,3:].max()),
            "joint_max_p95": float(np.quantile(v[:,3:].max(axis=1), .95)),
            "p95": float(np.quantile(v.max(axis=1), .95))}


def screen(model, expert, physical_reference, native_limits, *, pull=PULL, pad=PAD,
           measured_goals=None):
    """One joint-position continuation; no searches over widths, amplitudes or IK seeds."""
    q = np.asarray(expert, dtype=float)
    if q.ndim != 2 or q.shape[1] != 21 or not np.isfinite(q).all():
        raise ValueError("invalid expert position sequence")
    rated = np.r_[model.base_cap, model.velocity]
    p, j = float(physical_reference), float(native_limits)
    if (rated.shape != (21,) or not np.isfinite(rated).all() or (rated <= 0).any()
        or not np.isfinite((p,j)).all() or not 0 < j <= p <= 1):
        raise ValueError("invalid frozen rated/physical evidence")
    lo, hi = pull
    a, b = lo-pad-1, hi+pad-1        # fixed post-step endpoints
    if not 0 <= a < lo-1 < hi-1 < b < len(q):
        raise ValueError("lacking complete post-step window; never interpolate missing ticks")
    v = velocity(q)
    utilization = np.abs(v) / rated
    window = slice(lo-1,hi-1)          # v[k] ends at post-step k+1
    focus = peaks(utilization[window],lo)
    outer = peaks(utilization)
    target = (1-GAIN) * min(p, focus["all_peak"])
    joint_gate = min(j, focus["joint_peak"])
    ret = {"state": "screen_rejected", "release": False,
           "clearance": "unknown; no whole-body contact/clearance evidence; no release",
           "scoring_action_ticks": [lo,hi], "fixed_poststep_endpoints": [a,b],
           "required_all_channel_limit": target, "required_joint_limit": joint_gate,
           "expert_fd_focus": focus, "expert_fd_all_observable": outer}
    if measured_goals is not None:
        baseline_errors = errors(model,q,measured_goals)
        ret["expert_fk_vs_measured"] = baseline_errors
        ret["expert_fk_coordinate_gate"] = (
            max(baseline_errors["per_hand_peak_m"]) <= POSITION_M
            and max(baseline_errors["per_wrist_peak_rad"]) <= ROT_RAD)
    if (q[:,3:] < model.lower-EPS).any() or (q[:,3:] > model.upper+EPS).any():
        return dict(ret, reason="reference_outside_frozen_joint_bounds"), None
    if (utilization[window,2] > target+EPS).any():
        return dict(ret, reason="frozen_yaw_speed_alone_exceeds_limit"), None
    running = np.full(b-a, min(1.,outer["all_peak"]))
    running[lo-1-a:hi-1-a] = target
    yaw = q[lo-1,2]
    axis = np.array([-np.sin(yaw),np.cos(yaw)])
    sensitivity = body_slope(q[a:b+1,2], axis)
    base = v[a:b,:2]
    limits = running[:,None] * rated[None,:2]
    net = net_interval(base, sensitivity, limits)
    ret["net_endpoint_test"] = net
    if not net["possible"]:
        return dict(ret, reason="frozen_endpoint_body_budget_infeasible"), None
    s, extra = basis_solve(base, sensitivity, limits)
    ret["spline"] = extra
    if s is None:
        return dict(ret, reason="frozen_spline_body_budget_infeasible"), None
    if ret.get("expert_fk_coordinate_gate") is False:
        return dict(ret, reason="expert_fk_baseline_world_tcp_mismatch"), None
    if np.max(np.abs(s)) <= 1e-6:
        return dict(ret, reason="no_nontrivial_lateral_redistribution"), None
    goals = [model.fk(row) for row in q]   # strict equality within FK, no fitted target
    trial, ik = compensate(model,q,axis,s,a,b,goals)
    if trial is None:
        return dict(ret, reason="one_continuation_failed_ik", **ik), None
    trial_util = np.abs(velocity(trial)) / rated
    su, ou = peaks(trial_util[window],lo), peaks(trial_util)
    ret.update(candidate_fd_focus=su, candidate_fd_all_observable=ou,
               candidate_fk_vs_reference=errors(model,trial,goals))
    if measured_goals is not None:
        observed_errors = errors(model,trial,measured_goals)
        ret["candidate_fk_vs_measured"] = observed_errors
        if (max(observed_errors["per_hand_peak_m"]) > POSITION_M or
            max(observed_errors["per_wrist_peak_rad"]) > ROT_RAD):
            return dict(ret, reason="frozen_measured_tcp_gate_failed"), None
    if (su["all_peak"] > target+EPS or su["joint_peak"] > joint_gate+EPS
        or ou["all_peak"] > min(1.,outer["all_peak"])+EPS
        or ou["joint_peak"] > outer["joint_peak"]+EPS
        or su["joint_max_p95"] > focus["joint_max_p95"]+EPS
        or ou["joint_max_p95"] > outer["joint_max_p95"]+EPS
        or su["p95"] > focus["p95"]+EPS or ou["p95"] > outer["p95"]+EPS):
        return dict(ret,reason="candidate_failed_exact_all_axis_velocity_gate"), None
    return dict(ret, state="kinematic_candidate_only", reason="needs independent collision and physical evidence"), trial


def actual_tracking(rows, reference, lo, hi):
    measured = column(rows,"tcp",(2,7))
    goal = column(reference,"tcp",(2,7))
    errors_m = np.linalg.norm(measured[:,:,:3] - goal[:,:,:3],axis=2)
    rotations = measured[:,:,3:]
    target = goal[:,:,3:]
    norms = np.linalg.norm(rotations,axis=2) * np.linalg.norm(target,axis=2)
    if np.any(norms <= 1e-8):
        raise ValueError("invalid actual tracking quaternion")
    cos = np.abs(np.sum(rotations*target,axis=2))/norms
    errors_rad = 2. * np.arccos(np.clip(cos,0,1))
    if (not np.allclose(errors_m.max(axis=1),column(rows,"error_m",()),atol=1e-8,rtol=1e-7)
        or not np.allclose(errors_rad.max(axis=1),column(rows,"error_rad",()),atol=1e-7,rtol=1e-7)):
        raise ValueError("paired trace tracking residual inconsistent with measured TCP")
    t = np.argmax(errors_m,axis=0)
    return {"peak_per_hand_m":errors_m.max(axis=0).tolist(),
            "peak_per_hand_action_ticks":[int(i) for i in t],
            "peak_per_wrist_rad":errors_rad.max(axis=0).tolist(),
            "peak_per_hand_in_pull_m":errors_m[lo:hi].max(axis=0).tolist(),
            "peak_per_wrist_in_pull_rad":errors_rad[lo:hi].max(axis=0).tolist(),
            "peak_per_hand_inside_pull":[bool(lo<=i<hi) for i in t],
            "order":["left","right"]}


def run_verified(model, groups, terminal, *, job_id):
    """Post-authorization reduction. Caller MUST verify canonical raw bytes and pinned R1Pro.

    Returns scientific statistics only; never returns row data, coordinates,
    commanded trajectories, arbitrary paths, or any clearance/release label.
    The receipt's trace identity covers archived source bytes, not this summary.
    """
    lo, hi = PULL
    reference = terminal.get("reference") or {}
    if (job_id != JOB or terminal.get("trace_sha256") != TRACE_SHA256
        or terminal.get("snapshot_sha256") != SNAPSHOT or terminal.get("phase") != "complete"
        or reference.get("capture_job") != CAPTURE
        or reference.get("measured_two_tcp_reference_sha256") != TCP_REFERENCE_SHA256
        or terminal.get("control_steps") != 3*COUNT+2*PREP
        or terminal.get("actual_physics") is not True
        or (terminal.get("pair") or {}).get("pull_window") != [lo,hi]):
        raise ValueError("not the frozen paired-door benchmark receipt")
    exp, primary, alt = (groups[k] for k in ("expert","primary","alternate"))
    for phase, seq in (("expert",exp),("primary",primary),("alternate",alt)):
        if ([r.get("tick") for r in seq] != list(range(COUNT))
            or any(r.get("phase")!=phase for r in seq)):
            raise ValueError("missing or reordered registered trace ticks")
    q = column(exp,"q",(21,))
    poses = column(exp,"tcp",(2,7))
    quats = poses[:,:,3:]
    if np.max(np.abs(np.linalg.norm(quats,axis=2)-1.)) > 1e-3:
        raise ValueError("invalid measured world wrist quaternion")
    goals = [(p[:,:3], Rotation.from_quat(p[:,3:]).as_matrix()) for p in poses]
    rated = np.r_[model.base_cap, model.velocity]
    receipts = {}
    for key, rows in (("primary",primary),("alternate",alt)):
        q0 = np.asarray(terminal["results"][key]["start_q"],dtype=float)
        if q0.shape != (21,) or not np.isfinite(q0).all():
            raise ValueError("missing paired preparation endpoint in terminal receipt")
        fd = velocity(np.r_[q0[None,:],column(rows,"q",(21,))])
        native = np.c_[column(rows,"base_velocity",(3,)), column(rows,"joint_velocity",(18,))]
        if not np.allclose(fd[:,:3],native[:,:3],atol=1e-7,rtol=1e-7):
            raise ValueError("measured base channel disagreement")
        receipts[key] = {"native":peaks(np.abs(native[lo:hi])/rated,lo),
                         "q_position_fd":peaks(np.abs(fd[lo:hi])/rated,lo),
                         "actual_tcp":actual_tracking(rows,exp,lo,hi)}
    pr = receipts["primary"]["native"]
    pa = receipts["alternate"]["native"]
    report_results = terminal["results"]
    for key, half in (("primary",pr),("alternate",pa)):
        r = report_results[key]
        if (abs(half["all_peak"]-r["all_channel_peak"])>1e-7
            or abs(half["joint_peak"]-r["joint_peak"])>1e-7):
            raise ValueError("observed peak identity disagrees with native report")
    result, trial = screen(model,q,pr["all_peak"],pr["joint_peak"],measured_goals=goals)
    if trial is not None:
        result["candidate_poststep_q_sha256"] = hashlib.sha256(
            np.asarray(trial,dtype="<f8").tobytes(order="C")).hexdigest()
    return dict(result, native_job=JOB, trace_sha256=TRACE_SHA256, urdf_sha256=URDF_SHA,
                velocity_semantics={"native":"30 Hz body pose delta; inner-state native joint velocity",
                                    "q_position_fd":"all 21 channels from successive 30 Hz q samples"},
                exact_trace_differences=receipts, poststep_expert_samples=COUNT,
                pre_first_action_expert_state_available=False,
                same_timestamps_and_gripper_targets="untouched reference; reducer never emits commands",
                actual_robot_or_policy_executed=False)
