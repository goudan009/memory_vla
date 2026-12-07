"""Read-only Task40 closed-loop diagnostics from real stage progress JSONL.

No policy input, no simulator replay, no guessed TCP, no official-score changes.
Native model_action here is already the websocket/TE physical control action.
All unknown observations remain null. A trace is not a terminal-result receipt.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

GROUPS = {"base": (0,3), "torso": (3,7), "left_arm": (7,14),
          "left_gripper": (14,15), "right_arm": (15,22), "right_gripper": (22,23)}


def array(value, shape=None):
    a = np.asarray(value, dtype=np.float64)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError("nonfinite or unexpected measured shape")
    return a


def rotation(q):
    x,y,z,w = array(q,(4,))
    if abs(np.linalg.norm([x,y,z,w])-1) > 1e-3:
        raise ValueError("expected native unit xyzw quaternion")
    q = np.array([x,y,z,w]); x,y,z,w = q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def relative_pose(target, grasp):
    r = rotation(target["quaternion"])
    return (r.T @ (array(grasp["position"],(3,))-array(target["position"],(3,))),
            r.T @ rotation(grasp["quaternion"]))


def load_trace(path):
    """One certified independent unit. Refuse incomplete or ambiguous ticks."""
    path = Path(path)
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if not rows or rows[0].get("event") != "unit_start":
        raise ValueError("missing unit_start")
    if rows[-1].get("event") != "unit_stop" or rows[-1].get("paused") is not False:
        raise ValueError("trace not finalized; no complete-unit diagnostic")
    restored = [r for r in rows if r["event"]=="restored"]
    steps = [r for r in rows if r["event"]=="step"]
    if len(restored)!=1 or restored[0]["control_tick"]!=0 or not steps:
        raise ValueError("expected one restored boundary and at least one step")
    if [s["control_tick"] for s in steps]!=list(range(1,len(steps)+1)):
        raise ValueError("missing or repeated physical control ticks")
    if any(r["event"]=="backend_error" for r in rows):
        raise ValueError("backend error trace is not a valid physical rollout")
    actions = array([s["action"] for s in steps],(len(steps),23))
    states = [r["physical_state"] for r in [restored[0],*steps]]
    if [s["frame"] for s in states]!=list(range(len(states))):
        raise ValueError("physical observation frame mismatch")
    calls = [r for r in rows if r["event"]=="model_action"]
    aligned = (len(calls)==len(steps) and
               [r["control_tick"] for r in calls]==list(range(len(steps))))
    return rows[0],states,actions, (array([r["action"] for r in calls],actions.shape)
                                   if aligned else None)


def rms(a):
    return np.sqrt(np.mean(np.square(a),axis=0)).tolist() if len(a) else None


def held_value(state):
    truth=state["truth"]
    if truth.get("held") is True:
        return True
    if truth.get("held") is False and truth.get("grasp_unknown") is False:
        return False
    return None


def longest_true_run(seq):
    best=run=0
    for v in seq:
        run=run+1 if v is True else 0
        best=max(best,run)
    return best


def reference_distances(states, reference):
    """Optional *measured* grasp frame. Never substitute EEF link/object origin.

    References must be independently built from successful TRAIN demos,
    have the same frame ID and object role, and explicitly supply scales.
    Pose pairing is one nearest reference in joint position/rotation metric.
    """
    if reference is None:
        return None
    if reference.get("schema")!="task40-grasp-reference-v1" or reference.get("source")!="successful_train_demos":
        raise ValueError("unverified grasp reference schema/source")
    arm=reference["arm"]
    frame_id=reference["frame_id"]
    pscale=float(reference["position_scale_m"]); ascale=float(reference["angle_scale_rad"])
    if not np.isfinite([pscale,ascale]).all() or min(pscale,ascale)<=0:
        raise ValueError("positive reference scales required")
    poses=reference["object_from_grasp"]
    if not poses:
        raise ValueError("empty reference set")
    p=array([v["position"] for v in poses],(len(poses),3))
    r=np.stack([rotation(v["quaternion"]) for v in poses])
    result=[]
    for s in states:
        grasp=s.get("grasp_frames",{}).get(arm)
        if grasp is None:
            result.append(None); continue
        if grasp.get("frame_id")!=frame_id:
            raise ValueError("physical grasp frame identity mismatch")
        xyz,rot=relative_pose(s["object_poses"]["bag"],grasp)
        delta=xyz[None,:]-p
        d=np.linalg.norm(delta,axis=1)
        # Optional documented parallel-jaw symmetry: rotation by pi around
        # local approach axis. Never assume which axis is the approach.
        symmetry=reference.get("grasp_symmetry_xyzw",[[0,0,0,1]])
        angles=[]
        for sym in symmetry:
            rr=rot @ rotation(sym)
            angles.append(np.arccos(np.clip((np.trace(r.transpose(0,2,1)@rr,axis1=1,axis2=2)-1)/2,-1,1)))
        a=np.min(angles,axis=0)
        idx=int(np.argmin((d/pscale)**2+(a/ascale)**2))
        result.append(dict(reference_index=idx, distance_m=float(d[idx]),
            object_frame_error_m=delta[idx].tolist(), angle_deg=float(np.degrees(a[idx])),
            in_reference_region=bool(d[idx]<=pscale and a[idx]<=ascale)))
    return result


def analyze(path, *, control_hz=None, reference=None):
    identity,states,actions,calls=load_trace(path)
    n=len(actions)
    q=array([s["joint_positions"] for s in states])
    dq=array([s["joint_velocities"] for s in states],q.shape)
    if q.ndim!=2 or q.shape[1]==0:
        raise ValueError("invalid joint state series")
    hz=None if control_hz is None else float(control_hz)
    if hz is not None and (not np.isfinite(hz) or hz<=0):
        raise ValueError("control_hz must be actual verified simulator frequency")
    bag=array([s["object_poses"]["bag"]["position"] for s in states],(n+1,3))
    held=[held_value(s) for s in states]
    known=[v for v in held if v is not None]
    post=held[1:]; post_known=[v for v in post if v is not None]
    run=longest_true_run(post)
    lift=bag[:,2]-bag[0,2]
    delta_action=np.diff(actions,axis=0)
    # Do not pool meters, radians, velocities or binary gripper commands.
    by_group={k:dict(indices=list(range(lo,hi)),
        action_rms_per_channel=rms(actions[:,lo:hi]),
        action_difference_rms_per_channel=rms(delta_action[:,lo:hi]))
        for k,(lo,hi) in GROUPS.items()}
    geometry=reference_distances(states,reference)
    measured=[v for v in (geometry or []) if v is not None]
    entered=next((i for i,v in enumerate(geometry or []) if v and v["in_reference_region"]),None)
    summary=dict(control_steps=n,control_hz=hz,
        physical_joint_count=q.shape[1],joint_velocity_rms_per_channel=rms(dq[1:]),
        joint_acceleration_rms_per_channel=(rms(np.diff(dq,axis=0)*hz) if hz else None),
        # Derivative of measured joint velocities; no wrapping of joint angles.
        joint_jerk_rms_per_channel=(rms(np.diff(dq,n=2,axis=0)*hz**2) if hz else None),
        physical_action_groups=by_group,
        websocket_action_aligned=calls is not None,
        websocket_to_step_action_max_abs=(float(np.max(np.abs(calls-actions))) if calls is not None else None),
        grasp_known_samples=len(known),grasp_unknown_samples=len(held)-len(known),
        ever_held=True if True in known else (False if len(known)==len(held) else None),
        poststep_held_fraction=(sum(post_known)/len(post_known) if post_known else None),
        held_longest_confirmed_ticks=run if post_known else None,
        held_longest_confirmed_s=(run/hz if hz and post_known else None),
        bag_max_lift_m=float(np.max(lift)),bag_final_lift_m=float(lift[-1]),
        measured_grasp_frames=len(measured),
        min_grasp_distance_m=min((v["distance_m"] for v in measured),default=None),
        final_grasp_distance_m=geometry[-1]["distance_m"] if geometry and geometry[-1] else None,
        first_reference_region_tick=entered,
        ever_in_reference_region=True if entered is not None else (False if len(measured)==len(states) else None),
        physical_contact_rate=None, joint_limit_rate=None, chunk_boundary_jump=None,
        missing_fields=["contact pairs","joint limit/name mapping","pre-TE decoded chunk and decision IDs"])
    if not measured:
        summary["missing_fields"].append("measured grasp frame + successful-train reference")
    return dict(schema="task40-behavior-diagnostics-v1", trace_identity=identity,
        trace_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        summary=summary, curves=dict(control_tick=list(range(n+1)),
        bag_lift_m=lift.tolist(),held=held,grasp_reference=geometry,
        joint_positions=q.tolist(),joint_velocities=dq.tolist(),
        applied_physical_action=actions.tolist()),
        warnings=["action is the post-TE websocket control, not a native predicted chunk",
                  "unknown contact/limits/geometry are null, not zero",
                  "joint jerk is unfiltered discrete derivative; compare identical frequency",
                  "trace finalization is not proof of official validity; bind terminal record separately"])


def write_report(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(str(path))
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False,encoding="utf-8") as f:
        temp=Path(f.name);json.dump(payload,f,ensure_ascii=False,allow_nan=False);f.write("\n")
    try:
        # No overwrites of a previous diagnostic.
        import os
        os.link(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--trace",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--control-hz",type=float)
    p.add_argument("--reference",type=Path)
    a=p.parse_args()
    report=analyze(a.trace,control_hz=a.control_hz,reference=json.loads(a.reference.read_text()) if a.reference else None)
    write_report(a.output,report)


if __name__=="__main__":
    main()
