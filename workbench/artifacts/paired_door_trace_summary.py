"""Fixed terminal Task40 paired-door diagnostic summary; not a trace endpoint."""
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import stat

MODE="task40_paired_door_speed"
PROTOCOL="task40-paired-door-speed-v1"
TRACE="paired-door-speed-trace.jsonl"
FIXED_JOB="20261219-232653-c8aee1a3"
TRACE_SHA="63d903b9f67d22d9939c6a977914360347598734134c37594442b8c576d978af"
CAPTURE_JOB="20261201-001920-c8eb0e81"
EPISODE=8180
SEED=42
SNAPSHOT_SHA="46d9a90c2cbc672cc03bfdb517e7ff392cf1019cd8cff43a604d3b98c424a5fa"
REFERENCE_SHA="2f19af96950a37d78785290cd6fa04ebb4de8940ff39a826c05e79982013aa09"
PAIRED_CODE_SHA="398137e098d4f12876fe0d15dddf536860375f693fb62e2b6c3ba97fbbddfbc8"
LAYOUT=(("expert",429),("primary_prepare",84),("primary",429),
        ("alternate_prepare",84),("alternate",429))
STEPCOUNT=sum(n for _,n in LAYOUT)
MAX_BYTES=12*1024*1024
MAX_LINE=16384
URDF_SHA="b0d76760cbedfbcbe1ddc280380dd5f497bbca380313bc096d7239a2c50dae61"

class SummaryUnavailable(ValueError):
    """A bounded stage code suitable for the artifact response."""
    def __init__(self,stage):
        self.stage=stage
        super().__init__(stage)


def _checked(stage,fn,*args):
    try:
        return fn(*args)
    except SummaryUnavailable:
        raise
    except (OSError,ValueError,TypeError,KeyError,ImportError,ArithmeticError):
        raise SummaryUnavailable(stage) from None


def require(condition,message):
    if not condition:
        raise ValueError(message)

def finite(x):
    return type(x) in (int,float) and math.isfinite(x)

def vector(x,n):
    return isinstance(x,list) and len(x)==n and all(map(finite,x))

def _unique(pairs):
    out={}
    for k,v in pairs:
        require(k not in out,"duplicate trace key")
        out[k]=v
    return out

def _reject_nonfinite(_name):
    raise ValueError('nonfinite number in trace')

def _terminal(job):
    require(isinstance(job,dict) and job.get("id")==FIXED_JOB,"unsupported paired-door job")
    c=job.get("config") or {}
    require(job.get("mode")==MODE and job.get("kind")=="benchmark" and job.get("device")=="local" and
            job.get("benchmark_kind")=="b1k2026_stage_restore" and
            job.get("state")=="complete" and job.get("active") is False and
            c.get("mode")==MODE and c.get("max_actions")==STEPCOUNT and
            c.get("capture_job")==CAPTURE_JOB and c.get("episode")==EPISODE and c.get("seed")==SEED,
            "job not a terminal paired-door diagnostic")
    reports=job.get("reports")
    require(isinstance(reports,list) and len(reports)==1,"unexpected paired report count")
    r=reports[0].get("data") or {}
    d=r.get("paired_door_diagnostic") or {}
    require(r.get("protocol")==PROTOCOL and r.get("official_probe_mode")==MODE and
            r.get("passed") is True and r.get("episode")==EPISODE and r.get("native_returncodes",{}).get(MODE)==0 and
            d.get("phase")=="complete" and d.get("actual_physics") is True and
            d.get("control_steps")==STEPCOUNT and isinstance(d.get("pair"),dict),
            "native paired-door terminal receipt missing")
    ref=d.get("reference") or {}
    require(r.get("source_sha256",{}).get("benchmarks/b1k2026/simulation/paired_door_speed.py")==PAIRED_CODE_SHA
            and d.get("trace_sha256")==TRACE_SHA and d.get("snapshot_sha256")==SNAPSHOT_SHA and
            ref.get("capture_job")==CAPTURE_JOB and ref.get("measured_two_tcp_reference_sha256")==REFERENCE_SHA,
            "fixed trace, snapshot or captured reference identity changed")
    window=d["pair"].get("pull_window")
    require(isinstance(window,list) and len(window)==2 and
            all(type(k) is int for k in window) and 0<=window[0]<window[1]<=429,
            "unverified physical comparison window")
    return d

def read_exact(root):
    # Strict directory-relative opening eliminates path-check/open races and
    # does not allow a symlink even if one directory is replaced mid-request.
    canonical=Path(root).resolve(strict=True)
    opts=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC
    with ExitStack() as stack:
        parent=os.open(canonical,opts)
        stack.callback(os.close,parent)
        for name in ("outputs","benchmarks","web",FIXED_JOB):
            parent=os.open(name,opts,dir_fd=parent)
            stack.callback(os.close,parent)
        fd=os.open(TRACE,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=parent)
        with os.fdopen(fd,"rb") as f:
            desc=os.fstat(f.fileno())
            require(stat.S_ISREG(desc.st_mode) and 1<=desc.st_size<=MAX_BYTES,"trace exceeds file bound")
            raw=f.read(MAX_BYTES+1)
    if not 1<=len(raw)<=MAX_BYTES or hashlib.sha256(raw).hexdigest()!=TRACE_SHA:
        raise SummaryUnavailable("trace_integrity")
    return raw


def parse_bytes(raw):
    require(isinstance(raw,bytes) and raw.endswith(b"\n") and len(raw)<=MAX_BYTES,
            "invalid or truncated trace")
    lines=raw.splitlines()
    require(len(lines)==STEPCOUNT,"unexpected trace line count")
    output={}
    cur=0
    for phase,n in LAYOUT:
        rows=[]
        for tick in range(n):
            chunk=lines[cur]
            cur+=1
            require(1<=len(chunk)<=MAX_LINE,"trace row size invalid")
            r=json.loads(chunk,object_pairs_hook=_unique,parse_constant=_reject_nonfinite)
            require(isinstance(r,dict) and r.get("phase")==phase and type(r.get("tick")) is int and
                    r["tick"]==tick and vector(r.get("q"),21) and
                    isinstance(r.get("tcp"),list) and len(r["tcp"])==2 and
                    all(vector(a,7) and sum(v*v for v in a[3:])>1.e-8 for a in r["tcp"]) and
                    vector(r.get("joint_velocity"),18) and vector(r.get("base_velocity"),3) and
                    ("door_contact" in r and (r["door_contact"] is None or type(r["door_contact"]) is bool)) and
                    finite(r.get("door_rad")) and type(r.get("open")) is bool and
                    vector(r.get("finger_targets"),2),
                    "invalid paired-door trace row")
            if phase in ("primary","alternate"):
                require(finite(r.get("error_m")) and finite(r.get("error_rad")) and
                        min(r["error_m"],r["error_rad"])>=0,
                        "native tracking residual unavailable")
            rows.append(r)
        output[phase]=rows
    return output


def _phase_numbers(rows,expert,window,rated):
    import numpy as np
    lo,hi=window
    demand=np.abs(np.array([r["base_velocity"]+r["joint_velocity"] for r in rows[lo:hi]],float))/rated
    err=np.linalg.norm(np.array([r["tcp"] for r in rows],float)[:,:,:3]-
                       np.array([r["tcp"] for r in expert],float)[:,:,:3],axis=2)*1000.
    t,c=np.unravel_index(np.argmax(demand),demand.shape)
    j,k=np.unravel_index(np.argmax(demand[:,3:]),demand[:,3:].shape)
    hands={}
    for idx,label in enumerate(("left","right")):
        vals=err[:,idx]
        w=vals[lo:hi]
        arg=int(vals.argmax())
        hands[label]=dict(full_peak_mm=float(vals[arg]),full_peak_tick=arg,
            full_peak_in_contact_window=bool(lo<=arg<hi),
            in_window_p95_mm=float(np.quantile(w,.95)),in_window_peak_mm=float(w.max()),
            in_window_peak_tick=lo+int(w.argmax()))
    return dict(max_rated_21=float(demand[t,c]),max_rated_21_tick=lo+int(t),max_rated_21_channel=int(c),
                p95_rated_21=float(np.quantile(demand.max(axis=1),.95)),
                max_rated_joints=float(demand[j,k+3]),max_rated_joints_tick=lo+int(j),
                max_rated_joints_channel=int(k+3),p95_rated_joints=float(np.quantile(demand[:,3:].max(axis=1),.95)),
                hands=hands)


def _receipt_matches(result,official):
    pairs=(("max_rated_21","all_channel_peak"),("p95_rated_21","all_channel_max_p95"),
           ("max_rated_joints","joint_peak"),("p95_rated_joints","joint_max_p95"))
    require(all(finite(official.get(b)) and abs(result[a]-official[b])<=1e-7 for a,b in pairs),
            "trace-derived speed does not match terminal summary")
    require(finite(official.get("peak_position_m")) and abs(max(x["full_peak_mm"] for x in
            result["hands"].values())-1000*official["peak_position_m"])<=1e-5,
            "trace-derived tracking peak does not match terminal summary")


def _verified_model():
    from benchmarks.b1k2026.evaluation.recovery_controller import R1Kinematics,NAMES,URDF_SHA as native
    require(native==URDF_SHA,"unexpected controller URDF identity")
    return R1Kinematics(),("body_vx","body_vy","body_wz",*NAMES)


def _read_verified(root,job):
    import numpy as np
    terminal=_checked("receipt_identity",_terminal,job)
    canonical=Path(root).resolve(strict=True)/"outputs"/"benchmarks"/"web"/FIXED_JOB
    if job.get("output")!=str(canonical):
        raise SummaryUnavailable("receipt_output_identity")
    groups=_checked("trace_schema",parse_bytes,_checked("trace_open",read_exact,root))
    model,labels=_checked("r1pro_asset",_verified_model)
    rated=np.r_[model.base_cap,model.velocity]
    require(rated.shape==(21,) and np.isfinite(rated).all() and (rated>0).all(),
            "invalid native rate limits")
    window=terminal["pair"]["pull_window"]
    scoped={k:groups[k] for k in ("expert","primary","alternate")}
    measured={}
    for phase in ("primary","alternate"):
        measured[phase]=_checked("trace_numerics",_phase_numbers,scoped[phase],scoped["expert"],window,rated)
        _checked("receipt_consistency",_receipt_matches,measured[phase],terminal["results"][phase])
        for metric in ("max_rated_21_channel","max_rated_joints_channel"):
            measured[phase][metric]=labels[measured[phase][metric]]
    fingers_match=all(a["finger_targets"]==b["finger_targets"]==c["finger_targets"]
                     for a,b,c in zip(scoped["expert"],scoped["primary"],scoped["alternate"]))
    physics_match=terminal["pair"].get("matched_door_link_contact_and_timing") is True
    report=dict(job_id=FIXED_JOB,protocol=PROTOCOL,trace_sha256=TRACE_SHA,
                source_bytes_sha256_verified=True,urdf_sha256=URDF_SHA,pull_window=window,
                sample_semantics="post_control_tick",reference_pre_action_sample_available=False,
                rate_semantics="native joint velocities, body pose finite differences, no wheel telemetry",
                physical_pair_matched=physics_match,finger_targets_match=fingers_match,
                collision_evidence=False,authorize_simulation_followup=False,
                measured=measured)
    return report,model,scoped,terminal


def _public_focus(core,labels):
    """Closed diagnostic projection of the solver. Nothing emitted by default."""
    allowed_states={"screen_rejected","kinematic_candidate_only"}
    reasons={"reference_outside_frozen_joint_bounds","frozen_yaw_speed_alone_exceeds_limit",
        "frozen_endpoint_body_budget_infeasible","frozen_spline_body_budget_infeasible",
        "expert_fk_baseline_world_tcp_mismatch","no_nontrivial_lateral_redistribution",
        "one_continuation_failed_ik","frozen_measured_tcp_gate_failed",
        "candidate_failed_exact_all_axis_velocity_gate","needs independent collision and physical evidence"}
    require(isinstance(core,dict) and isinstance(core.get("state"),str) and core["state"] in allowed_states and core.get("release") is False,
            "invalid private kinematic reducer state")
    reason=core.get("reason")
    clean=dict(state=core["state"],reason=reason if isinstance(reason,str) and reason in reasons else
               "kinematic_descriptor_unavailable",candidate_found=core["state"]=="kinematic_candidate_only",
               collision_evidence=False,authorize_simulation_followup=False)
    for key in ("required_all_channel_limit","required_joint_limit"):
        if finite(core.get(key)):
            clean[key]=core[key]
    for key in ("expert_fd_focus","expert_fd_all_observable","candidate_fd_focus","candidate_fd_all_observable"):
        values=core.get(key) or {}
        chosen={k:values[k] for k in ("all_peak","joint_peak","joint_max_p95","p95","all_peak_action_tick")
                if finite(values.get(k))}
        if values.get("all_peak_channel") in labels:
            chosen["all_peak_channel"]=values["all_peak_channel"]
        if chosen:
            clean[key]=chosen
    for key in ("expert_fk_vs_measured","candidate_fk_vs_reference","candidate_fk_vs_measured"):
        values=core.get(key) or {}
        bounds={k:values[k] for k in ("per_hand_peak_m","per_wrist_peak_rad") if vector(values.get(k),2)}
        if bounds:
            clean[key]=bounds
    if type(core.get("expert_fk_coordinate_gate")) is bool:
        clean["expert_fk_coordinate_gate"]=core["expert_fk_coordinate_gate"]
    spline=core.get("spline") or {}
    if finite(spline.get("max_offset_m")):
        clean["spline_max_offset_m"]=spline["max_offset_m"]
    if type(spline.get("basis_solve_status")) is int:
        clean["spline_status_code"]=spline["basis_solve_status"]
    net=core.get("net_endpoint_test") or {}
    if type(net.get("possible")) is bool:
        clean["body_endpoint_feasible"]=net["possible"]
    if vector(net.get("additional_net_displacement_interval_m"),2):
        clean["body_endpoint_interval_m"]=net["additional_net_displacement_interval_m"]
    return clean


def read_paired_door_summary(root,job):
    """One fixed private benchmark artifact; no user-selected paths or parameters."""
    report,model,scoped,terminal=_read_verified(root,job)
    if not report["finger_targets_match"]:
        report["kinematic_screen"]=dict(state="finger_targets_unmatched",candidate_found=False)
        return report
    try:
        from .paired_door_focus_core import run_verified
    except ImportError:
        report["kinematic_screen"]=dict(state="cpu_dependencies_unavailable",candidate_found=False)
        return report
    try:
        focus=run_verified(model,scoped,terminal,job_id=FIXED_JOB)
        from benchmarks.b1k2026.evaluation.recovery_controller import NAMES
        report["kinematic_screen"]=_public_focus(focus,("body_vx","body_vy","body_wz",*NAMES))
    except (ValueError,RuntimeError,ArithmeticError):
        # Formation and transport succeeded; a reducer failure is not physics.
        # Do not echo raw solver messages or any internal rows.
        report["kinematic_screen"]=dict(state="numerical_check_unavailable",candidate_found=False)
    return report
