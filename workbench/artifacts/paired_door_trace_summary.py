"""Fixed terminal Task40 paired-door diagnostic summary; not a trace endpoint."""
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import xml.etree.ElementTree as ET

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
URDF=Path("/nvme3/datasets/b1k2026-assets/data/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf")
JOINT_NAMES=tuple([f"torso_joint{i}" for i in range(1,5)]+[f"{side}_arm_joint{i}" for side in ("left","right") for i in range(1,8)])
CHANNELS=("body_vx","body_vy","body_wz",*JOINT_NAMES)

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
    except (OSError,ValueError,TypeError,KeyError,ImportError,ArithmeticError,ET.ParseError):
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


def _p95(values):
    ordered=sorted(values)
    require(bool(ordered) and all(map(finite,ordered)),"empty/nonfinite quantile")
    idx=.95*(len(ordered)-1)
    lo=math.floor(idx)
    hi=math.ceil(idx)
    return ordered[lo]+(idx-lo)*(ordered[hi]-ordered[lo])


def _phase_numbers(rows,expert,window,rated):
    lo,hi=window
    ratio=[[abs(v)/m for v,m in zip(r["base_velocity"]+r["joint_velocity"],rated)]
           for r in rows[lo:hi]]
    t,c=max(((t,c) for t,item in enumerate(ratio) for c in range(21)),
            key=lambda z:ratio[z[0]][z[1]])
    j,k=max(((t,c) for t,item in enumerate(ratio) for c in range(3,21)),
            key=lambda z:ratio[z[0]][z[1]])
    hands={}
    for idx,label in enumerate(("left","right")):
        val=[1000.*math.dist(actual["tcp"][idx][:3],ref["tcp"][idx][:3])
             for actual,ref in zip(rows,expert)]
        w=val[lo:hi]
        arg=max(range(len(val)),key=val.__getitem__)
        wa=max(range(len(w)),key=w.__getitem__)
        hands[label]=dict(full_peak_mm=val[arg],full_peak_tick=arg,
            full_peak_in_contact_window=lo<=arg<hi,
            in_window_p95_mm=_p95(w),in_window_peak_mm=w[wa],in_window_peak_tick=lo+wa)
    return dict(max_rated_21=ratio[t][c],max_rated_21_tick=lo+t,max_rated_21_channel=c,
                p95_rated_21=_p95([max(u) for u in ratio]),
                max_rated_joints=ratio[j][k],max_rated_joints_tick=lo+j,max_rated_joints_channel=k,
                p95_rated_joints=_p95([max(u[3:]) for u in ratio]),hands=hands)


def _receipt_matches(result,official):
    pairs=(("max_rated_21","all_channel_peak"),("p95_rated_21","all_channel_max_p95"),
           ("max_rated_joints","joint_peak"),("p95_rated_joints","joint_max_p95"))
    require(all(finite(official.get(b)) and abs(result[a]-official[b])<=1e-7 for a,b in pairs),
            "trace-derived speed does not match terminal summary")
    require(finite(official.get("peak_position_m")) and abs(max(x["full_peak_mm"] for x in
            result["hands"].values())-1000*official["peak_position_m"])<=1e-5,
            "trace-derived tracking peak does not match terminal summary")


def _rated_asset():
    fd=os.open(URDF,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as stream:
        st=os.fstat(stream.fileno())
        require(stat.S_ISREG(st.st_mode) and 0<st.st_size<=256*1024,"invalid fixed URDF size")
        raw=stream.read(256*1024+1)
    require(len(raw)<=256*1024 and hashlib.sha256(raw).hexdigest()==URDF_SHA,"fixed URDF identity changed")
    model=ET.fromstring(raw)
    velocities={}
    for joint in model.findall("joint"):
        name=joint.get("name")
        if name not in JOINT_NAMES:
            continue
        require(name not in velocities and joint.get("type")=="revolute","invalid rated joint")
        bound=joint.find("limit")
        require(bound is not None and bound.get("velocity") is not None,"missing rated joint speed")
        value=float(bound.get("velocity"))
        require(finite(value) and value>0,"invalid rated joint speed")
        velocities[name]=value
    require(set(velocities)==set(JOINT_NAMES),"incomplete fixed joint ratings")
    return (.75,.75,1.,*(velocities[k] for k in JOINT_NAMES))


def _read_verified(root,job):
    terminal=_checked("receipt_identity",_terminal,job)
    absolute_root=_checked("receipt_output_identity",lambda:Path(root).resolve(strict=True))
    canonical=absolute_root/"outputs"/"benchmarks"/"web"/FIXED_JOB
    if job.get("output")!=str(canonical):
        raise SummaryUnavailable("receipt_output_identity")
    groups=_checked("trace_schema",parse_bytes,_checked("trace_open",read_exact,root))
    rated=_checked("r1pro_asset",_rated_asset)
    window=terminal["pair"]["pull_window"]
    scoped={k:groups[k] for k in ("expert","primary","alternate")}
    measured={}
    for phase in ("primary","alternate"):
        measured[phase]=_checked("trace_numerics",_phase_numbers,scoped[phase],scoped["expert"],window,rated)
        _checked("receipt_consistency",_receipt_matches,measured[phase],terminal["results"][phase])
        for metric in ("max_rated_21_channel","max_rated_joints_channel"):
            measured[phase][metric]=CHANNELS[measured[phase][metric]]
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
    try:
        report["lateral_necessary_bound"]=_fixed_lateral_bound(
            scoped["expert"],rated,window,measured["primary"]["max_rated_21"])
    except (ValueError,TypeError,KeyError,ArithmeticError):
        report["lateral_necessary_bound"]=dict(state="fixed_inputs_unavailable",
                                                authorize_simulation_followup=False)
    try:
        report["post_contact_context"]=_archived_post_contact_context(scoped,window)
    except (ValueError,TypeError,KeyError,ArithmeticError):
        report["post_contact_context"]=dict(state="fixed_inputs_unavailable",
                                             authorize_simulation_followup=False)
    return report,scoped,terminal



# This auxiliary screen changes neither the frozen pair gate nor its score.
# All limits are aggregates for this one SHA-checked archived receipt.
_FROZEN_PULL = (197,395)
_PAD = 30
_DT = 1./30.
_GAIN = .10
_EPS = 1.e-8


def _body_fd_and_slope(previous,q,axis):
    dx,dy=q[0]-previous[0],q[1]-previous[1]
    yaw_delta=q[2]-previous[2]
    yaw_delta=math.atan2(math.sin(yaw_delta),math.cos(yaw_delta))
    half=.5*yaw_delta
    den=_DT*(math.sin(half)/half if abs(yaw_delta)>1.e-8 else 1.)
    angle=previous[2]+half
    c,s=math.cos(angle),math.sin(angle)
    ax,ay=axis
    return ((c*dx+s*dy)/den,(-s*dx+c*dy)/den,yaw_delta/_DT),(
        (c*ax+s*ay)/den,(-s*ax+c*ay)/den)


def _xy_step_interval(velocity,slope,limit):
    lo,hi=-math.inf,math.inf
    for v,k,b in zip(velocity,slope,limit):
        if abs(k)<=1.e-12:
            if abs(v)>b:
                return None
            continue
        ends=((-b-v)/k,(b-v)/k)
        lo=max(lo,min(ends))
        hi=min(hi,max(ends))
    return (lo,hi) if lo<=hi and finite(lo) and finite(hi) else None


def _closure_for_caps(fd,slopes,rated,pull,changed,focus_cap,outer_cap):
    # fd index i-1 is the velocity of the action ending at post-control tick i.
    lo,hi=pull
    first,last=changed
    step_lows,step_highs=[],[]
    bad={}
    for tick,(v,slope) in enumerate(zip(fd,slopes),1):
        cap=(focus_cap if lo<=tick<hi else outer_cap)+_EPS
        key=None
        if not first<=tick<=last:
            if any(abs(e)>rate*cap for e,rate in zip(v,rated)):
                key="unchanged_21_axis_ticks_above_limit"
        elif abs(v[2])>rated[2]*cap:
            key="frozen_yaw_ticks_above_limit"
        else:
            interval=_xy_step_interval(v[:2],slope,tuple(cap*m for m in rated[:2]))
            if interval is None:
                key="empty_xy_interval_ticks"
            else:
                l,h=interval
                step_lows.append(l);step_highs.append(h)
        if key:
            occurrence=bad.setdefault(key,dict(count=0,first_tick=tick))
            occurrence["count"]+=1
    bad_result=dict(blockers=bad,
                    variable_ticks=last-first+1,valid_increment_ticks=len(step_lows),
                    required_net_displacement_m=0.)
    if bad:
        return dict(bad_result,verdict="impossible_in_relaxation",net_interval_m=None)
    left,right=math.fsum(step_lows),math.fsum(step_highs)
    passes=left<=_EPS and right>=-_EPS
    return dict(bad_result,verdict="necessary_condition_only" if passes else "impossible_in_relaxation",
                net_interval_m=[left,right])


def _fixed_lateral_bound(expert,rated,window,primary_peak):
    """Body projection relaxation, not an IK, contact, or trajectory solver."""
    require(tuple(window)==_FROZEN_PULL and len(expert)==429 and len(rated)==21
            and all(finite(r) and r>0 for r in rated) and finite(primary_peak) and 0<primary_peak<=1,
            "invalid fixed lateral evidence")
    lo,hi=window
    a,b=lo-_PAD-1,hi+_PAD-1
    yaw=expert[lo-1]["q"][2]
    axis=(-math.sin(yaw),math.cos(yaw))
    fd,slopes,peaks=[],[],[]
    for src,row in zip(expert,expert[1:]):
        p,q=src["q"],row["q"]
        base,slope=_body_fd_and_slope(p,q,axis)
        estimate=base+tuple((y-x)/_DT for x,y in zip(p[3:],q[3:]))
        fd.append(estimate)
        slopes.append(slope)
        peaks.append(max(abs(u)/lim for u,lim in zip(estimate,rated)))
    focus=max(peaks[lo-1:hi-1])
    outside=max(max(peaks[:lo-1]),max(peaks[hi-1:]))
    outer=min(1.,max(focus,outside))
    physical_target=(1.-_GAIN)*primary_peak
    target=min(physical_target,(1.-_GAIN)*focus)
    standard=_closure_for_caps(fd,slopes,rated,(lo,hi),(a+1,b),target,outer)
    # Sensitivity check only: use a separately labelled stricter cap on the
    # already unscored part, preserving the original screen's decision rule.
    non_increasing_outside=_closure_for_caps(fd,slopes,rated,(lo,hi),(a+1,b),target,min(outer,outside))
    return dict(state="evaluated",scoring_window_ticks=[lo,hi],fixed_poststep_endpoints=[a,b],
                padding_ticks=_PAD,rated_target_drop_fraction=_GAIN,
                primary_native_rated_21_peak=primary_peak,expert_fd_contact_rated_21_peak=focus,
                required_contact_rated_21_limit=target,physical_comparator_only_limit=physical_target,
                outer_all_observable_rated_21_limit=outer,
                stricter_outside_rated_21_limit=min(outer,outside),
                original_caps=standard,no_increase_outside_baseline=non_increasing_outside,
                physical_comparator_only_caps=(standard if target==physical_target else
                    _closure_for_caps(fd,slopes,rated,(lo,hi),(a+1,b),physical_target,outer)),
                interpretation="necessary body-only relaxation; does not impose IK, clearance, offset bound or force",
                position_tolerance_unchanged_mm=15.,first_preactuation_reference_missing=True,
                authorize_simulation_followup=False)



# Selected in advance from the already reported common maximum at tick 422.
# Explicitly not a search over time shifts or a change in scored alignment.
_DIAGNOSTIC_ANCHOR=422
_DIAGNOSTIC_WINDOWS=(
    ("scored_contact",197,395),("early_post_contact",395,416),
    ("pre_anchor",416,422),("post_anchor",423,429),("local_including_anchor",416,429))
_LOCAL_WINDOW=(416,429)


def _nearest_switch(rows,anchor,lo,hi,kind,axis=None):
    def switched(a,b):
        if kind=="open":
            return a["open"]!=b["open"]
        x,y=a["finger_targets"][axis],b["finger_targets"][axis]
        return (x<0.)!=(y<0.) if kind=="closed_state_command" else abs(x-y)>1.e-6
    ticks=[i for i in range(lo,hi) if switched(rows[i-1],rows[i])]
    first=min(ticks,key=lambda t:(abs(t-anchor),t)) if ticks else None
    return dict(count=len(ticks),nearest_delta_ticks=None if first is None else first-anchor)


def _contact_counts(rows,lo,hi):
    value=[r["door_contact"] for r in rows[lo:hi]]
    return dict(known_true=sum(x is True for x in value),known_false=sum(x is False for x in value),
                unknown=sum(x is None for x in value))


def _local_door_events(rows,anchor,lo,hi):
    angle=[r["door_rad"] for r in rows[lo:hi]]
    excursion=[abs(rows[i]["door_rad"]-rows[i-1]["door_rad"]) for i in range(lo,hi)]
    peak=max(range(len(excursion)),key=excursion.__getitem__)
    return dict(door_angle_min_rad=min(angle),door_angle_max_rad=max(angle),
                door_angle_anchor_rad=rows[anchor]["door_rad"],door_angle_max_per_tick_change_rad=excursion[peak],
                door_angle_max_change_delta_ticks=peak+lo-anchor,open_at_anchor=rows[anchor]["open"],
                open_switch=_nearest_switch(rows,anchor,lo,hi,"open"),
                finger_switch={hand:{kind:_nearest_switch(rows,anchor,lo,hi,kind,k)
                    for kind in ("closed_state_command","value_change")} for k,hand in enumerate(("left","right"))},
                door_link_contact=_contact_counts(rows,lo,hi),door_link_contact_at_anchor=rows[anchor]["door_contact"],
                right_finger_closed_command_at_anchor=rows[anchor]["finger_targets"][1]<0.)


def _residual_positions(rows,expert,k):
    now=[1.e3*math.dist(r["tcp"][k][:3],e["tcp"][k][:3]) for r,e in zip(rows,expert)]
    previous=[None]+[1.e3*math.dist(rows[i]["tcp"][k][:3],expert[i-1]["tcp"][k][:3])
                     for i in range(1,len(rows))]
    return now,previous


def _lag_window(now,previous,lo,hi):
    n,p=now[lo:hi],previous[lo:hi]
    improve=[a-b for a,b in zip(n,p)]
    return dict(samples=hi-lo,scored_p95_mm=_p95(n),previous_ref_p95_mm=_p95(p),
                scored_peak_mm=max(n),previous_ref_peak_mm=max(p),
                mean_scored_minus_previous_ref_mm=math.fsum(improve)/(hi-lo),
                samples_previous_smaller_by_at_least_1mm=sum(x>=1. for x in improve),
                samples_previous_larger_by_at_least_1mm=sum(x<=-1. for x in improve))


def _archived_post_contact_context(scoped,window):
    anchor=_DIAGNOSTIC_ANCHOR
    lo,hi=_LOCAL_WINDOW
    require(tuple(window)==_FROZEN_PULL and all(len(scoped[k])==429 for k in
            ("expert","primary","alternate")),"unavailable fixed post-contact context")
    exp=scoped["expert"]
    events={k:_local_door_events(scoped[k],anchor,lo,hi) for k in ("expert","primary","alternate")}
    residuals={}
    reference_one_tick={}
    for i,hand in enumerate(("left","right")):
        motion=[None]+[1.e3*math.dist(previous["tcp"][i][:3],current["tcp"][i][:3])
                       for previous,current in zip(exp,exp[1:])]
        reference_one_tick[hand]=dict(anchor_mm=motion[anchor],
            windows_p95_mm={tag:_p95(motion[a:b]) for tag,a,b in _DIAGNOSTIC_WINDOWS})
    for phase in ("primary","alternate"):
        residuals[phase]={}
        for i,hand in enumerate(("left","right")):
            now,prior=_residual_positions(scoped[phase],exp,i)
            peak=max(range(len(now)),key=now.__getitem__)
            residuals[phase][hand]=dict(full_scored_peak_tick=peak,
                anchor_scored_mm=now[anchor],anchor_previous_ref_mm=prior[anchor],
                windows={tag:dict(_lag_window(now,prior,a,b),door_link_contact=_contact_counts(scoped[phase],a,b))
                    for tag,a,b in _DIAGNOSTIC_WINDOWS})
    distance=[1.e3*math.dist(a["tcp"][1][:3],b["tcp"][1][:3])
              for a,b in zip(scoped["primary"],scoped["alternate"])]
    both_peak=all(x["right"]["full_scored_peak_tick"]==anchor for x in residuals.values())
    return dict(state="evaluated",anchor_tick=anchor,local_window_ticks=[lo,hi],
                windows={tag:[a,b] for tag,a,b in _DIAGNOSTIC_WINDOWS},events=events,position_residuals=residuals,
                reference_tcp_displacement_over_prior_tick=reference_one_tick,
                primary_alternate_right_separation_anchor_mm=distance[anchor],
                primary_alternate_right_separation_local_p95_mm=_p95(distance[lo:hi]),
                both_scored_right_peaks_at_anchor=both_peak,
                reference_lag_diagnostic_ticks=-1,score_used_for_pair_verdict_unchanged=True,
                door_contact_semantics="right finger links versus door rigid link; unknown not counted false",
                gripper_semantics="logged gripper command only; does not show actual aperture",
                causal_attribution="not established by time adjacency",authorize_simulation_followup=False)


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
    report,scoped,terminal=_read_verified(root,job)
    if not report["finger_targets_match"]:
        report["kinematic_screen"]=dict(state="finger_targets_unmatched",candidate_found=False)
        return report
    try:
        from .paired_door_focus_core import run_verified
        from benchmarks.b1k2026.evaluation.recovery_controller import R1Kinematics,URDF_SHA as native
    except ImportError:
        report["kinematic_screen"]=dict(state="cpu_dependencies_unavailable",candidate_found=False)
        return report
    try:
        require(native==URDF_SHA,"numerical URDF definition disagrees")
        model=R1Kinematics()
        focus=run_verified(model,scoped,terminal,job_id=FIXED_JOB)
        report["kinematic_screen"]=_public_focus(focus,CHANNELS)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,ArithmeticError,ImportError):
        # Formation and transport succeeded; a reducer failure is not physics.
        # Do not echo raw solver messages or any internal rows.
        report["kinematic_screen"]=dict(state="numerical_check_unavailable",candidate_found=False)
    return report
