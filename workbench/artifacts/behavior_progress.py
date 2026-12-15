"""Behavior-level candidate diagnostics on measured motion and progress evidence.
No model intent, contact cause, or success threshold is inferred.
"""
import math
from collections import Counter

WINDOW=180
STRIDE=60
MAX_GAP=8
QUIET_XY=.035
QUIET_YAW=math.radians(5)
QUIET_EEF=.045
QUIET_ACTION=math.radians(3)
REVISIT_PATH=.22
REVISIT_RATIO=3.0
LIFT_MIN=.015
APPROACH_M=.35

def vec(x,n):
    return isinstance(x,(list,tuple)) and len(x)==n and all(type(v) in (int,float) and math.isfinite(v) for v in x)

def position(s,key,arm=None):
    if arm is not None:
        d=(s.get("eef") or {}).get(arm) or {}
    elif key=="base":
        d=s.get("robot_pose") or {}
    else:
        d=(s.get("targets") or {}).get(key) or {}
        if d.get("reference")!="object_origin":return None
    p=d.get("position")
    return p if vec(p,3) else None

def yaw(s):
    q=(s.get("robot_pose") or {}).get("quaternion")
    if not vec(q,4):return None
    x,y,z,w=q
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))

def path_stats(ps):
    if len(ps)<2:return None
    origin=ps[0];diam=max(math.dist(origin,p) for p in ps)
    path=sum(math.dist(a,b) for a,b in zip(ps,ps[1:]))
    net=math.dist(origin,ps[-1])
    # Reverse travel requires actual excursions, not merely jitter noise.
    return dict(path_m=path,net_m=net,span_from_start_m=diam,
        path_to_net=path/max(net,.02),max_segment_m=max(math.dist(a,b) for a,b in zip(ps,ps[1:])))

def complete(rows,start,end):
    ticks=[s["tick"] for s in rows]
    return bool(len(ticks)>=2 and ticks[0]<=start+MAX_GAP and ticks[-1]>=end-MAX_GAP
        and all(b-a<=MAX_GAP for a,b in zip(ticks,ticks[1:])))

def add_interval(out,ev):
    old=next((x for x in reversed(out) if x["kind"]==ev["kind"] and x.get("stage")==ev.get("stage")
         and x["evidence"].get("body")==ev["evidence"].get("body")),None)
    if old and ev["start_tick"]<=old["end_tick"]:
        old["end_tick"]=max(old["end_tick"],ev["end_tick"])
        old["duration_ticks"]=old["end_tick"]-old["start_tick"]
        old["evidence"]["windows"]+=1
        return
    ev["evidence"]["windows"]=1
    out.append(ev)

def diagnose(samples,event,coverage,*,success,steps,stage_bounds,legacy_transition_stream=False):
    """Describe motion patterns over fixed windows; no invented dense truth.
    Legacy transition logs record changes, but only actually sampled predicates
    are used for the operation result. Windows after observed toggle are excluded.
    """
    from bisect import bisect_left,bisect_right
    out=[];ticks=[s["tick"] for s in samples]
    observed=[s for s in samples if any(type(s["truth"].get(k)) is bool for k in ("open","inside","held","toggled_on","on_bar","near_microwave","near_countertop"))]
    if not observed:return out
    transitions=[]
    prev={}
    for s in observed:
        for k in ("open","inside","held","on_bar","toggled_on","near_microwave","near_countertop","cooked"):
            v=s["truth"].get(k)
            if type(v) is not bool:continue
            if k in prev and prev[k][1]!=v:transitions.append((prev[k][0],s["tick"],k))
            prev[k]=(s["tick"],v)
    toggle=next((s["tick"] for s in observed if s["truth"].get("toggled_on") is True),steps+1)
    end_max=min(steps,toggle-1)
    # Complete native successful stages can have intentional waits. Candidate
    # motion-pattern screening is restricted to unfinished full/stage outcomes.
    if success is False:
        for end in range(WINDOW,end_max+1,STRIDE):
            start=end-WINDOW
            rows=samples[bisect_left(ticks,start):bisect_right(ticks,end)]
            rows=[s for s in rows if vec(s.get("action"),23) and position(s,"base") is not None
                and all(position(s,None,arm) is not None for arm in ("left","right"))]
            if not complete(rows,start,end):continue
            stage=rows[-1].get("stage")
            if any(s.get("stage")!=stage for s in rows):continue
            # Exclude windows with observed state change, including uncertain
            # transition intervals spanning the window; do not backfill predicates.
            # For a verified change-only log, the recorded new value tick marks
            # the change observation, even when adjacent event records are far apart.
            if any((start<b<=end if legacy_transition_stream else a<end and b>start)
                   for a,b,k in transitions if k not in ("near_microwave","near_countertop")):continue
            if not any(s["tick"]<=start for s in observed) or not any(s["tick"]>=end for s in observed):continue
            base=path_stats([position(s,"base")[:2] for s in rows])
            arms={arm:path_stats([position(s,None,arm) for s in rows]) for arm in ("left","right")}
            yy=[yaw(s) for s in rows]
            if any(y is None for y in yy):continue
            yr=max(abs(math.atan2(math.sin(y-yy[0]),math.cos(y-yy[0]))) for y in yy)
            a=[s["action"] for s in rows]
            base_cmd=max(math.hypot(*v[:2]) for v in a);rot_cmd=max(abs(v[2]) for v in a)
            joint_span=max(max(v[j] for v in a)-min(v[j] for v in a) for j in (*range(3,14),*range(15,22)))
            coverage["behavior_idle"]+=1;coverage["behavior_oscillation"]+=1
            if (base["span_from_start_m"]<=QUIET_XY and yr<=QUIET_YAW
                and all(v["span_from_start_m"]<=QUIET_EEF for v in arms.values())
                and base_cmd<.1 and rot_cmd<.1 and joint_span<=QUIET_ACTION):
                add_interval(out,event("behavior_idle",rows[0]["tick"],rows[-1]["tick"],
                    dict(body="whole_body",base=base,arms=arms,yaw_span_rad=yr,base_command_max=base_cmd,
                        rotation_command_max=rot_cmd,joint_command_span_rad=joint_span,
                        samples=len(rows),note="low motion and low command variation in unfinished episode; intentional wait not excluded"),
                    confidence="candidate",stage=stage))
            # Recurrent measured end-effector/base travel, with limited displacement.
            # Do not label ordinary movement along a long arc as oscillation.
            for body,stats in [("base",base),*arms.items()]:
                if (stats["path_m"]>=REVISIT_PATH and stats["path_to_net"]>=REVISIT_RATIO
                    and stats["net_m"]<=.08 and stats["span_from_start_m"]<=.18
                    and stats["max_segment_m"]<=.10):
                    add_interval(out,event("behavior_oscillation",rows[0]["tick"],rows[-1]["tick"],
                        dict(body=body,**stats,samples=len(rows),
                             note="recurrent measured spatial motion with small net displacement; no operation transition recorded in window"),
                        confidence="candidate",stage=stage))
    # Terminal incomplete placement: independent of grasp truth. Require an
    # off-support observation, measured lift, approach to microwave and final
    # Inside=false. A lift alone is not proof of grasp.
    if success is False:
        off=None;support_seen=False
        for s in observed:
            support=s["truth"].get("on_bar")
            if support is True:support_seen=True
            elif support is False and support_seen:
                off=s;support_seen=False
        final=next((s for s in reversed(observed) if type(s["truth"].get("inside")) is bool),None)
        bag=[(s["tick"],p,position(s,"microwave")) for s in samples if (p:=position(s,"bag")) is not None]
        if off and final and bag:
            lift=max((p[2]-bag[0][1][2],t) for t,p,_ in bag)
            near=[(t,math.dist(p,m)) for t,p,m in bag if m is not None and t>=off["tick"]]
            if near and lift[0]>=LIFT_MIN:
                coverage["placement_attempt_unfinished"]+=1
                first_dist=near[0][1];closest=min(near,key=lambda x:x[1])
                approach=next((s["tick"] for s in observed if s["tick"]>=off["tick"] and s["truth"].get("near_microwave") is True),None)
                approach_evidence=approach is not None or closest[1]<APPROACH_M
                if final["truth"]["inside"] is False and final["tick"]>=steps-MAX_GAP and approach_evidence and first_dist-closest[1]>=.10:
                    out.append(event("placement_attempt_unfinished",closest[0],final["tick"],
                        dict(off_support_tick=off["tick"],max_lift_m=lift[0],max_lift_tick=lift[1],
                            initial_bag_microwave_origin_distance_m=first_dist,min_bag_microwave_origin_distance_m=closest[1],
                            min_distance_tick=closest[0],near_microwave_observed_tick=approach,last_inside=False,
                            note="bag left support, lifted and approached microwave, but terminal Inside=false; grasp, placement orientation and contact remain unverified"),
                        confidence="candidate",stage=None))
    return out
