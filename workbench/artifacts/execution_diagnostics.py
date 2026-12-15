"""Evidence-only Task40 execution diagnostics. No effect on scoring or control."""
import math
from collections import deque, Counter

MAX_GAP=8
WINDOW=15
BASE_COMMAND=0.15  # native normalized velocity command, not m/s
BASE_SPAN_M=0.01
YAW_SPAN_RAD=math.radians(2)
RECOVERY_WINDOW=90

def vec(v,n):
    return isinstance(v,(tuple,list)) and len(v)==n and all(type(x) in (int,float) and math.isfinite(x) for x in v)

def pose(s):
    p=s.get("robot_pose") or {}
    xyz,q=p.get("position"),p.get("quaternion")
    if not vec(xyz,3) or not vec(q,4) or abs(sum(x*x for x in q)-1)>0.002:return None
    x,y,z,w=q
    return xyz,math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))

def yaw_diff(a,b):
    return abs(math.atan2(math.sin(a-b),math.cos(a-b)))

def contacts(s):
    c=s.get("contacts")
    if not isinstance(c,dict) or c.get("available") is not True:return None
    rows=c.get("pairs")
    if not isinstance(rows,list):return None
    return {(r["robot_link"],r["other_link"]) for r in rows if isinstance(r,dict)
        and isinstance(r.get("robot_link"),str) and isinstance(r.get("other_link"),str)
        and r.get("kind")=="external"}

def base_motion(samples,event,coverage):
    out=[]
    for mode in ("translation","rotation"):
        history=deque();active=None;last=None
        for s in samples:
            a=s.get("action");p=pose(s);t=s["tick"]
            if not vec(a,23) or p is None:continue
            if mode=="translation":d=math.hypot(*a[:2])
            else:d=abs(a[2])
            if last is not None and (t-last>MAX_GAP or (history and s.get("stage")!=history[-1][3])):
                if active:out.append(active);active=None
                history.clear()
            last=t
            if mode=="translation":coverage["base_motion_blocked"]+=1
            if d<BASE_COMMAND:
                if active:out.append(active);active=None
                history.clear();continue
            history.append((t,p,d,s.get("stage"),a[:3]))
            while len(history)>1 and t-history[1][0]>=WINDOW:history.popleft()
            span=max((math.dist(x[1][0][:2],y[1][0][:2]) if mode=="translation" else yaw_diff(x[1][1],y[1][1])) for x in history for y in history)
            threshold=BASE_SPAN_M if mode=="translation" else YAW_SPAN_RAD
            first_cmd=history[0][4]
            consistent=(all(sum(x*y for x,y in zip(v[4][:2],first_cmd[:2]))>=0.5*v[2]*history[0][2] for v in history)
                        if mode=="translation" else all(v[4][2]*first_cmd[2]>0 for v in history))
            if t-history[0][0]>=WINDOW and span<=threshold and consistent:
                ev=dict(mode=mode,command_min=min(x[2] for x in history),measured_span=span,
                    span_unit="m" if mode=="translation" else "rad",samples=len(history),
                    command_reference="native normalized base velocity command",note="sustained nonzero command with little measured movement; not proof of collision")
                if active is None:active=event("base_motion_blocked",history[0][0],t,ev,stage=s.get("stage"))
                else:active["end_tick"]=t;active["duration_ticks"]=t-active["start_tick"]
            elif active:
                if span>threshold:active["recovered"]=True
                out.append(active);active=None
        if active:out.append(active)
    return out

def contact_overlap(samples,events,event,coverage):
    """Only identify concurrent repeated external contacts, never infer force or cause."""
    rows=[(s["tick"],c) for s in samples if (c:=contacts(s)) is not None]
    coverage["contact_associated_blockage"]=len(rows)
    out=[]
    for e in events:
        if e["kind"] not in ("tracking_stall","base_motion_blocked"):continue
        window=[(t,p) for t,p in rows if e["start_tick"]<=t<=e["end_tick"]]
        if len(window)<2:continue
        counts=Counter(p for _,pairs in window for p in pairs)
        for pair,n in counts.items():
            hits=[t for t,p in window if pair in p]
            # require a contiguous sampled run, not a pair of distant contacts
            run=[];best=[]
            for t,pairs in window:
                if pair not in pairs:
                    run=[];continue
                if run and t-run[-1]>MAX_GAP:run=[]
                run.append(t)
                if len(run)>len(best):best=run[:]
            if len(best)<2 or best[-1]-best[0]<WINDOW:continue
            group=e["evidence"].get("group")
            link=pair[0].rsplit("/",1)[-1]
            # Only arm-matched contacts qualify for arm stalls. Base link contact
            # is intentionally restricted to base/wheel names; unknown excluded.
            if e["kind"]=="base_motion_blocked":
                if not any(k in link.lower() for k in ("base","wheel")):continue
            elif group in ("left_arm","right_arm"):
                if not link.startswith(group.split("_")[0]+"_"):continue
            elif group=="torso":
                if "torso" not in link.lower():continue
            else:continue
            out.append(event("contact_associated_blockage",best[0],best[-1],
                dict(robot_link=pair[0],other_link=pair[1],contact_samples=len(best),window_samples=len(window),
                    motion_kind=e["kind"],motion_start_tick=e["start_tick"],motion_end_tick=e["end_tick"],
                    note="measured external contact co-occurs with motion discrepancy; causal collision not established"),
                confidence="candidate",stage=e.get("stage")))
    return out

def door_attempts(samples, event, coverage):
    """Native microwave-grasp intervals and door angle plateaus.

    Explicit native stage or physical bag-inside predicate selects direction;
    exact handle contact, torque and controller intention are not inferred.
    """
    out=[];active={};last={}
    for s in samples:
        t=s["tick"];z=s["truth"];stage=s.get("stage")
        values=z.get("microwave_held_by_arm") or {}
        direction=("open" if stage=="task040_8f4e844fcf43" else "close" if stage=="task040_ffd654eaff30"
            else "close" if z.get("inside") is True else "open" if z.get("inside") is False and z.get("open") is False else None)
        for arm in ("left","right"):
            held=values.get(arm);old=active.get(arm)
            if old and t-last[arm]>MAX_GAP:
                active.pop(arm);old=None
            if held is None:continue
            last[arm]=t
            if held is True:
                if old is None:
                    if direction is None or z.get("open") is not (direction=="close"):continue
                    old=dict(start=t,direction=direction,stage=stage,samples=[],goal=False,plateau=None,progress=False)
                    active[arm]=old
                wanted=old["direction"]=="open"
                old["goal"]|=z.get("open") is wanted
                angle=z.get("door_angle_rad")
                a=s.get("action");q=s.get("q")
                if type(angle) in (int,float) and math.isfinite(angle):
                    if old["samples"] and t-old["samples"][-1][0]>MAX_GAP:
                        old["samples"].clear();old["progress"]=False
                        if old["plateau"]:out.append(old["plateau"]);old["plateau"]=None
                    old["samples"].append((t,angle,list(a[7:14] if arm=="left" else a[15:22]) if vec(a,23) else None))
                    initial=old.setdefault("initial_angle",angle)
                    if abs(angle-initial)>=math.radians(3):old["progress"]=True
                    window=[v for v in old["samples"] if t-v[0]<=WINDOW+MAX_GAP]
                    if old["plateau"] and (old["goal"] or abs(angle-old["plateau"]["evidence"]["last_angle_rad"])>math.radians(1)):
                        old["plateau"]["recovered"]=True if old["goal"] else None
                        out.append(old["plateau"]);old["plateau"]=None
                    if len(window)<2 or t-window[0][0]<WINDOW:continue
                    coverage["door_motion_stalled"]+=1
                    span=max(v[1] for v in window)-min(v[1] for v in window)
                    commands=[v[2] for v in window]
                    if not all(v is not None for v in commands):continue
                    cmd_span=max(max(v[j] for v in commands)-min(v[j] for v in commands) for j in range(7))
                    if old["progress"] and not old["goal"] and span<=math.radians(1) and cmd_span>=math.radians(2):
                        evidence=dict(arm=arm,direction=old["direction"],initial_angle_rad=initial,last_angle_rad=angle,
                            angle_span_rad=span,arm_command_span_rad=cmd_span,samples=len(window),
                            note="native microwave-object grasp, prior door motion, then plateau while arm targets change; not proof of handle contact or collision")
                        if old["plateau"] is None:
                            old["plateau"]=event("door_motion_stalled",window[0][0],t,evidence,confidence="candidate",stage=stage)
                        else:
                            old["plateau"]["end_tick"]=t;old["plateau"]["duration_ticks"]=t-old["plateau"]["start_tick"]
                    elif old["plateau"]:
                        out.append(old["plateau"]);old["plateau"]=None
            elif old:
                if old["plateau"]:out.append(old["plateau"])
                wanted=old["direction"]=="open"
                if old["direction"]=="close" and type(z.get("open")) is bool:
                    coverage["door_close_unfinished"]+=1
                    if not old["goal"] and z["open"] is not wanted:
                        out.append(event("door_close_unfinished",old["start"],t,
                            dict(arm=arm,truth=z,note="microwave-object grasp ended while door remained open; intended closing inferred from explicit stage or bag inside"),
                            confidence="candidate",stage=old["stage"]))
                active.pop(arm)
    for old in active.values():
        if old["plateau"]:out.append(old["plateau"])
    return out


def execution_milestones(samples, event, coverage):
    """Measured predicate transitions, not inferred policy stages or navigation goals."""
    keys=("open","held","inside","toggled_on","on_bar","near_microwave","near_countertop","cooked")
    previous={}; milestones=[];out=[]
    names={("open",True):"door_opened",("open",False):"door_closed",
           ("held",True):"bag_grasped",("held",False):"bag_released",
           ("inside",True):"bag_entered_microwave",("inside",False):"bag_left_microwave",
           ("toggled_on",True):"microwave_started",("toggled_on",False):"microwave_stopped",
           ("on_bar",False):"bag_left_support",("on_bar",True):"bag_on_support",
           ("near_microwave",True):"near_microwave",("near_microwave",False):"left_microwave_region",
           ("near_countertop",True):"near_countertop",("near_countertop",False):"left_countertop_region",
           ("cooked",True):"popcorn_cooked",("cooked",False):"cooked_state_lost"}
    for s in samples:
        z=s["truth"];t=s["tick"]
        for k in keys:
            v=z.get(k)
            if type(v) is not bool:continue
            old=previous.get(k);previous[k]=(t,v)
            if old is None:
                milestones.append(dict(tick=t,kind="initial_state",predicate=k,value=v,stage=s.get("stage")))
                continue
            if k=="open" and type(z.get("inside")) is bool:coverage["door_closed_before_placement"]+=1
            if k=="inside":coverage["placement_lost"]+=1
            if old[1]==v:continue
            milestones.append(dict(tick=t,kind=names[(k,v)],transition_interval=[old[0],t],
                stage=s.get("stage"),truth={kk:z.get(kk) for kk in keys}))
            if k=="open" and v is False and z.get("inside") is False:
                out.append(event("door_closed_before_placement",t,t,
                    dict(transition_interval=[old[0],t],truth=z,note="door closed while bag outside; could be deliberate repositioning"),
                    confidence="candidate",stage=s.get("stage")))
            if k=="inside" and v is False:
                out.append(event("placement_lost",t,t,dict(transition_interval=[old[0],t],truth=z),
                    confidence="observed",stage=s.get("stage")))
    return milestones,out

def recovery_observations(samples,events,coverage):
    """Track subsequent verified goal state for recoverable events.
    Missing windows are unknown; a recovery is not necessarily a new attempt."""
    goals={"release_outside":("held",True),"placement_lost":("inside",True),
           "door_closed_before_placement":("open",True),"door_open_unfinished":("open",True),
           "door_close_unfinished":("open",False)}
    results=[]
    for e in events:
        if e["kind"]=="door_motion_stalled":key,target="open",e["evidence"]["direction"]=="open"
        elif e["kind"] in goals:key,target=goals[e["kind"]]
        else:continue
        start=e["end_tick"];end=start+RECOVERY_WINDOW
        values=[(s["tick"],s["truth"].get(key)) for s in samples
            if start<s["tick"]<=end and type(s["truth"].get(key)) is bool
            and (e.get("stage") in (None,"toggle","toggle_candidate") or s.get("stage")==e.get("stage"))]
        hit=next((t for t,v in values if v==target),None)
        complete=bool(values and values[0][0]<=start+MAX_GAP and values[-1][0]>=end-MAX_GAP
                      and all(b[0]-a[0]<=MAX_GAP for a,b in zip(values,values[1:])))
        status="recovered" if hit is not None else "not_recovered_in_window" if complete else "unknown"
        if status!="unknown":coverage["operation_recovery"]+=1
        e["operation_recovery"]=dict(status=status,goal_predicate=key,goal_value=target,goal_observed_tick=hit,
            last_observed_tick=values[-1][0] if values else None,window_ticks=RECOVERY_WINDOW,
            note="physical goal recovery only; not evidence of a distinct retry")
        results.append(dict(kind=e["kind"],event_tick=start,**e["operation_recovery"]))
    return results
