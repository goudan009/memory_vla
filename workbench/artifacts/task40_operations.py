"""Operation-level evidence over the existing Task40 flow and failure timeline."""
from collections import Counter
import hashlib
import json
from .failure_timeline import CONFIG, asdict, normalize_truth, vec
from .task40_door_attempts import analyze as door_analyze, RULE_FINGERPRINT as DOOR_RULE

SCHEMA = "task40-operation-mvp-v1"
TOLERANCE = 2  # alignment only; not a success threshold
RULE_FINGERPRINT = hashlib.sha256(json.dumps([SCHEMA, DOOR_RULE, CONFIG, TOLERANCE],
    sort_keys=True).encode()).hexdigest()
LABELS = {
    "prediction_deviation": "预测偏差（同刻预测目标）",
    "execution_anomaly": "执行异常（全回合）",
    "execution_in_operation": "操作窗内执行异常（共现）",
    "grasp_miss": "闭爪后未检出抓持",
    "placement_lost": "松爪后放置丢失",
    "physical_early_start": "实际提前启动（非策略意图）",
    "stage_miscut": "策略阶段误切",
    "no_retry_window": "短窗未见新闭爪或进展（候选）",
    "physical_recovery": "失败后物理目标恢复（非重试证明）",
}
STATES = ("confirmed", "candidate", "not_observed", "unknown", "not_applicable")
EXECUTION = {"tracking_stall", "joint_limit", "base_motion_blocked", "tracking_resistance",
             "tracking_lag", "contact_associated_blockage", "door_motion_stalled"}

def state(status="unknown", tick=None, evidence=None):
    return dict(status=status, tick=tick, evidence=evidence or [])

def event_ref(e):
    return {k:e.get(k) for k in ("event_id","kind","start_tick","end_tick","confidence","stage")}

def overlap(a,b):
    return (a["start_tick"] <= b["end_tick"]+TOLERANCE
            and a["end_tick"] >= b["start_tick"]-TOLERANCE)

def physical(flow,key):
    e=asdict(asdict(flow.get("events")).get(key))
    hit=asdict(e.get("first"))
    if e.get("status")=="observed":
        return state("confirmed",hit.get("tick"),[dict(signal=key,**hit)])
    return state("not_observed" if e.get("status")=="not_observed" else "unknown")

def symptom(events):
    observed=[e for e in events if e.get("confidence")=="observed"]
    chosen=observed or [e for e in events if e.get("confidence")=="candidate"]
    return (state("confirmed" if observed else "candidate",chosen[0]["start_tick"],
                  [event_ref(e) for e in chosen[:8]]) if chosen else state())

def bag_windows(rows,steps):
    windows=[]; active=None; last=None; prev=None
    counts=Counter()
    for r in rows:
        t=r["tick"]
        if type(t) is not int or not 1<=t<=steps or (last is not None and t<=last):
            raise ValueError("invalid operation ticks")
        z=normalize_truth(asdict(r.get("spatial_truth")).get("task40_interaction"))
        held=z["held"]
        if True in z["bag_held_by_arm"].values():held=True
        contiguous=last is not None and t==last+1
        counts["bag_held"]+=held is not None
        counts["inside"]+=z["inside"] is not None
        counts["early_start_truth"]+=all(z[k] is not None for k in ("inside","open","toggled_on"))
        counts["environment_action"]+=vec(r.get("action"),23)
        counts["joint_feedback"]+=bool(r.get("joint_positions"))
        if active and (not contiguous or held is None):
            active["end_reason"]="evidence_gap";active=None
        if held is True:
            if active is None:
                active=dict(operation="bag_grip",start_tick=t,end_tick=t,grip="native_bag_held",
                    onset="observed_edge" if contiguous and prev is False else "left_censored",
                    inside_tick=None,release_tick=None,end_reason="unknown")
                windows.append(active)
            active["end_tick"]=t
            if z["inside"] is True and active["inside_tick"] is None:active["inside_tick"]=t
        elif held is False and active:
            active.update(end_tick=t,release_tick=t,end_reason="released_inside" if z["inside"] is True
                else "released_outside" if z["inside"] is False else "release_location_unknown")
            active=None
        last,prev=t,held
    if active:active["end_reason"]="terminal" if last==steps else "trace_ends_early"
    return windows,dict(counts)

def analyze(rows, *, steps, flow, timeline=None, source=None):
    rows=list(rows);flow=asdict(flow);timeline=asdict(timeline)
    door=door_analyze(rows,steps=steps,timeline=timeline,source=source)
    bag,coverage=bag_windows(rows,steps)
    events=[e for e in timeline.get("events",[]) if type(e.get("start_tick")) is int
            and type(e.get("end_tick")) is int]
    labels={k:state() for k in LABELS}
    windows=[]
    for a in door["attempts"]:
        windows.append(dict(operation="door_grip",start_tick=a["start_tick"],end_tick=a["end_tick"],
            grip="microwave_object_not_handle",outcome=a["outcome"],door_extent=a["door_extent"],end_reason=a["end_reason"]))
    for c in door["close_proxies"]:
        windows.append(dict(operation="near_appliance_close",start_tick=c["tick"],
            end_tick=min(steps,c["last_edge_tick"]+CONFIG["attempt_observation_ticks"]),
            grip="candidate_not_handle",arm=c["arm"],outcome="unknown"))
    windows.extend(bag)
    misses=[]
    for e in events:
        if e.get("kind")!="grasp_attempt_failed":continue
        a=asdict(asdict(e.get("evidence")).get("attempt"));target=a.get("target")
        if target=="bag" and any(overlap(e,w) for w in bag):continue
        if target=="microwave":
            if any(overlap(e,w) for w in windows if w["operation"]=="door_grip"):continue
            e=dict(e,confidence="candidate")
        misses.append(e)
        windows.append(dict(operation="close_no_grip_candidate",start_tick=e["start_tick"],end_tick=e["end_tick"],
            grip="not_detected_in_observation_window",target=target,arm=a.get("arm"),source_event=e.get("event_id")))
    for key in ("placement_lost","closed_inside","early_start","ready_start"):
        hit=physical(flow,key)
        if type(hit["tick"]) is int:
            windows.append(dict(operation=key,start_tick=hit["tick"],end_tick=hit["tick"],outcome="native_event"))
    windows.sort(key=lambda w:(w["start_tick"],w["end_tick"],w["operation"]))
    execution=[e for e in events if e.get("kind") in EXECUTION]
    labels["execution_anomaly"]=symptom(execution)
    if labels["execution_anomaly"]["status"]=="unknown" and all(asdict(timeline.get("coverage")).get(k,0)>0 for k in ("tracking_stall","joint_limit")):
        labels["execution_anomaly"]=state("not_observed")
    labels["execution_in_operation"]=symptom([e for e in execution if any(overlap(e,w) for w in windows)])
    labels["grasp_miss"]=symptom(misses)
    labels["placement_lost"]=physical(flow,"placement_lost")
    labels["physical_early_start"]=physical(flow,"early_start")
    if labels["physical_early_start"]["status"]=="not_observed" and coverage.get("early_start_truth",0)!=steps:
        labels["physical_early_start"]=state()
    # Coverage of a local window cannot prove that a policy never retried.
    labels["no_retry_window"]=symptom([dict(e,confidence="candidate") for e in events if e.get("kind")=="no_retry_observed"])
    recovered=[]
    for e in events:
        rec=asdict(e.get("operation_recovery"));obs=asdict(e.get("recovery_observation"))
        t=rec.get("goal_observed_tick",obs.get("goal_observed_tick"))
        if type(t) is int and (rec.get("status")=="recovered" or e.get("recovered") is True):
            recovered.append(dict(signal="physical_goal_observed",tick=t,kind=e.get("kind"),source_event=e.get("event_id")))
    if recovered:labels["physical_recovery"]=state("confirmed",min(e["tick"] for e in recovered),recovered[:8])
    for i,w in enumerate(windows,1):
        w["operation_id"]=f"op{i:03d}"
        w["prediction_target_status"]="unknown"
        w["final_driver_setpoint_status"]="unknown"
        w["execution_evidence"]=[event_ref(e) for e in execution if overlap(e,w)][:8]
    # The older door detector can establish repeated microwave-object grips,
    # not exact handle contact or a confirmed policy retry.
    if door["retry_status"]=="confirmed":door["retry_status"]="candidate"
    for a in [*door["attempts"],door.get("first_attempt"),door.get("earliest_confirmed_grip")]:
        if a and a.get("reentry_from_previous")=="confirmed":a["reentry_from_previous"]="candidate"
    coverage.update(motion_rows=len(rows),timeline=bool(timeline),prediction_target=0,final_driver_setpoint=0)
    return dict(schema=SCHEMA,rule_fingerprint=RULE_FINGERPRINT,source=source or {},coverage=coverage,
        labels=labels,windows=windows[:40],windows_total=len(windows),doors=door,
        limitations=["Environment action is not independent final driver readback",
            "Exact object target / selected prediction row not joined to native tick",
            "Physical sequence is not policy intent; short-window absence is not proof of no retry",
            "Execution overlap is co-occurrence, not cause"])

def counts(items):
    valid=[r for r in items if r.get("valid") is True]
    result={k:Counter() for k in LABELS}
    for row in valid:
        labels=asdict(asdict(asdict(row.get("flow")).get("operation_mvp")).get("labels"))
        for k in LABELS:
            value=asdict(labels.get(k)).get("status","unknown")
            result[k][value if value in STATES else "unknown"]+=1
    return {k:{s:v[s] for s in STATES} for k,v in result.items()}
