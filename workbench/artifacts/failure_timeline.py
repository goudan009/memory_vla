"""Versioned, read-only failure event analysis over verified native control ticks.

A detector describes observed behavior, not a model's intent or a collision cause.
No simulator steps, policy input, score changes, or fabricated missing evidence.
"""
import math
from collections import Counter, defaultdict, deque

SCHEMA = "failure-timeline-v6"
# Provisional engineering detection thresholds; versioned, not task success criteria.
CONFIG = dict(tracking_error_deg=5.0, stationary_span_deg=1.0,
              stall_window_ticks=15, max_state_gap_ticks=8, limit_tolerance_deg=0.1,
              tracking_candidate_error_deg=2.5, tracking_candidate_window_ticks=24,
              tracking_candidate_support_fraction=0.75, tracking_candidate_stationary_span_deg=2.0,
              gripper_closed_command=-0.5, attempt_observation_ticks=30,
              retry_observation_ticks=90, button_proximity_m=0.08,
              microwave_origin_proximity_m=0.25, bag_origin_proximity_m=0.12)
KINDS = ("tracking_stall", "joint_limit", "joint_command_limit", "configuration_novelty", "grasp_attempt_failed",
         "door_open_unfinished", "stage_unfinished", "release_outside", "premature_toggle",
         "premature_button_approach", "no_retry_observed", "base_motion_blocked",
         "contact_associated_blockage", "door_closed_before_placement", "placement_lost",
         "door_motion_stalled", "door_close_unfinished", "behavior_idle", "behavior_oscillation", "placement_attempt_unfinished",
         "tracking_resistance", "tracking_lag")
CATEGORY = dict(tracking_stall="motion",joint_limit="motion",joint_command_limit="motion",configuration_novelty="motion",
    grasp_attempt_failed="interaction",door_open_unfinished="interaction",stage_unfinished="interaction",
    release_outside="interaction",premature_toggle="task_logic",
    premature_button_approach="task_logic",no_retry_observed="recovery",
    base_motion_blocked="motion",contact_associated_blockage="motion",
    door_closed_before_placement="task_logic",placement_lost="interaction",
    door_motion_stalled="interaction",door_close_unfinished="interaction",
    behavior_idle="motion",behavior_oscillation="motion",placement_attempt_unfinished="interaction",
    tracking_resistance="motion",tracking_lag="motion")


def number(x):
    return type(x) in (int,float) and math.isfinite(x)


def action_mux_markers(records, *, steps):
    """Build informational playback markers from ordered client application rows."""
    groups = {"base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"}
    previous_source = dict.fromkeys(groups, "MODEL")
    previous_unload = dict.fromkeys(("left_arm", "right_arm"), "IDLE")
    previous_tick = 0
    sequences = {}
    markers = []
    for row in records:
        tick = row.get("control_tick")
        seq = row.get("tick")
        connection = row.get("connection_id")
        source = row.get("source")
        if (type(tick) is not int or not previous_tick < tick <= steps
                or type(seq) is not int or seq < 1 or row.get("applied_tick") != seq
                or not isinstance(connection, str) or not connection
                or not isinstance(source, dict) or set(source) != groups
                or any(value not in ("MODEL", "CODE", "HUMAN") for value in source.values())):
            raise ValueError("invalid or out-of-order Action Mux application row")
        if connection in sequences and seq != sequences[connection] + 1:
            raise ValueError("missing or out-of-order Action Mux sequence")
        sequences[connection] = seq
        previous_tick = tick
        changed = {group: value for group, value in source.items() if previous_source[group] != value}
        if changed:
            label = ", ".join(group + " " + value for group, value in sorted(changed.items()))
            markers.append(dict(kind="Action Mux " + label, tick=tick,
                                connection_id=connection, applied_tick=seq,
                                source=dict(source), rule_reason=row.get("rule_reason")))
        previous_source = dict(source)
        detail = row.get("rule_detail")
        states = detail.get("unload_state") if isinstance(detail, dict) else None
        if isinstance(states, dict):
            for group in previous_unload:
                state = states.get(group)
                if state not in ("IDLE", "UNLOADING", "COOLDOWN"):
                    raise ValueError("invalid Action Mux unload state")
                if state != previous_unload[group]:
                    markers.append(dict(kind="Action Mux " + group + " " + state,
                        tick=tick, connection_id=connection, applied_tick=seq,
                        rule_detail=detail))
                previous_unload[group] = state
        if row.get("clear_te") is True:
            completed = row.get("clear_te_status") == "completed"
            markers.append(dict(kind="Action Mux TE cleared" if completed else "Action Mux TE clear requested",
                                tick=tick, connection_id=connection, applied_tick=seq,
                                clear_te_status=row.get("clear_te_status", "unconfirmed")))
    return markers


def vec(x,n):
    return isinstance(x,(list,tuple)) and len(x)==n and all(number(v) for v in x)


def asdict(x):
    return x if isinstance(x,dict) else {}


def bool_or_none(x):
    return x if type(x) is bool else None


def normalize_truth(x):
    x=asdict(x)
    out={k:bool_or_none(x.get(k)) for k in ("open","inside","on_bar","toggled_on","held","near_microwave","near_countertop","cooked")}
    if x.get("grasp_unknown") is True and out["held"] is not True:
        out["held"]=None
    for key in ("bag_held_by_arm","microwave_held_by_arm"):
        out[key]={k:bool_or_none(v) for k,v in asdict(x.get(key)).items()}
    for key in ("door_angle_rad","door_fraction"):
        out[key]=x.get(key) if number(x.get(key)) else None
    return out


def legacy_truth(row):
    if row.get("legacy_task_progress_status")!="recorded":
        return {}
    c={x.get("label"):x.get("satisfied") for x in row.get("legacy_task_checks",[])
       if isinstance(x,dict)}
    keys={"open":"microwave_opened","inside":"popcorn_bag_in_microwave",
          "toggled_on":"microwave_turned_on"}
    if not all(k in c for k in keys.values()):
        return {}
    out={key:bool_or_none(c.get(src)) for key,src in keys.items()}
    for dst,src in (("near_microwave","robot_near_microwave"),("near_countertop","robot_near_countertop"),("cooked","popcorn_cooked")):
        if type(c.get(src)) is bool:out[dst]=c[src]
    if type(c.get("popcorn_bag_picked_up")) is bool:
        out["on_bar"]=not c["popcorn_bag_picked_up"]
    return out


def distance(sample, arm, key):
    e=asdict(asdict(sample.get("eef")).get(arm)).get("position")
    target=asdict(asdict(sample.get("targets")).get(key))
    p=target.get("position")
    # A button requires a recorded simulator marker, not an object origin.
    if key=="toggle_marker" and target.get("reference")!="simulator_toggle_marker":
        return None
    if key!="toggle_marker" and target.get("reference")!="object_origin":
        return None
    return math.dist(e,p) if vec(e,3) and vec(p,3) else None


def event(kind,start,end,evidence,*,confidence="observed",stage=None,recovery=None):
    return dict(kind=kind,category=CATEGORY[kind],start_tick=start,end_tick=end,
                duration_ticks=end-start,confidence=confidence,stage=stage,
                severity="warning" if kind in ("joint_command_limit","configuration_novelty") else "error",
                evidence=evidence,recovered=recovery)


def motion_events(samples, controls, provenance, coverage):
    events=[]
    if not controls:
        return events
    gap=CONFIG["max_state_gap_ticks"]
    win=CONFIG["stall_window_ticks"]
    angles=[c for c in controls if c.get("kind")=="angle" and len(c.get("state_indices",[]))==1]
    coverage["joint_limit"]=sum(vec(s.get("q"),28) and vec(s.get("action"),23) for s in samples)
    coverage["joint_command_limit"]=coverage["joint_limit"]
    coverage["tracking_stall"]=coverage["joint_limit"]
    paired=[s for s in samples if vec(s.get("q"),28) and vec(s.get("action"),23)]
    for c in angles:
        j=c["state_indices"][0]; i=c["index"]
        history=deque(); last=None; active=None; limit_runs={}
        for s in paired:
            t=s["tick"]; q=s["q"]; a=s["action"]
            if last is not None and t-last>gap:
                if active: events.append(active); active=None
                events.extend(limit_runs.values()); limit_runs.clear()
                history.clear()
            last=t
            actual,cmd=math.degrees(q[j]),math.degrees(a[i])
            # A target beyond the mechanical stop is not a collision by itself.
            effective=min(c["upper"],max(c["lower"],cmd))
            err=abs(effective-actual)
            evidence=dict(joint=c["id"],group=c["group"],mapping=provenance,
                          command_deg=cmd,actual_deg=actual,error_deg=abs(cmd-actual),
                          effective_command_deg=effective,effective_tracking_error_deg=err,
                          lower_deg=c["lower"],upper_deg=c["upper"])
            excess=max(0,c["lower"]-actual,actual-c["upper"])
            cmd_excess=max(0,c["lower"]-cmd,cmd-c["upper"])
            for kind,amount,field in (("joint_limit",excess,"actual_excess_deg"),
                                      ("joint_command_limit",cmd_excess,"command_excess_deg")):
                run=limit_runs.get(kind)
                if amount>CONFIG["limit_tolerance_deg"]:
                    ev=dict(evidence,actual_excess_deg=excess,command_excess_deg=cmd_excess)
                    if run is None:
                        limit_runs[kind]=event(kind,t,t,ev,stage=s.get("stage"))
                    else:
                        run["end_tick"]=t
                        run["duration_ticks"]=t-run["start_tick"]
                        if amount>run["evidence"][field]:
                            run["evidence"]=ev
                elif run is not None:
                    run["recovered"]=True
                    events.append(limit_runs.pop(kind))
            if err<CONFIG["tracking_error_deg"]:
                history.clear()
                if active:
                    active["recovered"]=True; events.append(active); active=None
                continue
            history.append((t,actual,err,cmd))
            while len(history)>1 and t-history[1][0]>=win:
                history.popleft()
            stable=(t-history[0][0]>=win and
                    max(x[1] for x in history)-min(x[1] for x in history)<=CONFIG["stationary_span_deg"])
            if stable:
                ev=dict(evidence,observed_actual_span_deg=max(x[1] for x in history)-min(x[1] for x in history),
                        peak_error_deg=max(x[2] for x in history),sample_count=len(history),
                        reason="persistent command/state discrepancy with little measured joint motion; collision not established")
                if active is None:
                    active=event("tracking_stall",history[0][0],t,ev,stage=s.get("stage"))
                else:
                    active["end_tick"]=t
                    if ev["peak_error_deg"]>active["evidence"]["peak_error_deg"]:
                        active["evidence"]=ev
                active["duration_ticks"]=t-active["start_tick"]
            elif active:
                # Motion resumed but tracking error may remain: no recovery claim.
                events.append(active); active=None
        if active:events.append(active)
        events.extend(limit_runs.values())
    return events


def graded_tracking_events(samples, controls, provenance, coverage, strong_events):
    """Preserve strong stall rule; screen persistent same-direction smaller
    discrepancies separately. Moving discrepancy does not mean a jam.
    A window is eligible only with contiguous paired command/state samples.
    Thresholds are provisional engineering values, not calibrated collision labels.
    """
    if not controls:return []
    paired=[s for s in samples if vec(s.get("q"),28) and vec(s.get("action"),23)]
    out=[]
    win=CONFIG["tracking_candidate_window_ticks"]
    gap=CONFIG["max_state_gap_ticks"]
    threshold=CONFIG["tracking_candidate_error_deg"]
    fraction=CONFIG["tracking_candidate_support_fraction"]
    for c in controls:
        if c.get("kind")!="angle" or len(c.get("state_indices",[]))!=1:continue
        j=c["state_indices"][0];i=c["index"]
        hist=deque();active=None;last=None;stage=None
        for s in paired:
            t=s["tick"];st=s.get("stage")
            if last is not None and (t-last>gap or st!=stage):
                if active:out.append(active);active=None
                hist.clear()
            last=t;stage=st
            q=math.degrees(s["q"][j]);cmd=math.degrees(s["action"][i])
            a=min(c["upper"],max(c["lower"],cmd));err=a-q
            hist.append((t,q,a,err))
            while len(hist)>1 and t-hist[1][0]>=win:hist.popleft()
            if len(hist)<4 or t-hist[0][0]<win:continue
            coverage["tracking_resistance"]+=1;coverage["tracking_lag"]+=1
            n=len(hist)
            pos=sum(v[3]>=threshold for v in hist)
            neg=sum(v[3]<=-threshold for v in hist)
            support=max(pos,neg)/n
            # Require a persistent direction, not alternating transient errors.
            span=max(v[1] for v in hist)-min(v[1] for v in hist)
            if support<fraction:
                if active:out.append(active);active=None
                continue
            kind="tracking_resistance" if span<=CONFIG["tracking_candidate_stationary_span_deg"] else "tracking_lag"
            errors=sorted(abs(v[3]) for v in hist)
            peak=max(hist,key=lambda v:abs(v[3]))
            ev=dict(joint=c["id"],group=c["group"],mapping=provenance,window_start_tick=hist[0][0],
                window_end_tick=t,window_samples=n,median_error_deg=errors[n//2],
                peak_error_deg=abs(peak[3]),peak_tick=peak[0],actual_deg=peak[1],
                effective_command_deg=peak[2],observed_actual_span_deg=span,
                command_span_deg=max(v[2] for v in hist)-min(v[2] for v in hist),
                same_direction_support_fraction=support,
                note=("persistent discrepancy with little actual joint movement; possible partial obstruction, not proof of collision"
                      if kind=="tracking_resistance" else
                      "persistent discrepancy while joint is moving; controller lag, dynamic interaction or obstruction remain possible"))
            if active and (active["kind"]!=kind or hist[0][0]>active["end_tick"]):
                out.append(active);active=None
            if active is None:
                active=event(kind,hist[0][0],t,ev,confidence="candidate",stage=st)
            else:
                active["end_tick"]=t;active["duration_ticks"]=t-active["start_tick"]
                if ev["median_error_deg"]>active["evidence"]["median_error_deg"]:active["evidence"]=ev
        if active:out.append(active)
    # Strong and graded detections of the same joint are not independent.
    # Retain broader intervals; flag overlaps and omit fully subsumed events.
    result=[]
    for e in out:
        overlap=[x for x in strong_events if x["kind"]=="tracking_stall" and x["evidence"].get("joint")==e["evidence"]["joint"]
                 and x["start_tick"]<=e["end_tick"] and x["end_tick"]>=e["start_tick"]]
        if any(x["start_tick"]<=e["start_tick"] and x["end_tick"]>=e["end_tick"] for x in overlap):continue
        e["evidence"]["overlapping_strong_stall_intervals"]=[[x["start_tick"],x["end_tick"]] for x in overlap]
        result.append(e)
    return result


def retry_motion(rows, arm, controls):
    """Describe motion after a miss, not the policy's intention."""
    if not controls:return {"status":"unknown","reason":"verified joint mapping unavailable"}
    group=arm+"_arm"
    channels=[c for c in controls if c.get("group")==group and c.get("kind")=="angle"]
    paired=[s for s in rows if vec(s.get("q"),28) and vec(s.get("action"),23)]
    if not channels or len(paired)<2 or paired[0]["tick"]>rows[0]["tick"]+CONFIG["max_state_gap_ticks"] or paired[-1]["tick"]<rows[-1]["tick"]-CONFIG["max_state_gap_ticks"] or any(b["tick"]-a["tick"]>CONFIG["max_state_gap_ticks"] for a,b in zip(paired,paired[1:])):
        return {"status":"unknown","reason":"insufficient paired command/state coverage"}
    cmd_span=actual_span=peak_error=0.
    for c in channels:
        i,j=c["index"],c["state_indices"][0]
        q=[math.degrees(s["q"][j]) for s in paired]
        a=[math.degrees(s["action"][i]) for s in paired]
        clipped=[min(c["upper"],max(c["lower"],v)) for v in a]
        cmd_span=max(cmd_span,max(a)-min(a))
        actual_span=max(actual_span,max(q)-min(q))
        peak_error=max(peak_error,max(abs(x-y) for x,y in zip(q,clipped)))
    quiet=CONFIG["stationary_span_deg"]
    status=("arm_command_and_state_quiet" if cmd_span<=quiet and actual_span<=quiet and peak_error<CONFIG["tracking_error_deg"]
            else "arm_tracking_discrepancy" if actual_span<=quiet and peak_error>=CONFIG["tracking_error_deg"]
            else "arm_motion_observed" if actual_span>quiet else "arm_motion_uncertain")
    return dict(status=status,arm_command_span_deg=cmd_span,arm_actual_span_deg=actual_span,
                peak_effective_tracking_error_deg=peak_error,samples=len(paired),
                note="arm-only measured behavior, not proof of whole-body inactivity or collision")


def interaction_events(samples, stage_bounds, coverage, controls=None):
    events=[]; prev=None; prev_button={}; prev_gripper={}; attempts=[]
    last_toggle=None; last_held=None; microwave_grasp=None; microwave_opened=False
    open_seen=False; closed_seen=False; inside_seen=False
    last_button_entry={}
    for s in samples:
        t=s["tick"]; z=normalize_truth(s.get("truth")); s["truth"]=z
        open_seen |= z["open"] is True
        closed_seen |= z["open"] is False
        inside_seen |= z["inside"] is True
        coverage["premature_toggle"]+=int(z["toggled_on"] is not None and z["inside"] is not None and z["open"] is not None)
        coverage["release_outside"]+=int(z["held"] is not None and z["inside"] is not None)
        if z["toggled_on"] is not None:
            if last_toggle and last_toggle[1]["toggled_on"] is False and z["toggled_on"] is True:
                bad=[k for k,v in (("bag_not_inside",z["inside"] is False),
                    ("door_open",z["open"] is True),("bag_still_held",z["held"] is True)) if v]
                if bad:
                    events.append(event("premature_toggle",t,t,dict(previous_tick=last_toggle[0],
                        transition_interval=[last_toggle[0],t],unmet=bad,truth=z,
                        observed_open_before_or_at_toggle=open_seen,
                        observed_closed_before_or_at_toggle=closed_seen,
                        observed_bag_inside_before_or_at_toggle=inside_seen),stage=s.get("stage") or "toggle"))
            last_toggle=(t,z)
        if z["held"] is not None:
            if last_held and last_held[1]["held"] is True and z["held"] is False and z["inside"] is False:
                events.append(event("release_outside",t,t,dict(previous_tick=last_held[0],
                    transition_interval=[last_held[0],t],truth=z,previous_truth=last_held[1]),stage=s.get("stage")))
            last_held=(t,z)
        mg=list(z["microwave_held_by_arm"].values())
        if True in mg:
            if microwave_grasp is None:
                microwave_grasp=(t,z)
                microwave_opened=z["open"] is True
            elif z["open"] is True:
                microwave_opened=True
        elif mg and all(v is False for v in mg) and microwave_grasp:
            if z["open"] is not None:
                coverage["door_open_unfinished"]+=1
                if z["open"] is False and not microwave_opened and microwave_grasp[1]["open"] is False:
                    events.append(event("door_open_unfinished",microwave_grasp[0],t,
                        dict(initial_truth=microwave_grasp[1],final_truth=z,
                             reference="microwave-object grasp ended with native Open false; exact handle contact not measured"),
                        stage=s.get("stage")))
            microwave_grasp=None;microwave_opened=False
        for arm,i in (("left",14),("right",22)):
            d=distance(s,arm,"toggle_marker")
            if d is not None:
                if z["inside"] is not None:
                    coverage["premature_button_approach"]+=1
                old=prev_button.get(arm)
                if (old is not None and 0<t-old[0]<=CONFIG["max_state_gap_ticks"]
                        and old[1]>CONFIG["button_proximity_m"]>=d and z["inside"] is False):
                    # Proximity is a hypothesis, never evidence of actual pressing.
                    if t-last_button_entry.get(arm,-1000)>CONFIG["attempt_observation_ticks"]:
                        events.append(event("premature_button_approach",t,t,dict(arm=arm,
                            distance_m=d,prior_distance_m=old[1],previous_tick=old[0],truth=z,
                            marker=asdict(s.get("targets")).get("toggle_marker"),
                            eef=asdict(s.get("eef")).get(arm)),confidence="candidate",stage=s.get("stage") or "toggle_candidate"))
                        last_button_entry[arm]=t
                prev_button[arm]=(t,d)
            elif d is None:
                prev_button.pop(arm,None)
            a=s.get("action")
            if not vec(a,23):continue
            cmd=a[i]; old=prev_gripper.get(arm); prev_gripper[arm]=(t,cmd)
            if old is None or not (old[1]>CONFIG["gripper_closed_command"]>=cmd):continue
            stage=s.get("stage")
            if stage=="task040_8f4e844fcf43":
                target="microwave"
            elif stage=="task040_1967bff4ce71":
                target="bag"
            else:
                db=distance(s,arm,"bag"); dm=distance(s,arm,"microwave")
                target=("bag" if db is not None and db<=CONFIG["bag_origin_proximity_m"]
                        else "microwave" if dm is not None and dm<=CONFIG["microwave_origin_proximity_m"] and z["open"] is False
                        else None)
            if target is not None:
                attempts.append(dict(tick=t,arm=arm,target=target,stage=stage,command=cmd,
                    previous_command_tick=old[0],target_distance_m=distance(s,arm,target),truth=z))
        prev=s
    # A closure is only an attempted grasp. Candidate-specific observed grasp truth
    # is mandatory for labeling a miss. A microwave-object grasp is NOT a handle contact.
    by_arm=defaultdict(list)
    for a in attempts:by_arm[a["arm"]].append(a)
    ticks=[s["tick"] for s in samples]
    from bisect import bisect_left,bisect_right
    for a in attempts:
        t=a["tick"]; arm=a["arm"]; target=a["target"]
        end=t+CONFIG["attempt_observation_ticks"]
        rows=samples[bisect_left(ticks,t):bisect_right(ticks,end)]
        key=target+"_held_by_arm"
        observed=[(s["tick"],s["truth"][key].get(arm)) for s in rows]
        # A stage trace has only aggregate bag grasp evidence. It can prove no
        # bag grasp by either arm, but cannot attribute a successful grasp.
        if target=="bag" and not any(v is not None for _,v in observed):
            observed=[(s["tick"],s["truth"]["held"]) for s in rows]
        known=[(tt,v) for tt,v in observed if v is not None]
        if len(known)<2 or known[0][0]>t+CONFIG["max_state_gap_ticks"] or known[-1][0]<end-CONFIG["max_state_gap_ticks"] or any(b[0]-a0[0]>CONFIG["max_state_gap_ticks"] for a0,b in zip(known,known[1:])):
            continue
        coverage["grasp_attempt_failed"]+=1
        if any(v for _,v in known):continue
        if target=="microwave":
            door=[s["truth"]["open"] for s in rows]
            if True in door:continue
        ev=event("grasp_attempt_failed",t,known[-1][0],
            dict(attempt=a,known_samples=len(known),last_truth=rows[-1]["truth"],
                 reference="candidate object grasp readback; microwave object is not exact handle contact"),
            confidence="candidate" if target=="microwave" else "observed",stage=a["stage"])
        events.append(ev)
        retry_end=t+CONFIG["retry_observation_ticks"]
        # Keep the original fixed-window detector. Later evidence is separate
        # and stays within this executed stage occurrence when it is known.
        bound=next((b for b in stage_bounds if b["start"]<t<=b["end"]),None)
        last=bound["end"] if bound else ticks[-1]
        later=samples[bisect_right(ticks,retry_end):bisect_right(ticks,last)]
        goal_key="open" if target=="microwave" else "held"
        late_goals=[(r["tick"],r["truth"][goal_key]) for r in later if type(r["truth"][goal_key]) is bool]
        late_commands=[r["tick"] for r in later if vec(r.get("action"),23)]
        late_angles=[(r["tick"],math.degrees(r["truth"]["door_angle_rad"])) for r in later if number(r["truth"]["door_angle_rad"])]
        end_index=bisect_left(ticks,retry_end)
        at_end=(math.degrees(samples[end_index]["truth"]["door_angle_rad"])
                if end_index<len(ticks) and ticks[end_index]==retry_end and number(samples[end_index]["truth"]["door_angle_rad"])
                else None)
        late_closures=[x["tick"] for x in by_arm[arm] if retry_end<x["tick"]<=last
                       and x["target"]==target and x["tick"]-x["previous_command_tick"]==1]
        def complete(ts):
            return bool(last>retry_end and ts and ts[0]==retry_end+1 and ts[-1]==last
                        and all(y-x==1 for x,y in zip(ts,ts[1:])))
        ev["later_observation"]=dict(window_end_tick=retry_end,through_tick=last,
            scope=("same_stage_occurrence" if bound else "remaining_episode_stage_unknown") if last>retry_end
                  else "no_post_window_interval",
            late_closing_command_ticks=late_closures,
            command_sample_count=len(late_commands),closing_command_coverage_complete=complete(late_commands),
            door_angle_at_window_end_deg=at_end if bound and last>=retry_end else None,
            late_max_door_angle_deg=max((angle for _,angle in late_angles),default=None),
            late_last_door_angle_deg=late_angles[-1][1] if late_angles else None,
            late_last_door_angle_tick=late_angles[-1][0] if late_angles else None,
            goal_predicate=goal_key,late_goal_first_true_tick=next((tt for tt,v in late_goals if v),None),
            goal_sample_count=len(late_goals),goal_coverage_complete=complete([tt for tt,_ in late_goals]),
            note="later closing commands are grasp-attempt candidates, not proof of grasp; later goal readback is not causal attribution")
        following=samples[bisect_left(ticks,end):bisect_right(ticks,retry_end)]
        action_ticks=[s["tick"] for s in following if vec(s.get("action"),23)]
        if (action_ticks and action_ticks[0]<=end+CONFIG["max_state_gap_ticks"]
                and action_ticks[-1]>=retry_end-CONFIG["max_state_gap_ticks"]
                and all(b-a0<=CONFIG["max_state_gap_ticks"] for a0,b in zip(action_ticks,action_ticks[1:]))):
            goal_key="open" if target=="microwave" else "held"
            goal_samples=[(s["tick"],s["truth"][goal_key]) for s in following if s["truth"][goal_key] is not None]
            if (not goal_samples or goal_samples[0][0]>end+CONFIG["max_state_gap_ticks"]
                    or goal_samples[-1][0]<retry_end-CONFIG["max_state_gap_ticks"]
                    or any(b[0]-a0[0]>CONFIG["max_state_gap_ticks"] for a0,b in zip(goal_samples,goal_samples[1:]))):
                continue
            coverage["no_retry_observed"]+=1
            retry_ticks=[x["tick"] for x in by_arm[arm] if t<x["tick"]<=retry_end and x["target"]==target]
            progress_ticks=[tt for tt,v in goal_samples if v is True]
            ev["recovery_observation"]=dict(window_end_tick=goal_samples[-1][0],
                retry_ticks=retry_ticks,goal_observed_tick=next(iter(progress_ticks),None))
            ev["recovered"]=True if progress_ticks else False
            if not retry_ticks and not progress_ticks:
                events.append(event("no_retry_observed",end,following[-1]["tick"],
                    dict(arm=arm,target=target,attempt_tick=t,window_ticks=CONFIG["retry_observation_ticks"],
                         goal_samples=len(goal_samples),motion=retry_motion(following,arm,controls),
                         later_observation=ev["later_observation"],
                         note="no new closing attempt or measured goal progress in observed window; later behavior may differ; not proof of internal decision"),
                    confidence="candidate",stage=a["stage"]))
    for b in stage_bounds:
        if type(b.get("success")) is not bool:continue
        if b.get("stage")!="task040_8f4e844fcf43":
            subset=[s for s in samples if b["start"]<=s["tick"]<=b["end"]]
            coverage["stage_unfinished"]+=1
            if b["success"] is False:
                terminal=next((s for s in reversed(subset) if any(s["truth"].get(k) is not None for k in ("open","inside","held","toggled_on"))),None)
                events.append(event("stage_unfinished",b["end"],b["end"],
                    dict(stage_start_tick=b["start"],stage_end_tick=b["end"],
                        last_measured_tick=terminal["tick"] if terminal else None,
                        last_truth=terminal["truth"] if terminal else None,
                        stage_success=False,reference="recorded terminal stage outcome; cause not established"),
                    stage=b["stage"]))
            continue
        subset=[s for s in samples if b["start"]<=s["tick"]<=b["end"]]
        angles=[s["truth"]["door_angle_rad"] for s in subset if number(s["truth"]["door_angle_rad"])]
        opened=[s["truth"]["open"] for s in subset if s["truth"]["open"] is not None]
        if angles or opened:
            coverage["door_open_unfinished"]+=1
            if b["success"] is False:
                events.append(event("door_open_unfinished",b["end"],b["end"],
                    dict(stage_start_tick=b["start"],stage_end_tick=b["end"],
                         max_door_angle_rad=max(angles,default=None),min_door_angle_rad=min(angles,default=None),
                         ever_native_open=True in opened if opened else None,stage_success=False),
                    stage=b["stage"]))
    return events


def physical_outcome(samples, start, end):
    """Physical progress with explicit measured clocks, no interpolated terminal state."""
    rows=[s for s in samples if start<=s["tick"]<=end]
    def series_truth(key):
        return [(s["tick"],s["truth"][key]) for s in rows if s["truth"].get(key) is not None]
    def state(key):
        values=series_truth(key)
        return dict(samples=len(values),first_tick=values[0][0] if values else None,
            first=values[0][1] if values else None,last_tick=values[-1][0] if values else None,
            last=values[-1][1] if values else None,terminal_observed=bool(values and values[-1][0]==end),
            ever_true=any(v is True for _,v in values) if values else None,
            first_true_tick=next((t for t,v in values if v is True),None))
    def scalar(values,unit):
        if not values:return dict(samples=0,unit=unit)
        maximum=max(values,key=lambda v:v[1]);minimum=min(values,key=lambda v:v[1])
        return dict(samples=len(values),unit=unit,first=values[0][1],first_tick=values[0][0],
            last=values[-1][1],last_tick=values[-1][0],terminal_observed=values[-1][0]==end,
            minimum=minimum[1],minimum_tick=minimum[0],maximum=maximum[1],maximum_tick=maximum[0],
            change=values[-1][1]-values[0][1])
    def position(s,key):
        p=asdict(asdict(s.get("targets")).get(key))
        return p.get("position") if p.get("reference")=="object_origin" and vec(p.get("position"),3) else None
    bag=[(s["tick"],p) for s in rows if (p:=position(s,"bag")) is not None]
    distances=[(s["tick"],math.dist(a,b)) for s in rows
        if (a:=position(s,"bag")) is not None and (b:=position(s,"microwave")) is not None]
    base_distances={}
    for key in ("bag","microwave"):
        values=[]
        for s in rows:
            p=asdict(s.get("robot_pose")).get("position");target=position(s,key)
            if vec(p,3) and target is not None:values.append((s["tick"],math.dist(p[:2],target[:2])))
        base_distances[key]=scalar(values,"m")
    hand_distances={arm:{key:scalar([(s["tick"],d) for s in rows if (d:=distance(s,arm,key)) is not None],"m")
        for key in ("bag","microwave","toggle_marker")} for arm in ("left","right")}
    angles=[(t,math.degrees(v)) for t,v in series_truth("door_angle_rad")]
    return dict(start_tick=start,end_tick=end,states={k:state(k) for k in ("open","inside","held","on_bar","toggled_on","near_microwave","near_countertop","cooked")},
        door_angle=scalar(angles,"deg"),
        bag_lift=scalar([(t,p[2]-bag[0][1][2]) for t,p in bag],"m"),
        bag_to_microwave_origin=scalar(distances,"m"),base_to_object_xy=base_distances,
        eef_to_target=hand_distances,
        reference="Object-origin distances are geometric diagnostics, not handle/contact or placement tolerances.")


def approach_evidence(stage, outcome):
    """Separate pose-rule success from verified operation, without rescoring."""
    target = {"task040_a0a78df61be3": ("microwave", "open", "door_opened"),
              "task040_ab4451098817": ("bag", "held", "bag_grasped")}.get(stage["stage"])
    if target is None:
        return None
    object_name, key, action = target
    state = outcome["states"][key]
    tick = state["first_true_tick"]
    # A microwave already open or a bag already held when the stage starts
    # cannot establish that this rollout reached the object.
    usable = state["first_tick"] == stage["start"] and state["first"] is False and state["samples"] >= 2
    observed = usable and tick is not None and tick > stage["start"]
    distances = outcome["eef_to_target"]
    hand = {arm: distances[arm][object_name] for arm in ("left", "right")}
    return dict(target=object_name, pose_rule_success=stage["success"],
                evidence_status="observed" if observed else "not_observed" if usable else "unavailable",
                operation=action, operation_tick=tick if observed else None,
                base_distance_to_origin_xy=outcome["base_to_object_xy"][object_name],
                eef_distance_to_origin=hand,
                max_door_angle_deg=outcome["door_angle"].get("maximum") if object_name=="microwave" else None,
                reference="Secondary diagnostic only. Distances to the object origin are not an operating-zone boundary.")


def analyze(samples, *, steps, success, termination=None, controls=None, provenance=None, stage_bounds=(), configuration_reference=False, base_reference=False, historical_audit=None, legacy_transition_stream=False):
    samples=sorted((dict(s) for s in samples if type(s.get("tick")) is int and 0<=s["tick"]<=steps),key=lambda s:s["tick"])
    # Each recorded tick may have multiple evidence producers; merge before analysis.
    merged={}
    for s in samples:
        old=merged.setdefault(s["tick"],{})
        for k,v in s.items():
            if k=="truth":
                old[k]={**asdict(old.get(k)),**asdict(v)}
            elif v is not None:
                old[k]=v
    samples=list(merged.values())
    coverage=dict.fromkeys(KINDS,0)
    coverage["operation_recovery"]=0
    events=motion_events(samples,controls,provenance,coverage)
    if provenance=="historical_layout_candidate":
        events=[e for e in events if e["kind"]=="tracking_stall"]
        for e in events:e["confidence"]="candidate"
        coverage["joint_limit"]=coverage["joint_command_limit"]=0
    events+=graded_tracking_events(samples,controls,provenance,coverage,events)
    events+=interaction_events(samples,stage_bounds,coverage,controls)
    from .execution_diagnostics import base_motion, contact_overlap, execution_milestones, recovery_observations, door_attempts
    # The base channel contract is the native 23-D R1Pro action, not a joint target.
    if controls or base_reference:
        events+=base_motion(samples,event,coverage)
    events+=contact_overlap(samples,events,event,coverage)
    events+=door_attempts(samples,event,coverage)
    milestones,logic_events=execution_milestones(samples,event,coverage)
    events+=logic_events
    from .behavior_progress import diagnose as behavior_diagnose
    events+=behavior_diagnose(samples,event,coverage,success=success,steps=steps,
        stage_bounds=stage_bounds,legacy_transition_stream=legacy_transition_stream)
    recovery=recovery_observations(samples,events,coverage)
    configuration=None
    if configuration_reference and provenance!="historical_layout_candidate":
        from .configuration_novelty import diagnose
        configuration,intervals=diagnose(samples,controls,provenance,
            minimum_ticks=CONFIG["stall_window_ticks"],max_gap=CONFIG["max_state_gap_ticks"])
        coverage["configuration_novelty"]=configuration.get("samples",0)
        for interval in intervals:
            events.append(event("configuration_novelty",interval["start_tick"],interval["end_tick"],
                dict(peak_score=interval["peak_score"],peak_tick=interval["peak_tick"],
                    peak_ratio=interval.get("peak_ratio"),
                    triggered_groups=interval.get("triggered_groups",[]),
                    group_scores=interval.get("peak_group_scores"),
                    group_contributions=interval.get("peak_group_contributions"),
                    top_joints=interval.get("peak_top_joints"),
                    threshold=configuration["threshold"],thresholds=configuration.get("thresholds"),
                    samples=interval["samples"],
                    reference_sha256=configuration["reference_sha256"],joint_mapping=provenance,
                    scope=configuration["scope"],limitation=configuration["limitation"]),
                confidence="candidate",stage=interval["stage"]))
    outcome=physical_outcome(samples,0,steps)
    stages=[]
    for bound in stage_bounds:
        row=dict(stage=bound["stage"],success=bound["success"],
                 formal_status=bound.get("formal_status"),termination_reason=bound.get("termination_reason"),
                 **physical_outcome(samples,bound["start"],bound["end"]))
        evidence=approach_evidence(bound,row)
        if evidence is not None:row["approach_evidence"]=evidence
        stages.append(row)
    for e in events:
        if e["kind"] in ("stage_unfinished","door_open_unfinished"):
            stage=next((b for b in stages if b["stage"]==e["stage"] and b["end_tick"]==e["end_tick"]),None)
            if stage:
                e["evidence"]["physical_outcome"]={k:stage[k] for k in ("states","door_angle","bag_lift","bag_to_microwave_origin","base_to_object_xy")}
                if "approach_evidence" in stage:
                    e["evidence"]["approach_evidence"]=stage["approach_evidence"]
    events.sort(key=lambda e:(e["start_tick"],e["end_tick"],e["kind"],str(e["evidence"].get("joint",""))))
    prior=[]
    for i,e in enumerate(events,1):
        e["event_id"]=f"E{i:04d}"
        e["prior_related_event_ids"]=[p["event_id"] for p in prior
            if p["end_tick"]<=e["start_tick"] and p["severity"]!="warning" and
            ((e["category"]=="task_logic" and p["category"] in ("interaction","motion","recovery"))
             or (e["category"]=="recovery" and p["category"]=="interaction"))][-5:]
        prior.append(e)
    first=next((e for e in events if e["confidence"]=="observed" and e["severity"]!="warning"),None)
    return dict(schema=SCHEMA,thresholds=dict(CONFIG),control_steps=steps,success=success,
                termination=termination,events=events,first_observed_event_id=first["event_id"] if first else None,
                coverage=coverage,execution_milestones=milestones,operation_recoveries=recovery,
                joint_mapping_audit=historical_audit,
                configuration_novelty=configuration,physical_outcome=outcome,stage_outcomes=stages,summary=dict(observed= sum(e["confidence"]=="observed" and e["severity"]!="warning" for e in events),
                    warnings=sum(e["severity"]=="warning" for e in events),
                    candidates=sum(e["confidence"]=="candidate" and e["severity"]!="warning" for e in events),
                    by_kind=dict(Counter(e["kind"] for e in events))),
                limitations=["Detection thresholds are provisional; observed discrepancy is not causal attribution.",
                    "Coverage counts measured samples or eligible attempts, not assumed zeros.",
                    "Task-specific detectors require measured physical predicates; missing evidence remains unknown.",
                    "Ticks are actual control ticks, not video time or interpolated samples."])


def whole_episode_door_observation(timeline):
    """Reuse whole-episode physical truth, independent of formal stage entry."""
    physical=asdict(timeline.get("physical_outcome"))
    angle=asdict(physical.get("door_angle"))
    raw=asdict(asdict(physical.get("states")).get("open"))
    end=physical.get("end_tick")
    def complete(series):
        first=series.get("first_tick")
        # Full coverage of every executed control tick; restored tick 0, if
        # recorded, is included as another measured state, never interpolated.
        return (type(end) is int and type(first) is int and first in (0,1)
                and series.get("last_tick")==end and series.get("samples")==end-first+1)
    maximum=angle.get("maximum") if number(angle.get("maximum")) else None
    final=angle.get("last") if angle.get("terminal_observed") is True and number(angle.get("last")) else None
    return dict(maximum_raw_hinge_angle_deg=maximum,final_raw_hinge_angle_deg=final,
        angle_samples=angle.get("samples",0),angle_coverage_complete=complete(angle),
        ever_raw_hinge_at_least_80_deg=(True if maximum>=80.-1e-9 else False if complete(angle) else None)
                                    if maximum is not None else None,
        final_raw_hinge_at_least_80_deg=final>=80.-1e-9 if final is not None else None,
        native_open_ever=True if raw.get("ever_true") is True else False if complete(raw) else None,
        native_open_final=bool_or_none(raw.get("last")) if raw.get("terminal_observed") is True else None,
        native_open_samples=raw.get("samples",0),native_open_coverage_complete=complete(raw))


def navigation_door_observation(row, timeline, samples):
    """Project the exact continuous navigation -> door diagnostic, not a new gate."""
    nav_id, door_id = "task040_a0a78df61be3", "task040_8f4e844fcf43"
    stages = row.get("stages")
    if (row.get("valid") is not True or row.get("execution") != "continuous"
            or not isinstance(stages, list) or len(stages) != 2
            or not all(isinstance(st, dict) for st in stages)
            or [st.get("stage_id") for st in stages] != [nav_id, door_id]):
        return None
    nav, door = stages
    steps = timeline.get("control_steps")
    nav_steps, door_steps = nav.get("steps"), door.get("steps")
    if (type(steps) is not int or steps < 1
            or any(type(n) is not int or n < 0 for n in (nav_steps, door_steps))
            or nav_steps + door_steps != steps):
        return None
    def formal(st):
        if st.get("status") == "success" and st["steps"] > 0:
            return True
        if st.get("status") == "failed" and st["steps"] > 0:
            return False
        return None
    gate = formal(nav)
    entered = (True if door_steps > 0 else False
               if door.get("status") in ("failed", "not_reached") else None)
    whole = whole_episode_door_observation(timeline)
    physical = asdict(timeline.get("physical_outcome"))
    raw = asdict(asdict(physical.get("states")).get("open"))
    # An already-open initial state is not evidence of an opening transition.
    transition = None
    tick = raw.get("first_true_tick")
    if raw.get("first_tick") == 0 and raw.get("first") is False:
        if type(tick) is int and tick > 0:
            transition = True
        elif whole["native_open_coverage_complete"]:
            transition = False
    # Same-tick command and grasp readback indicate no object grasp, not
    # necessarily a failed handle attempt. Missing truth is unknown.
    known = {}
    complete_logic_ticks = set()
    for sample in samples:
        t = sample.get("tick")
        action = sample.get("action")
        truth = normalize_truth(sample.get("truth"))
        grasp = truth["microwave_held_by_arm"].get("right")
        if (type(t) is int and 0 <= t <= steps and
                all(type(truth.get(key)) is bool for key in ("toggled_on", "inside", "open", "held"))):
            complete_logic_ticks.add(t)
        if type(t) is int and 1 <= t <= steps and vec(action, 23) and type(grasp) is bool:
            known[t] = (action[22] <= CONFIG["gripper_closed_command"] and not grasp)
    events = [dict(kind=e["kind"], confidence=e["confidence"],
                   start_tick=e["start_tick"], end_tick=e["end_tick"])
              for e in timeline.get("events", [])
              if e["kind"] in ("premature_toggle", "grasp_attempt_failed",
                               "tracking_resistance", "tracking_stall", "contact_associated_blockage",
                               "base_motion_blocked", "behavior_oscillation")]
    premature = any(e["kind"] == "premature_toggle" and e["confidence"] == "observed" for e in events)
    if not premature and len(complete_logic_ticks) != steps + 1:
        premature = None
    at80 = whole["ever_raw_hinge_at_least_80_deg"]
    angle = asdict(physical.get("door_angle"))
    observed_new_raw80 = (angle.get("first_tick") == 0 and number(angle.get("first"))
                          and angle["first"] < 80. and at80 is True)
    if gate is False and entered is False and observed_new_raw80:
        case = ("gate_not_passed_but_physical_80" if transition is True else
                "gate_not_passed_but_raw_hinge_80_without_native_open_transition")
    elif gate is False and entered is False and transition is True and at80 is False:
        case = "gate_not_passed_but_native_open_below_80"
    elif gate is True and entered is False and premature is True:
        case = "gate_passed_open_not_entered_premature_toggle"
    elif gate is False and entered is False and transition is False and at80 is False:
        case = "gate_not_passed_no_open_observed_before_cutoff"
    elif gate is True and entered is True:
        case = "gate_passed_open_entered"
    else:
        case = "other_or_unknown"
    cutoff = (None if gate is None or entered is None else
              gate is False and entered is False and nav.get("reason") == "stage_timeout")
    return dict(schema="task40-navigation-door-observation-v1",
                formal_navigation=dict(status=nav.get("status"), passed=gate,
                                       steps=nav_steps, reason=nav.get("reason")),
                formal_opening=dict(status=door.get("status"), entered=entered,
                                    success=formal(door), steps=door_steps, reason=door.get("reason")),
                observed_control_steps=steps,
                cutoff_at_navigation_timeout=cutoff,
                native_open_transition=transition,
                native_open_first_true_tick=tick if transition is True else None,
                whole_episode_door_observation=whole,
                premature_toggle_observed=premature,
                right_closed_command_without_microwave_grasp=dict(
                    observed_ticks=sum(known.values()) if known else None,
                    known_ticks=len(known), expected_ticks=steps,
                    note="observed lower bound if known_ticks < expected_ticks; sent close command plus no microwave-object grasp, not confirmed handle attempt"),
                related_events=events, case=case,
                limitation="Frozen pose gate and physical opening are independent; "
                "no operable pose classification, collision cause, or post-cutoff outcome inferred.")


def summarize_navigation_door(rows, *, total, unavailable):
    measured = [r["timeline"]["navigation_door_observation"] for r in rows
                if r["timeline"].get("navigation_door_observation")]
    if not measured:
        return None
    def count(values):
        return dict(true=sum(v is True for v in values),
                    false=sum(v is False for v in values),
                    unknown=sum(v is None for v in values))
    return dict(scope="verified exact continuous navigation -> door diagnostic records",
                total_registered=total, applicable_readable=len(measured),
                readable_outside_or_unknown_scope=len(rows)-len(measured),
                unreadable_scope_unknown=len(unavailable),
                strict_navigation_gate=count([m["formal_navigation"]["passed"] for m in measured]),
                formal_open_entered=count([m["formal_opening"]["entered"] for m in measured]),
                native_open_transition=count([m["native_open_transition"] for m in measured]),
                raw_hinge_80_ever=count([m["whole_episode_door_observation"]["ever_raw_hinge_at_least_80_deg"] for m in measured]),
                premature_toggle=count([m["premature_toggle_observed"] for m in measured]),
                cases=dict(Counter(m["case"] for m in measured)),
                cutoff_at_navigation_timeout=count([m["cutoff_at_navigation_timeout"] for m in measured]),
                note="Independent observations; no historical formal stage outcome or denominator is changed.")


def summarize(rows, *, total, unavailable=()):
    """Aggregate only readable, valid terminal episodes, preserving denominators."""
    types={}
    for kind in KINDS:
        eligible=[r for r in rows if r["timeline"].get("coverage",{}).get(kind,0)>0]
        matched=[r for r in eligible if any(e["kind"]==kind and e["confidence"]=="observed" for e in r["timeline"]["events"])]
        candidates=[r for r in eligible if any(e["kind"]==kind and e["confidence"]=="candidate" for e in r["timeline"]["events"])]
        types[kind]=dict(eligible_episodes=len(eligible),observed_episodes=len(matched),
            candidate_episodes=len(candidates),observed_rate=len(matched)/len(eligible) if eligible else None,
            observed_events=sum(e["kind"]==kind and e["confidence"]=="observed" for r in eligible for e in r["timeline"]["events"]),
            severity="warning" if kind in ("joint_command_limit","configuration_novelty") else "error")
    first=Counter();recovery=Counter();motion=Counter();stages=defaultdict(Counter);logic=Counter();operation_recovery=Counter();milestones=Counter()
    late_recovery=Counter();door_angles=defaultdict(list);door_reasons=Counter()
    goal_fields=("formal_success","native_open_ever","native_open_final","hold_observed",
                 "practical_80_ever","practical_80_final")
    door_goals=Counter({"stage_occurrences":0,**{f"{key}_{state}":0 for key in goal_fields
                                                for state in ("true","false","unknown")}})
    whole_doors=[whole_episode_door_observation(r["timeline"]) for r in rows]
    def whole_door_count(key):
        true=sum(v[key] is True for v in whole_doors)
        false=sum(v[key] is False for v in whole_doors)
        known=true+false
        return dict(true_episodes=true,false_episodes=false,unknown_episodes=len(rows)-known,
                    known_episodes=known,rate=true/known if known else None)
    whole_angle_stats={}
    for key in ("maximum_raw_hinge_angle_deg","final_raw_hinge_angle_deg"):
        vals=[v[key] for v in whole_doors if number(v[key])]
        whole_angle_stats[key]=dict(episodes=len(vals),minimum=min(vals,default=None),
                                   maximum=max(vals,default=None),mean=sum(vals)/len(vals) if vals else None)
    whole_door_summary=dict(readable_episodes=len(rows),threshold_deg=80.,
        measurement="recorded_native_raw_hinge_angle_deg",
        angle_statistics=whole_angle_stats,
        ever_raw_hinge_at_least_80_deg=whole_door_count("ever_raw_hinge_at_least_80_deg"),
        final_raw_hinge_at_least_80_deg=whole_door_count("final_raw_hinge_at_least_80_deg"),
        native_open_ever=whole_door_count("native_open_ever"),
        native_open_final=whole_door_count("native_open_final"),
        note="whole episode, regardless of formal opening-stage entry; recorded signed hinge angle is not a calibrated closed-limit displacement. Native Open uses recorded physical/legacy predicate; no score is changed. Never-at-least-80 requires complete angle coverage.")
    for r in rows:
        timeline=r["timeline"]
        followups=[e["later_observation"] for e in timeline["events"]
                   if e["kind"]=="grasp_attempt_failed" and e.get("later_observation",{}).get("scope")!="no_post_window_interval"
                   and "later_observation" in e]
        late_recovery["episodes_with_post_window_observations"]+=int(any(f["goal_sample_count"] or f["command_sample_count"] for f in followups))
        late_recovery["episodes_with_late_closing_command"]+=int(any(f["late_closing_command_ticks"] for f in followups))
        late_recovery["episodes_with_late_goal_after_unrecovered_window"]+=int(any(
            e.get("recovered") is False and e.get("later_observation",{}).get("late_goal_first_true_tick") is not None
            for e in timeline["events"] if e["kind"]=="grasp_attempt_failed"))
        for stage in timeline.get("stage_outcomes",[]):
            goal=stage.get("door_goal")
            if goal:
                door_goals["stage_occurrences"]+=1
                values={key:goal.get(key) for key in ("formal_success","native_open_ever","native_open_final","hold_observed")}
                practical=goal.get("practical_opening_80") or {}
                if goal.get("termination_reason"):door_reasons[goal["termination_reason"]]+=1
                for key in ("maximum_angle_deg","final_angle_deg","best_threshold_gap_deg","final_threshold_gap_deg"):
                    if number(goal.get(key)):door_angles[key].append(goal[key])
                for key in ("maximum_opening_deg","final_opening_deg"):
                    if number(practical.get(key)):door_angles["practical_"+key].append(practical[key])
                values.update(practical_80_ever=practical.get("ever_at_least_80_deg"),
                              practical_80_final=practical.get("final_at_least_80_deg"))
                for key,value in values.items():
                    label="true" if value is True else "false" if value is False else "unknown"
                    door_goals[f"{key}_{label}"]+=1
        operation_recovery.update(e["status"] for e in timeline.get("operation_recoveries",[]))
        milestones.update(e["kind"] for e in timeline.get("execution_milestones",[]) if e["kind"]!="initial_state")
        for stage in timeline.get("stage_outcomes",[]):
            stages[stage["stage"]]["observed"]+=1
            stages[stage["stage"]]["success" if stage["success"] else "unfinished"]+=1
        for e in timeline["events"]:
            if e["kind"]=="grasp_attempt_failed":
                recovery["attempts"]+=1
                observation=e.get("recovery_observation")
                if observation is None:recovery["unknown"]+=1
                else:
                    recovery["assessed"]+=1
                    recovery["goal_recovered" if e.get("recovered") is True else "goal_not_recovered_in_window"]+=1
                    if observation.get("retry_ticks"):recovery["retry_observed"]+=1
            if e["kind"]=="no_retry_observed":
                motion[asdict(e["evidence"].get("motion")).get("status","unknown")]+=1
            if e["kind"]=="premature_toggle":
                logic.update(e["evidence"].get("unmet",[]))
    for r in rows:
        if r["timeline"].get("success") is not False:continue
        ev=next((e for e in r["timeline"]["events"] if e["confidence"]=="observed" and e.get("severity")!="warning"),None)
        first[ev["kind"] if ev else "unclassified"]+=1
    return dict(schema=SCHEMA,total_recorded_episodes=total,readable_episodes=len(rows),
        unavailable=list(unavailable),by_kind=types,first_observed_error_in_failed_episodes=dict(first),
        recovery_attempts=dict(recovery),later_recovery_episodes=dict(late_recovery),
        whole_episode_door_observations=whole_door_summary,
        navigation_door_observations=summarize_navigation_door(rows,total=total,unavailable=unavailable),
        door_goal_occurrences=dict(door_goals),door_goal_termination_reasons=dict(door_reasons),
        door_goal_angle_statistics={key:dict(samples=len(vals),minimum=min(vals),maximum=max(vals),mean=sum(vals)/len(vals))
                                    for key,vals in door_angles.items() if vals},
        post_miss_motion=dict(motion),unmet_toggle_conditions=dict(logic),
        operation_recovery=dict(operation_recovery),observed_milestone_transitions=dict(milestones),
        stage_outcomes={k:dict(v) for k,v in stages.items()},
        episodes=[dict(episode_key=r["episode_key"],success=r["timeline"].get("success"),
            first_observed_event_id=r["timeline"].get("first_observed_event_id"),summary=r["timeline"]["summary"],
            termination_reason=r["timeline"].get("termination"),
            stage_outcomes=[{k:stage.get(k) for k in ("stage","success","formal_status","termination_reason","door_goal")}
                            for stage in r["timeline"].get("stage_outcomes",[])],
            later_recovery_observations=[dict(attempt_tick=e["start_tick"],target=e["evidence"].get("attempt",{}).get("target"),
                   recovered_in_window=e.get("recovered"),**e["later_observation"])
                   for e in r["timeline"]["events"] if e["kind"]=="grasp_attempt_failed" and "later_observation" in e],
            gripper_intervention=r["timeline"].get("gripper_intervention"),
            configuration_novelty=r["timeline"].get("configuration_novelty"),
            whole_episode_door_observation=whole_door,
            navigation_door_observation=r["timeline"].get("navigation_door_observation"),
            physical_outcome={k:v for k,v in asdict(r["timeline"].get("physical_outcome")).items() if k in ("states","door_angle","bag_lift","bag_to_microwave_origin")}) for r,whole_door in zip(rows,whole_doors)])


def from_full_records(records, native, legacy_rows=()):
    from .r1pro_control_pose import NAMES, layout, historical_layout
    samples=[]
    mapping=[]
    for r in records:
        if r.get("event")!="step":continue
        sp=asdict(r.get("spatial_truth"))
        if "joint_names" in sp:mapping.append(sp["joint_names"])
        eef=asdict(sp.get("eef_poses"))
        if not eef:
            eef={k:{"position":p} for k,p in asdict(r.get("eef_world_m")).items()}
        samples.append(dict(tick=r["tick"],action=r.get("action"),
            q=r.get("joint_positions"),truth=asdict(sp.get("task40_interaction")),
            eef=eef,targets=asdict(sp.get("targets")),robot_pose=sp.get("robot_pose") or r.get("robot_pose"),contacts=sp.get("contacts")))
    # Legacy predicate changes can recover actual toggles from historical
    # rollouts. They are measured only at published ticks, never interpolated.
    legacy=[dict(tick=r["action_steps"],truth=legacy_truth(r)) for r in legacy_rows
            if legacy_truth(r)]
    verified=bool(mapping) and all(isinstance(v,list) and len(v)==len(NAMES) and set(v)==set(NAMES) and v==mapping[0] for v in mapping)
    controls=layout(mapping[0]) if verified else None
    provenance="runtime_joint_names" if verified else None
    audit=None
    if not mapping and legacy:
        controls,audit=historical_layout(samples)
        if controls:provenance="historical_layout_candidate"
    extra=asdict(native.get("workbench"))
    return analyze([*legacy,*samples],steps=native["steps"],success=native.get("success"),
        configuration_reference=bool(legacy or any(s.get("truth") for s in samples)),
        base_reference=bool(legacy or any(s.get("truth") for s in samples)),
        termination=extra.get("termination_reason"),controls=controls,
        provenance=provenance,historical_audit=audit,legacy_transition_stream=bool(legacy))


def door_goal_evidence(records, stage, contract):
    """Read the frozen strict goal and actual predicate clock, without rescoring."""
    start,end=stage["start_tick"],stage["end_tick"]
    grouped=defaultdict(set);opening=defaultdict(set)
    for r in records:
        t=r.get("control_tick")
        if (r.get("event")=="door_goal_readback" and r.get("stage_id")==stage["stage"]
                and type(t) is int and start<t<=end and number(r.get("angle_rad"))
                and type(r.get("reached")) is bool):
            threshold=r.get("threshold_rad")
            grouped[t].add((float(r["angle_rad"]),r["reached"],float(threshold) if number(threshold) else None))
            # The practical angle is relative to the measured asset's closed
            # hinge limit, not an arbitrary signed joint angle or success label.
            lo,hi,d=(r.get(k) for k in ("lower_rad","upper_rad","direction"))
            if number(lo) and number(hi) and lo<hi and type(d) is int and d in (-1,1):
                opening[t].add((float(r["angle_rad"]),float(lo),float(hi),d))
    readbacks={t:next(iter(v)) for t,v in sorted(grouped.items()) if len(v)==1}
    thresholds={v[2] for v in readbacks.values()}
    required=target=threshold=direction=None
    if isinstance(contract,dict):
        required=contract.get("required_hold_ticks")
        if type(required) is not int or required<1:required=None
        target,threshold,direction=(contract.get(k) for k in ("target_rad","threshold_rad","direction"))
        if not (number(target) and number(threshold) and direction in (-1,1)):
            target=threshold=direction=None
    observed_threshold=next(iter(thresholds)) if len(thresholds)==1 else None
    consistent=threshold is not None and bool(readbacks) and all(
        v[2] is not None and math.isclose(v[2],threshold,rel_tol=0,abs_tol=1e-7) for v in readbacks.values())
    streak=longest=0;previous=None;first=None
    for t,(_,reached,_) in readbacks.items():
        if reached:
            first=t if first is None else first
            streak=streak+1 if previous==t-1 else 1
            longest=max(longest,streak)
        else:streak=0
        previous=t
    complete=len(readbacks)==end-start
    measured_opening={t:next(iter(v)) for t,v in opening.items() if len(v)==1}
    hinge_contracts={v[1:] for v in measured_opening.values()}
    if len(hinge_contracts)!=1 or (direction is not None and any(v[3]!=direction for v in measured_opening.values())):
        measured_opening={}
    opened_deg={t:math.degrees((q-(lo if d==1 else hi))*d) for t,(q,lo,hi,d) in measured_opening.items()}
    max_opening=max(opened_deg.values(),default=None);final_opening=opened_deg.get(end)
    practical_complete=len(opened_deg)==end-start
    practical=dict(threshold_deg=80.,measurement="native_hinge_angle_from_closed_limit",
        samples=len(opened_deg),expected_ticks=end-start,coverage_complete=practical_complete,
        maximum_opening_deg=max_opening,final_opening_deg=final_opening,
        ever_at_least_80_deg=(True if max_opening>=80.-1e-9 else False if practical_complete else None)
                            if max_opening is not None else None,
        final_at_least_80_deg=(final_opening>=80.-1e-9) if final_opening is not None else None,
        note="engineering angle threshold only; does not replace native Open, strict stage goal or task success")
    consistent_reached=(all(not reached or direction*(angle_rad-threshold)>=-1e-7
                        for angle_rad,reached,_ in readbacks.values()) if consistent else None)
    raw=stage["states"]["open"];angle=stage["door_angle"]
    raw_complete=bool(raw["first_tick"] is not None and raw["last_tick"]==end
                      and raw["first_tick"]<=start+1 and raw["samples"]==end-raw["first_tick"]+1)
    raw_ever=True if raw["ever_true"] is True else False if raw_complete else None
    best=angle.get("maximum" if direction==1 else "minimum") if direction is not None else None
    final=angle.get("last") if angle.get("terminal_observed") else None
    def gap(value,limit):
        return max(0.,direction*(math.degrees(limit)-value)) if consistent and number(value) and number(limit) else None
    return dict(formal_status=stage.get("formal_status"),formal_success=stage["success"],
        termination_reason=stage.get("termination_reason"),native_open_ever=raw_ever,
        native_open_observed_true=raw["ever_true"],native_open_samples=raw["samples"],
        native_open_coverage_complete=raw_complete,native_open_first_tick=raw["first_true_tick"],
        native_open_final=raw["last"] if raw["terminal_observed"] else None,
        native_open_last_observed=raw["last"],native_open_last_tick=raw["last_tick"],
        maximum_angle_deg=angle.get("maximum"),maximum_angle_tick=angle.get("maximum_tick"),
        final_angle_deg=final,last_observed_angle_deg=angle.get("last"),last_observed_angle_tick=angle.get("last_tick"),
        frozen_target_deg=math.degrees(target) if number(target) else None,
        frozen_threshold_deg=math.degrees(threshold) if number(threshold) else None,
        recorded_threshold_deg=math.degrees(observed_threshold) if number(observed_threshold) else None,
        threshold_matches_frozen=consistent if threshold is not None and readbacks else None,
        best_threshold_gap_deg=gap(best,threshold),final_threshold_gap_deg=gap(final,threshold),
        best_target_gap_deg=gap(best,target),final_target_gap_deg=gap(final,target),
        practical_opening_80=practical,
        required_hold_ticks=required,strict_goal_first_true_tick=first,strict_goal_samples=len(readbacks),
        strict_goal_coverage_complete=complete,strict_goal_angle_consistent=consistent_reached,
        longest_observed_consecutive_goal_ticks=longest if readbacks else None,
        hold_observed=(True if longest>=required else False if complete else None)
                     if required is not None and consistent_reached is True else None,
        note="native Open, measured hinge angle, strict goal readback and recorded stage success are different; missing evidence is not a new score")


def stage_gripper_evidence(records, row, steps):
    """Bind optional interference receipts to the exact native applied step."""
    config=row.get("stage_gripper_intervention")
    if config is None:return None
    receipts=row.get("stage_gripper_intervention_receipts")
    traces=[r for r in records if r.get("event")=="stage_gripper_intervention"]
    actions={r["control_tick"]:r.get("action") for r in records if r.get("event")=="step"}
    unavailable=dict(status="unknown",mode=config.get("mode") if isinstance(config,dict) else None)
    if not isinstance(config,dict) or not isinstance(receipts,list) or len(traces)!=len(receipts):
        return unavailable
    mode=config.get("mode");hold=config.get("hold_ticks")
    # Match the bounded intervention protocol recorded with this episode.
    # Keep the read-only detector independent of the simulator deployment.
    if (mode not in ("empty_retry","oracle_release") or type(hold) is not int or not 1<=hold<=30
            or (mode=="oracle_release" and (not number(config.get("release_angle_deg"))
                                           or not 20<=config["release_angle_deg"]<=40))):
        return unavailable
    opened=[];trigger=[];returned=[];unknown=[];previous=0
    for receipt,trace in zip(receipts,traces):
        if not isinstance(receipt,dict):return unavailable
        t=receipt.get("applied_tick");action=actions.get(t) if type(t) is int else None
        if (type(t) is not int or not previous<t<=steps or trace.get("control_tick")!=t-1
                or receipt.get("native_step_returned") is not True or receipt.get("mode")!=config.get("mode")
                or any(trace.get(k)!=v for k,v in receipt.items()) or not vec(action,23)
                or not number(receipt.get("actual_gripper")) or not math.isclose(action[22],receipt["actual_gripper"],abs_tol=1e-7,rel_tol=0)):
            return unavailable
        previous=t;status=receipt.get("status")
        if status in ("trigger","hold"):
            if action[22]!=1:return unavailable
            opened.append(t)
            if status=="trigger":trigger.append(t)
            if "remaining_ticks" in receipt and (type(receipt["remaining_ticks"]) is not int
                                                 or receipt["remaining_ticks"]!=hold-len(opened)):
                return unavailable
        elif status=="return_model":
            returned.append(t)
            if "remaining_ticks" in receipt and (type(receipt["remaining_ticks"]) is not int
                                                 or receipt["remaining_ticks"]!=0):return unavailable
        elif status=="measurement_unknown":
            unknown.append(t)
        else:return unavailable
    if (len(trigger)>1 or len(returned)>1 or len(unknown)>1 or len(opened)>hold
            or (unknown and trigger and unknown[0]>=trigger[0])
            or (opened and (not trigger or trigger[0]!=opened[0]
                            or any(b!=a+1 for a,b in zip(opened,opened[1:]))))
            or (returned and (not trigger or len(opened)!=hold or returned[0]!=opened[-1]+1))
            or (opened and not returned and opened[-1]!=steps)):
        return unavailable
    # An episode can really terminate during/just after forced opening. Its
    # verified applied ticks remain evidence, but return-to-model was not seen.
    incomplete=bool(opened and not returned)
    return dict(status="incomplete" if incomplete else "verified",mode=mode,privileged_truth=mode=="oracle_release",
        sequence_state="terminal_before_return" if incomplete else "returned" if returned else "not_triggered",
        configured_hold_ticks=hold,applied_open_ticks=opened,trigger_tick=next(iter(trigger),None),
        return_model_tick=next(iter(returned),None),measurement_unknown_tick=next(iter(unknown),None),
        note="native-applied reopening intervention, not a successful regrasp or causal recovery")


def from_stage_records(records, data, row, *, door_goal_contract=None):
    from .r1pro_control_pose import NAMES, layout
    bounds=[];end=0
    for st in row.get("stages",[]):
        count=st.get("steps")
        if type(count) is not int or count<0:
            bounds=[];break
        if count:
            bounds.append(dict(start=end,end=end+count,stage=st.get("stage_id"),
                               success=st.get("status")=="success",formal_status=st.get("status"),
                               termination_reason=st.get("reason")))
        end+=count
    steps=data["summary"]["control_steps"]
    if end!=steps:bounds=[]
    def stage(t):
        return next((b["stage"] for b in bounds if b["start"]<t<=b["end"]),bounds[0]["stage"] if t==0 and bounds else None)
    samples=[]; runtime_names=[]
    for r in records:
        if r.get("event") not in ("restored","step"):continue
        t=r["control_tick"];p=asdict(r.get("physical_state"));sp=asdict(r.get("spatial_truth"))
        truth={**asdict(p.get("truth")),**asdict(sp.get("task40_interaction"))}
        if "joint_names" in sp:runtime_names.append(sp["joint_names"])
        # Preserve explicit per-arm candidate grasp enum values only.
        raw=asdict(p.get("grasp_by_arm"))
        if raw:
            truth["bag_held_by_arm"]={k:True if str(v).endswith(".TRUE") else False if str(v).endswith(".FALSE") else None for k,v in raw.items()}
        targets=asdict(sp.get("targets"))
        if not targets:
            targets={k:dict(asdict(v),reference="object_origin") for k,v in asdict(p.get("object_poses")).items()}
        samples.append(dict(tick=t,stage=stage(t),action=r.get("action"),
            q=p.get("joint_positions"),truth=truth,targets=targets,eef=asdict(sp.get("eef_poses")),
            robot_pose=p.get("robot_pose") or sp.get("robot_pose"),contacts=sp.get("contacts")))
    door=asdict(data.get("door_readback"))
    samples.extend(dict(tick=t,stage=stage(t),truth={"door_angle_rad":a}) for t,a in zip(door.get("control_tick",[]),door.get("angle_rad",[])))
    mapping=data["summary"].get("joint_mapping")
    exact=isinstance(mapping,list) and [j.get("name") for j in mapping]==list(NAMES)
    if runtime_names:
        exact=all(isinstance(v,list) and v==list(NAMES) for v in runtime_names) and (mapping is None or exact)
    compatible=exact or (mapping is None and not runtime_names)
    out=analyze(samples,steps=steps,success=row.get("sequence_success"),
        termination=row.get("termination_reason"),controls=layout() if compatible else None,
        provenance="runtime_joint_names" if exact else "fixed_r1pro_benchmark_topology" if compatible else None,
        stage_bounds=bounds,configuration_reference=any(str(b.get("stage","")).startswith("task040_") for b in bounds))
    for stage_outcome in out["stage_outcomes"]:
        if stage_outcome["stage"]=="task040_8f4e844fcf43":
            stage_outcome["door_goal"]=door_goal_evidence(records,stage_outcome,door_goal_contract)
    nav_door=navigation_door_observation(row,out,samples)
    if nav_door is not None:
        out["navigation_door_observation"]=nav_door
    intervention=stage_gripper_evidence(records,row,steps)
    if intervention is not None:
        out["gripper_intervention"]=intervention
        if intervention.get("status") in ("verified","incomplete"):
            for e in out["events"]:
                f=e.get("later_observation") if e["kind"]=="grasp_attempt_failed" else e.get("evidence",{}).get("later_observation")
                if f and f["scope"]!="no_post_window_interval":
                    f["later_applied_reopen_ticks"]=[t for t in intervention["applied_open_ticks"]
                                                    if f["window_end_tick"]<t<=f["through_tick"]]
    return out
