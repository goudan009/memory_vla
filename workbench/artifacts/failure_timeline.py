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


def compare_action_mux_prefix(left_records, right_records, *, activate_at_tick):
    """Compare *applied* native actions and observed robot states before T0.

    Receipt lists must describe a complete single-session prefix starting at
    control tick 1. Connection IDs are local to each run and may differ. Never
    use the server's proposed action as a substitute for the client's applied
    action or a missing post-step measurement. Numeric comparison uses exact
    IEEE-754 double encodings of JSON values (including signed zero), without a
    tolerance. This does not reconstruct the original wire dtype from JSON.
    """
    import struct

    if type(activate_at_tick) is not int or activate_at_tick < 1:
        raise ValueError("activate_at_tick must be a positive integer")
    expected = activate_at_tick - 1
    fields = {"applied_action": 23, "q_actual": 61, "measured_q_actual": 61}
    groups = {"base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"}

    def result(reason, *, count=0, tick=None, side=None, field=None):
        return dict(paired=reason == "exact_prefix_match", reason=reason,
                    activate_at_tick=activate_at_tick, expected_ticks=expected,
                    compared_ticks=count, first_unpaired_tick=tick,
                    side=side, field=field)

    if expected == 0:
        return result("empty_prefix_no_pairing_evidence")

    def verified_prefix(records, side):
        if not isinstance(records, (list, tuple)):
            return None, result("missing_prefix_records", tick=1, side=side)
        prefix = []
        conn = None
        previous_wire_tick = None
        after_gate = False
        for row in records:
            t = row.get("control_tick") if isinstance(row, dict) else None
            if type(t) is not int or t < 1:
                return None, result("invalid_control_tick", tick=len(prefix) + 1, side=side)
            if t >= activate_at_tick:
                after_gate = True
                continue
            if after_gate or t != len(prefix) + 1:
                return None, result("missing_duplicate_or_reordered_tick",
                                    tick=len(prefix) + 1, side=side)
            if (row.get("event") != "action_mux_applied"
                    or not isinstance(row.get("connection_id"), str) or not row["connection_id"]
                    or (conn is not None and row["connection_id"] != conn)
                    or type(row.get("tick")) is not int or row["tick"] < 1
                    or type(row.get("applied_tick")) is not int or row["applied_tick"] != row["tick"]
                    or (previous_wire_tick is not None and row["tick"] != previous_wire_tick + 1)):
                return None, result("invalid_client_application_receipt", tick=t, side=side)
            if row.get("source") != dict.fromkeys(groups, "MODEL"):
                return None, result("non_model_before_gate", tick=t, side=side)
            for key, width in fields.items():
                try:
                    valid = vec(row.get(key), width)
                except OverflowError:
                    valid = False
                if not valid:
                    return None, result("missing_or_invalid_observed_value", tick=t,
                                        side=side, field=key)
            # A supplied client application row cannot silently disagree
            # with the command it claims to have applied.
            try:
                final_matches = (vec(row.get("a_final"), 23)
                    and struct.pack("!23d", *row["a_final"]) == struct.pack("!23d", *row["applied_action"]))
            except (OverflowError, struct.error):
                final_matches = False
            if not final_matches:
                return None, result("applied_action_differs_from_server_final", tick=t,
                                    side=side, field="applied_action")
            conn = row["connection_id"]
            previous_wire_tick = row["tick"]
            prefix.append(row)
        if len(prefix) != expected:
            return None, result("incomplete_prefix", tick=len(prefix) + 1, side=side)
        return prefix, None

    left, problem = verified_prefix(left_records, "left")
    if problem:
        return problem
    right, problem = verified_prefix(right_records, "right")
    if problem:
        return problem
    for index, (one, two) in enumerate(zip(left, right), 1):
        for key, width in fields.items():
            try:
                a = struct.pack(f"!{width}d", *one[key])
                b = struct.pack(f"!{width}d", *two[key])
            except (OverflowError, struct.error):
                return result("unrepresentable_observed_value", count=index - 1, tick=index, field=key)
            if a != b:
                return result("prefix_diverged", count=index - 1, tick=index, field=key)
    return result("exact_prefix_match", count=expected)


def compare_episode_action_mux_prefix(left_diagnostics, right_diagnostics, *, activate_at_tick):
    """Use the existing episode diagnostics' aligned client/server records.

    Require established exact within-run alignment; no historical artifact or
    server-only receipt is silently accepted as a paired rollout.
    """
    def records(data):
        mux = data.get("action_mux") if isinstance(data, dict) else None
        if not isinstance(mux, dict) or mux.get("status") != "exact_server_client_alignment":
            return None
        return mux.get("records")
    return compare_action_mux_prefix(records(left_diagnostics), records(right_diagnostics),
                                     activate_at_tick=activate_at_tick)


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
            cmd=a[i]; old=prev_gripper.get(arm); prev_gripper[arm]=cmd
            if old is None or not (old>CONFIG["gripper_closed_command"]>=cmd):continue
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
                    target_distance_m=distance(s,arm,target),truth=z))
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
                         note="no new closing attempt or measured goal progress in observed window; not proof of internal decision"),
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
    for r in rows:
        timeline=r["timeline"]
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
        recovery_attempts=dict(recovery),post_miss_motion=dict(motion),unmet_toggle_conditions=dict(logic),
        operation_recovery=dict(operation_recovery),observed_milestone_transitions=dict(milestones),
        stage_outcomes={k:dict(v) for k,v in stages.items()},
        episodes=[dict(episode_key=r["episode_key"],success=r["timeline"].get("success"),
            first_observed_event_id=r["timeline"].get("first_observed_event_id"),summary=r["timeline"]["summary"],
            configuration_novelty=r["timeline"].get("configuration_novelty"),
            physical_outcome={k:v for k,v in asdict(r["timeline"].get("physical_outcome")).items() if k in ("states","door_angle","bag_lift","bag_to_microwave_origin")}) for r in rows])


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


def from_stage_records(records, data, row):
    from .r1pro_control_pose import NAMES, layout
    bounds=[];end=0
    for st in row.get("stages",[]):
        count=st.get("steps")
        if type(count) is not int or count<0:
            bounds=[];break
        if count:
            bounds.append(dict(start=end,end=end+count,stage=st.get("stage_id"),
                               success=st.get("status")=="success"))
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
    return analyze(samples,steps=steps,success=row.get("sequence_success"),
        termination=row.get("termination_reason"),controls=layout() if compatible else None,
        provenance="runtime_joint_names" if exact else "fixed_r1pro_benchmark_topology" if compatible else None,
        stage_bounds=bounds,configuration_reference=any(str(b.get("stage","")).startswith("task040_") for b in bounds))
