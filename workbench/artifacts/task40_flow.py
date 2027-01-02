"""Measured Task40 full-rollout events; separate from official scoring."""
from collections import Counter
from workbench.episode_validity import episode_validity_summary
import math

SCHEMA = "task40-full-flow-v1"
MATRIX_VERSION = "task40-research-matrix-v3"
STABLE_SECONDS = 1.0
LABELS = {
    "near_microwave": "接近微波炉", "open": "门曾打开",
    "near_countertop": "接近放袋台面", "off_support": "袋曾离台",
    "held": "抓持确认", "inside": "袋曾进入炉腔",
    "released_inside": "松爪后暂留（三采样）", "stable_inside": "松爪后稳定放置",
    "placement_lost": "松爪后失去炉内状态", "inside_terminal": "终态袋仍在炉内",
    "closed_inside": "袋在炉内时关门",
    "started": "曾启动（含提前）", "ready_start": "袋内关门后启动",
    "early_start": "提前启动", "cooked": "爆米花熟化",
}
ORDER = ("near_microwave", "open", "near_countertop", "held", "inside",
         "stable_inside", "closed_inside", "ready_start", "cooked")

DIAGNOSIS_SCHEMA = "task40-failure-diagnosis-v1"
# These are measured symptoms, never inferred causal explanations.
FAILURE_GROUPS = {
    "approach": ("grasp_attempt_failed",),
    "execution": ("tracking_stall", "tracking_resistance", "tracking_lag", "joint_limit",
                  "base_motion_blocked", "contact_associated_blockage", "door_motion_stalled"),
    "transition": ("premature_toggle", "premature_button_approach", "door_closed_before_placement",
                   "release_outside", "placement_lost", "placement_attempt_unfinished",
                   "door_open_unfinished", "door_close_unfinished"),
    "recovery": ("no_retry_observed",),
}
EXTRA_KINDS = ("behavior_idle", "behavior_oscillation")

def compact_diagnosis(timeline):
    """Reuse the versioned timeline without copying thousands of event records.
    Per-kind coverage is not proof of absence; a candidate is not confirmed.
    Recovery counts are opportunities (events), not independent rollouts.
    """
    if not isinstance(timeline, dict):
        return None
    events = timeline.get("events", [])
    coverage = timeline.get("coverage", {})
    kinds = {}
    for kind in dict.fromkeys(k for group in (*FAILURE_GROUPS.values(), EXTRA_KINDS) for k in group):
        matches = [e for e in events if e.get("kind") == kind]
        observed = [e for e in matches if e.get("confidence") == "observed"]
        candidate = [e for e in matches if e.get("confidence") == "candidate"]
        first = observed[0] if observed else candidate[0] if candidate else None
        kinds[kind] = dict(eligible=coverage.get(kind, 0)>0,
                           observed=bool(observed), candidate=bool(candidate),
                           first_tick=first.get("start_tick") if first else None,
                           first_observed_tick=observed[0].get("start_tick") if observed else None,
                           first_candidate_tick=candidate[0].get("start_tick") if candidate else None,
                           source="native_failure_timeline" if first else None)
    rec = Counter()
    first_recovery = {}
    for event in events:
        outcome = None
        if event.get("kind") == "grasp_attempt_failed":
            observation = event.get("recovery_observation")
            outcome = ("recovered" if event.get("recovered") is True else
                       "not_recovered" if observation and event.get("recovered") is False else "unknown")
            if observation and observation.get("retry_ticks"):
                rec["retry_observed"] += 1
        elif event.get("operation_recovery"):
            status = event["operation_recovery"].get("status")
            outcome = {"recovered":"recovered","not_recovered_in_window":"not_recovered"}.get(status,"unknown")
        if outcome:
            rec[outcome] += 1
            tick = event.get("start_tick")
            if type(tick) is int:
                first_recovery[outcome] = min(first_recovery.get(outcome, tick), tick)
    return dict(schema=DIAGNOSIS_SCHEMA, timeline_schema=timeline.get("schema"),
                kinds=kinds, recovery=dict(rec), recovery_first_tick=first_recovery)



def analyze(legacy_rows, motion_rows, *, steps, success, legacy_progress=None, control_hz=None, collision_edges=False):
    """Only real predicate observations. Unknown is never false or interpolated."""
    from .failure_timeline import legacy_truth, normalize_truth

    by_tick = {}
    native_spatial = False
    tactile = False
    door_angles = []

    def take(tick, values, source):
        if type(tick) is not int or not 0 <= tick <= steps:
            return
        row = by_tick.setdefault(tick, {})
        for key, value in values.items():
            if type(value) is bool:
                row[key] = (value, source)

    for row in legacy_rows:
        take(row.get("action_steps"), legacy_truth(row), "legacy_predicate")
    for row in motion_rows:
        sp = row.get("spatial_truth")
        sp = sp if isinstance(sp, dict) else {}
        native_spatial |= bool(sp.get("robot_pose") or row.get("robot_pose") or
                               sp.get("eef_poses") or row.get("eef_world_m"))
        tactile |= bool(sp.get("flexitac") or sp.get("flexoelectric"))
        truth = normalize_truth(sp.get("task40_interaction"))
        tick = row.get("tick")
        take(tick, truth, "native_simulator")
        angle = truth.get("door_angle_rad")
        if type(tick) is int and 0 <= tick <= steps and angle is not None:
            door_angles.append((tick, math.degrees(angle)))

    prev = {}
    counts = Counter()
    hits = {key: [] for key in LABELS}
    pending = None
    native_hold_states = {}
    native_inside_states = {}
    verified_rate = (float(control_hz) if type(control_hz) in (int, float)
                     and math.isfinite(control_hz) and 1 <= control_hz <= 1000 else None)
    required_ticks = math.ceil(STABLE_SECONDS * verified_rate) if verified_rate else None
    simple = dict(near_microwave=("near_microwave", True), open=("open", True),
                  near_countertop=("near_countertop", True), off_support=("on_bar", False),
                  held=("held", True), inside=("inside", True),
                  started=("toggled_on", True), cooked=("cooked", True))

    def add(key, tick, lower, source):
        hits[key].append(dict(tick=tick, after_tick=lower, source=source))

    for tick, observed in sorted(by_tick.items()):
        z = {k: pair[0] for k, pair in observed.items()}

        def edge(key, value):
            # Tick zero/one is the first observation, not a witnessed transition.
            return z.get(key) is value and key in prev and prev[key][0] is not value

        for key, (signal, value) in simple.items():
            if signal in z:
                counts[key] += 1
                if edge(signal, value):
                    add(key, tick, prev[signal][1], observed[signal][1])

        if observed.get("inside", (None, None))[1] == "native_simulator":
            native_inside_states[tick] = z["inside"]
        if all(observed.get(k, (None, None))[1] == "native_simulator" for k in ("held", "inside")):
            native_hold_states[tick] = (z["held"], z["inside"])
        if z.get("inside") is True and type(z.get("held")) is bool and tick in native_hold_states:
            counts["released_inside"] += 1
            if edge("held", False) and native_hold_states.get(tick-1, (None, None))[0] is True:
                pending = (tick, tick, 1)
        if pending and tick != pending[0]:
            start, last, n = pending
            if tick != last+1 or native_hold_states.get(tick) != (False, True):
                pending = None
            elif n == 2:
                # Credit from the third verified sample, so the seek point
                # marks the actual confirmation, not a one-frame artifact.
                add("released_inside", tick, start-1, "native_simulator")
                pending = None
            else:
                pending = (start, tick, n+1)

        if type(z.get("open")) is bool and type(z.get("inside")) is bool:
            counts["closed_inside"] += 1
            if z["inside"] and edge("open", False):
                add("closed_inside", tick, prev["open"][1], observed["open"][1])
        if "toggled_on" in z and (z.get("inside") is False or z.get("open") is True or
                                   (z.get("inside") is True and z.get("open") is False)):
            counts["ready_start"] += 1
            counts["early_start"] += 1
            if edge("toggled_on", True):
                good = z.get("inside") is True and z.get("open") is False
                add("ready_start" if good else "early_start", tick, prev["toggled_on"][1], observed["toggled_on"][1])
        for k, (value, _) in observed.items():
            prev[k] = (value, tick)

    # Only exact native held→free edges start a placement interval.
    # Compare actual elapsed action ticks, not sample counts or video FPS.
    dense = (steps > 1 and all(t in native_hold_states for t in range(1, steps + 1)))
    releases = [t for t, x in sorted(native_hold_states.items())
                if x == (False, True) and native_hold_states.get(t-1, (None, None))[0] is True]
    uncertain = not dense
    for release in releases:
        t = release
        while t + 1 <= steps and native_hold_states.get(t + 1) == (False, True):
            t += 1
        if required_ticks is not None and t-release >= required_ticks:
            add("stable_inside", release+required_ticks, release-1, "native_simulator")
        elif required_ticks is None or t == steps or t + 1 not in native_hold_states:
            uncertain = True
        if native_hold_states.get(t+1) == (False, False):
            add("placement_lost", t+1, t, "native_simulator")
    terminal = native_inside_states.get(steps)
    if terminal is True:
        add("inside_terminal", steps, max(0, steps-1), "native_terminal_motion")
    events = {}
    for key in LABELS:
        hit = hits[key]
        events[key] = dict(status="observed" if hit else "not_observed" if counts[key]>1 else "unknown",
                           observed_samples=counts[key], first=hit[0] if hit else None, count=len(hit))
    for key, known, samples in (
        ("released_inside", dense, len(native_hold_states)),
        ("stable_inside", not uncertain, len(native_hold_states)),
        ("placement_lost", dense, len(native_hold_states)),
        ("inside_terminal", terminal is not None, int(terminal is not None)),
    ):
        hit = hits[key]
        events[key] = dict(status="observed" if hit else "not_observed" if known else "unknown",
                           observed_samples=samples, first=hit[0] if hit else None, count=len(hit))
    ordered = []
    last = -1
    for key in ORDER:
        match = next((ev for ev in hits[key] if ev["tick"] > last
                      and ev["after_tick"] >= last), None)
        if match is None:
            break
        ordered.append(dict(id=key,**match))
        last=match["tick"]
    # Peak-opening bins describe a verified trajectory starting near closed.
    # A partial trace or already-open initial door must not be classified.
    door_angles.sort()
    door = dict(samples=len(door_angles), maximum_deg=None, initial_deg=None,
                peak_tick=None, bin="unknown")
    if door_angles:
        peak_tick, peak = max(door_angles, key=lambda x:x[1])
        door.update(maximum_deg=peak, initial_deg=door_angles[0][1], peak_tick=peak_tick)
        dense = (len(door_angles)>1 and door_angles[0][0] in (0,1) and
                 door_angles[-1][0]==steps and
                 all(b[0]==a[0]+1 for a,b in zip(door_angles,door_angles[1:])))
        if dense and abs(door["initial_deg"])<3:
            door["bin"] = "not_moved" if peak<3 else "partial" if peak<87 else "near_full"
    return dict(schema=SCHEMA,steps=steps,success=success,events=events,ordered=ordered,
                **({"near_microwave_edges":hits["near_microwave"],
                    "last_away_tick":max((t for t,signals in by_tick.items()
                                          if signals.get("near_microwave",(None,None))[0] is False), default=-1)}
                   if collision_edges else {}),
                door=door, matrix_version=MATRIX_VERSION,
                placement_definition=dict(stable_seconds=STABLE_SECONDS,
                    control_hz=verified_rate, required_elapsed_ticks=required_ticks,
                    release_ticks=releases,
                    source="native_action_clock" if verified_rate else None),
                hold_tracking=dict(status="unknown", p50_mm=None, p95_mm=None,
                    sign_persistence=None, source=None,
                    reason="A2: missing verified same-tick world TCP target, actual TCP and gravity"),
                next_stage=ORDER[len(ordered)] if len(ordered)<len(ORDER) else None,
                evidence=dict(legacy=bool(legacy_rows),motion=bool(motion_rows),
                              spatial=native_spatial,tactile=tactile),
                legacy_progress=(legacy_progress if type(legacy_progress) in (int,float)
                                 and 0<=legacy_progress<=100 else None))


def batch(items, *, total):
    """Keep absent evidence and non-successes as distinct denominators."""
    validity = episode_validity_summary(items)
    counts = {key: Counter() for key in LABELS}
    progress = []
    instances = Counter()
    success = tactile = spatial = 0
    for item in items:
        flow = item.get("flow")
        if item.get("valid") is False:
            continue
        if item.get("instance_id") is not None:
            instances[item["instance_id"]] += 1
        if item.get("valid") is not True:
            continue
        success += item.get("success") is True
        if flow:
            if flow["legacy_progress"] is not None:
                progress.append(flow["legacy_progress"])
            tactile += flow["evidence"]["tactile"]
            spatial += flow["evidence"]["spatial"]
        for key in LABELS:
            counts[key][flow["events"][key]["status"] if flow else "unknown"] += 1
    return dict(schema=SCHEMA,total=total,shown=len(items),valid=validity["episodes_valid"],
                successful=success,invalid=validity["episodes_invalid"],
                validity_unknown=validity["episodes_validity_unknown"],instances=dict(sorted(instances.items())),
                milestones=[dict(id=key,label=label,observed=counts[key]["observed"],
                                not_observed=counts[key]["not_observed"],unknown=counts[key]["unknown"])
                            for key,label in LABELS.items()],
                legacy_mean=sum(progress)/len(progress) if progress else None,
                legacy_count=len(progress),spatial_count=spatial,tactile_count=tactile,
                rows=items)


def research_matrix(items):
    """Mergeable page counts for the exact registered batch, not a new score."""
    valid = [r for r in items if r.get("valid") is True]
    def cell(states):
        return {key: states.count(key) for key in ("observed", "not_observed", "unknown")}
    events = {key: cell([(r.get("flow") or {}).get("events",{}).get(key,{}).get("status","unknown")
                         for r in valid]) for key in LABELS}
    events["official_success"] = cell(["observed" if r.get("success") is True else
        "not_observed" if r.get("success") is False else "unknown" for r in valid])
    diagnoses = [(r.get("flow") or {}).get("diagnosis") or {} for r in valid]
    kinds = {}
    groups = {**FAILURE_GROUPS, **{k:(k,) for k in EXTRA_KINDS}}
    groups.update({k:(k,) for ks in FAILURE_GROUPS.values() for k in ks})
    for key, names in groups.items():
        count = Counter()
        for d in diagnoses:
            entries = [d.get("kinds",{}).get(k,{}) for k in names]
            if any(e.get("observed") is True for e in entries):
                count["confirmed"] += 1
            elif any(e.get("candidate") is True for e in entries):
                count["candidate_only"] += 1
            elif all(e.get("eligible") is True for e in entries):
                count["not_observed"] += 1
            else:
                count["unknown"] += 1
        kinds[key] = {k: count[k] for k in ("confirmed", "candidate_only", "not_observed", "unknown")}
    recovery = Counter()
    for d in diagnoses:
        recovery.update(d.get("recovery",{}))
    from .task40_operations import counts as operation_counts
    return dict(version=MATRIX_VERSION, scope="page", valid=len(valid),
                operation_mvp=operation_counts(items),
                validity_unknown=sum(r.get("valid") is not True and r.get("valid") is not False for r in items),
                events=events, motion=kinds,
                recovery={key:recovery[key] for key in ("recovered", "not_recovered", "unknown", "retry_observed")},
                hold_tracking=dict(known=0, unknown=len(valid), unit="mm",
                                   p50_mm=None,p95_mm=None,sign_persistence=None))

ORDERED_REPORT_SCHEMA = "task40-ordered-stage-report-v1"


def ordered_report(items):
    """Stage progression, not a replacement official score.

    Only explicit valid=True rows enter the scientific denominator. A gap in
    source evidence prevents credit or rejection of subsequent ordered stages.
    Independent event observations are retained separately for out-of-order acts.
    """
    counts = {key: Counter() for key in ORDER}
    event_counts = {key: Counter() for key in LABELS}
    rows = []
    invalid = unknown_validity = valid = 0
    for item in items:
        row = {k: item.get(k) for k in ("key", "episode_index", "instance_id", "rollout_id", "seed", "steps", "valid", "termination_reason", "video_file")}
        flow = item.get("flow") or {}
        events = flow.get("events") or {}
        observed = [e.get("id") for e in (flow.get("ordered") or [])]
        # A malformed/non-prefix order cannot be used as evidence.
        if observed != list(ORDER[:len(observed)]):
            observed = []
            events = {}
        statuses = {}
        prefix = True
        gap_unknown = False
        for key in ORDER:
            if gap_unknown:
                status = "unknown"
            elif prefix and key in observed:
                status = "reached"
            elif not prefix:
                status = "not_reached"
            elif events.get(key, {}).get("status") not in ("observed", "not_observed"):
                status = "unknown"
                prefix = False
                gap_unknown = True
            else:
                status = "not_reached"
                prefix = False
            statuses[key] = status
        if row["valid"] is False:
            invalid += 1
        elif row["valid"] is not True:
            unknown_validity += 1
        else:
            valid += 1
            for k, v in statuses.items():
                counts[k][v] += 1
            for k in LABELS:
                v = events.get(k, {}).get("status")
                event_counts[k][v if v in ("observed", "not_observed") else "unknown"] += 1
        row.update(stages=statuses if row["valid"] is True else {},
                   ordered=flow.get("ordered", []) if row["valid"] is True and events else [],
                   events={k: {"status": events.get(k, {}).get("status", "unknown"),
                               "first": events.get(k, {}).get("first")} for k in LABELS}
                   if row["valid"] is True else {},
                   reason=item.get("reason"), next_stage=next((k for k in ORDER if statuses[k]!="reached"), None) if row["valid"] is True else None,
                   door=flow.get("door") if row["valid"] is True else None)
        rows.append(row)
    return dict(schema=ORDERED_REPORT_SCHEMA, total=len(items), valid=valid,
                invalid=invalid, validity_unknown=unknown_validity,
                stages=[dict(id=k, label=LABELS[k], **{v: counts[k][v] for v in
                         ("reached", "not_reached", "unknown")}) for k in ORDER],
                events=[dict(id=k, label=LABELS[k], **{v: event_counts[k][v] for v in
                         ("observed", "not_observed", "unknown")}) for k in LABELS],
                rows=rows)
