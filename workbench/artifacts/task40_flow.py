"""Measured Task40 full-rollout events; separate from official scoring."""
from collections import Counter
import math

SCHEMA = "task40-full-flow-v1"
LABELS = {
    "near_microwave": "接近微波炉", "open": "门曾打开",
    "near_countertop": "接近放袋台面", "off_support": "袋曾离台",
    "held": "抓持确认", "inside": "袋曾进入炉腔",
    "released_inside": "松爪后稳定在炉内", "closed_inside": "袋在炉内时关门",
    "started": "曾启动（含提前）", "ready_start": "袋内关门后启动",
    "early_start": "提前启动", "cooked": "爆米花熟化",
}
ORDER = ("near_microwave", "open", "near_countertop", "held", "inside",
         "released_inside", "closed_inside", "ready_start", "cooked")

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
                           first_tick=first.get("start_tick") if first else None)
    rec = Counter()
    for event in events:
        if event.get("kind") == "grasp_attempt_failed":
            observation = event.get("recovery_observation")
            rec["recovered" if event.get("recovered") is True else
                "not_recovered" if observation and event.get("recovered") is False else "unknown"] += 1
            if observation and observation.get("retry_ticks"):
                rec["retry_observed"] += 1
        elif event.get("operation_recovery"):
            status = event["operation_recovery"].get("status")
            rec[{"recovered":"recovered","not_recovered_in_window":"not_recovered"}.get(status,"unknown")] += 1
    return dict(schema=DIAGNOSIS_SCHEMA, timeline_schema=timeline.get("schema"),
                kinds=kinds, recovery=dict(rec))



def analyze(legacy_rows, motion_rows, *, steps, success, legacy_progress=None):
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

        if z.get("inside") is True and type(z.get("held")) is bool:
            counts["released_inside"] += 1
            if edge("held", False) and prev["held"][1] == tick-1:
                pending = (tick, tick, 1)
        if pending and tick != pending[0]:
            start, last, n = pending
            if tick != last+1 or z.get("inside") is not True or z.get("held") is not False:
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

    events = {}
    for key in LABELS:
        hit = hits[key]
        events[key] = dict(status="observed" if hit else "not_observed" if counts[key]>1 else "unknown",
                           observed_samples=counts[key], first=hit[0] if hit else None, count=len(hit))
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
                door=door,
                next_stage=ORDER[len(ordered)] if len(ordered)<len(ORDER) else None,
                evidence=dict(legacy=bool(legacy_rows),motion=bool(motion_rows),
                              spatial=native_spatial,tactile=tactile),
                legacy_progress=(legacy_progress if type(legacy_progress) in (int,float)
                                 and 0<=legacy_progress<=100 else None))


def batch(items, *, total):
    """Keep absent evidence and non-successes as distinct denominators."""
    counts = {key: Counter() for key in LABELS}
    progress = []
    instances = Counter()
    success = invalid = tactile = spatial = 0
    for item in items:
        flow = item.get("flow")
        if item.get("valid") is False:
            invalid += 1
            continue
        if item.get("instance_id") is not None:
            instances[item["instance_id"]] += 1
        success += item.get("success") is True
        if flow:
            if flow["legacy_progress"] is not None:
                progress.append(flow["legacy_progress"])
            tactile += flow["evidence"]["tactile"]
            spatial += flow["evidence"]["spatial"]
        for key in LABELS:
            counts[key][flow["events"][key]["status"] if flow else "unknown"] += 1
    return dict(schema=SCHEMA,total=total,shown=len(items),valid=len(items)-invalid,
                successful=success,invalid=invalid,instances=dict(sorted(instances.items())),
                milestones=[dict(id=key,label=label,observed=counts[key]["observed"],
                                not_observed=counts[key]["not_observed"],unknown=counts[key]["unknown"])
                            for key,label in LABELS.items()],
                legacy_mean=sum(progress)/len(progress) if progress else None,
                legacy_count=len(progress),spatial_count=spatial,tactile_count=tactile,
                rows=items)
