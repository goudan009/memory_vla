"""First opening evidence, not a detector of intent or a task success predicate."""
from collections import Counter
import hashlib
import json
import math

from .failure_timeline import CONFIG, asdict, distance, normalize_truth, vec

SCHEMA = "task40-door-attempts-v1"
_ARMS = {"left": 14, "right": 22}
_MAX_DETAIL = 24
RULE_FINGERPRINT = hashlib.sha256(json.dumps(
    [SCHEMA, CONFIG["gripper_closed_command"], CONFIG["microwave_origin_proximity_m"],
     CONFIG["attempt_observation_ticks"], 3, 87], separators=(",", ":")).encode()).hexdigest()
_PHASES = ("tracking_stall", "joint_limit", "tracking_resistance", "tracking_lag",
           "contact_associated_blockage", "door_motion_stalled")


def _point(tick, signal, **values):
    return dict(tick=tick, signal=signal, **values)


def analyze(rows, *, steps, control_hz=None, timeline=None, source=None):
    candidates, attempts, toggles = [], [], []
    coverage = Counter()
    arms_far_at = {}
    previous = active = first_open = None
    gap = False
    for row in rows:
        tick = row["tick"]
        if type(tick) is not int or not 1 <= tick <= steps or (previous and tick <= previous[0]):
            raise ValueError("contradictory Task40 opening trace time")
        contiguous = bool(previous and tick == previous[0] + 1)
        spatial = asdict(row.get("spatial_truth"))
        truth = normalize_truth(spatial.get("task40_interaction"))
        held = tuple(truth["microwave_held_by_arm"].get(arm) for arm in _ARMS)
        holds = True if True in held else False if held == (False, False) else None
        previous_holds = previous[1] if contiguous else None
        angles = truth["door_angle_rad"]
        angle = math.degrees(angles) if angles is not None else None
        coverage["motion"] += 1
        coverage["opening_truth"] += truth["open"] is not None
        coverage["lateral_grip"] += holds is not None
        coverage["door_angle"] += angle is not None
        coverage["button_truth"] += truth["toggled_on"] is not None
        opening = truth["inside"] is False and truth["open"] is False and first_open is None

        if not contiguous and active:
            active["end_reason"] = "gap"
            active["outcome"] = "unknown"
            active = None
        if previous and not contiguous:
            gap = True
            arms_far_at.clear()

        # A right/left close command near the appliance origin is only a proxy.
        # A new physical attempt below still needs actual grasp and a distinct approach.
        act = row.get("action")
        distances = {}
        for arm, index in _ARMS.items():
            p = distance(dict(eef=spatial.get("eef_poses") or
                {side: {"position": pos} for side, pos in asdict(row.get("eef_world_m")).items()},
                targets=spatial.get("targets")), arm, "microwave")
            distances[arm] = p
            if opening and p is not None and vec(act, 23):
                coverage["close_proxy_arm_ticks"] += 1
                if holds is False and p > CONFIG["microwave_origin_proximity_m"] and act[index] > CONFIG["gripper_closed_command"]:
                    arms_far_at[arm] = tick
                prev_act = previous[2] if contiguous else None
                if (vec(prev_act, 23) and prev_act[index] > CONFIG["gripper_closed_command"] >= act[index]
                        and p <= CONFIG["microwave_origin_proximity_m"]):
                    old = next((x for x in reversed(candidates) if x["arm"] == arm), None)
                    # Merge short chatter within the existing grasp-observation window.
                    if old and tick-old["last_edge_tick"] <= CONFIG["attempt_observation_ticks"] and (
                            arms_far_at.get(arm, -1) <= old["last_edge_tick"]):
                        old["last_edge_tick"] = tick
                        old["edges"] += 1
                    else:
                        candidates.append(_point(tick,"near_appliance_close_proxy",arm=arm,
                            distance_m=p,last_edge_tick=tick,edges=1,withdrawn_tick=arms_far_at.get(arm)))
        if opening and holds is True and previous_holds is False and active is None:
            arms = [arm for arm, value in zip(_ARMS, held) if value is True]
            lead = next((c for c in reversed(candidates) if c["arm"] in arms
                         and 0 <= tick-c["last_edge_tick"] <= CONFIG["attempt_observation_ticks"]), None)
            prior = attempts[-1] if attempts else None
            reset_cue = (lead.get("withdrawn_tick") if lead else None)
            reentry = bool(prior and prior.get("outcome") == "not_opened_at_release"
                           and reset_cue is not None and prior["end_tick"] < reset_cue < lead["tick"])
            active = dict(attempt_id=f"a{len(attempts)+1:02}",start_tick=tick,
                          grip=_point(tick,"microwave_held_by_arm",arms=arms),
                          close_proxy=dict(lead) if lead else None,
                          end_tick=tick,end_reason=None,outcome="unknown",
                          reentry_from_previous="confirmed" if reentry else "unknown" if prior else "not_applicable",
                          handle_pose="unknown",native_open_tick=None,first_motion_tick=None,peak_deg=angle,
                          initial_door_deg=angle,opened_samples=0,angle_samples=0)
            attempts.append(active)
        if active:
            active["end_tick"] = tick
            if angle is not None:
                active["angle_samples"] += 1
                active["peak_deg"] = max(x for x in (active["peak_deg"],angle) if x is not None)
                if (active["initial_door_deg"] is not None
                        and angle-active["initial_door_deg"] >= 3 and active["first_motion_tick"] is None):
                    active["first_motion_tick"] = tick
            if truth["open"] is not None:
                active["opened_samples"] += 1
                if truth["open"] is True and active["native_open_tick"] is None:
                    active["native_open_tick"] = tick
                    active["outcome"] = "native_open_observed"
            if holds is not True:
                released = holds is False and previous_holds is True
                active["end_reason"] = "grip_release" if released else "missing_grip_observation"
                if (released and active["native_open_tick"] is None
                        and active["opened_samples"] == tick-active["start_tick"]+1):
                    active["outcome"] = "not_opened_at_release"
                active = None
        previous_truth = previous[3] if contiguous else {}
        if first_open is None and previous_truth.get("open") is False and truth["open"] is True:
            first_open = _point(tick, "native_open_predicate")
        if previous_truth.get("toggled_on") is False and truth["toggled_on"] is True:
            if truth["inside"] is False or truth["open"] is True:
                toggles.append(_point(tick,"early_toggle",door_open=truth["open"],bag_inside=truth["inside"],
                                      intent="unknown"))
        previous = (tick, holds, act, truth)
    if active and active["end_reason"] is None:
        active["end_reason"] = "terminal" if previous[0] == steps else "trace_ends_early"

    earliest = attempts[0] if attempts else None
    associated_candidates = {a["close_proxy"]["tick"] for a in attempts if a["close_proxy"] is not None}
    earlier_proxy = bool(earliest and any(c["tick"] < earliest["start_tick"] and
                         c["tick"] not in associated_candidates for c in candidates))
    chronological_start = bool(rows and rows[0]["tick"] == 1 and not gap)
    exact_first = earliest if chronological_start and not earlier_proxy else None
    first_is_failed = bool(exact_first and exact_first["outcome"] == "not_opened_at_release")
    follow = next((a for a in attempts[1:] if a["reentry_from_previous"] == "confirmed"), None) if first_is_failed else None
    paused_before_result = bool(first_is_failed and previous and previous[0] < steps)
    retry_status = ("confirmed" if follow else "truncated" if paused_before_result else "unknown"
                    if first_is_failed or not exact_first else "not_applicable")
    # An opened predicate does not imply a particular angle or state carried into later skills.
    recovery = ("native_open_observed" if follow and follow["native_open_tick"] is not None else
                "unknown" if retry_status in ("confirmed","unknown","truncated") else "not_applicable")
    from_tick = earliest["start_tick"] if earliest else None
    through_tick = earliest["end_tick"] if earliest else None
    anomalies = []
    if earliest:
        for evt in (timeline or {}).get("events", []):
            if (evt.get("kind") in _PHASES and type(evt.get("start_tick")) is int
                    and type(evt.get("end_tick")) is int and evt["start_tick"] <= through_tick
                    and evt["end_tick"] >= from_tick):
                anomalies.append(dict(kind=evt["kind"],start_tick=evt["start_tick"],end_tick=evt["end_tick"],
                                      confidence=evt.get("confidence"),source="failure_timeline"))
        anomalies.sort(key=lambda e: e["start_tick"])
    for attempt in attempts:
        extent = attempt["peak_deg"]
        complete_angles = attempt["angle_samples"] == attempt["end_tick"]-attempt["start_tick"]+1
        attempt["door_extent"] = ("near_full_observed" if extent is not None and extent >= 87 else
                                  "partial_observed" if extent is not None and extent >= 3 else
                                  "not_moved_observed" if complete_angles else "unknown")
    return dict(schema=SCHEMA, rule_fingerprint=RULE_FINGERPRINT, source=source or {},
                steps=steps, control_hz=control_hz,
                coverage=dict(coverage), handle_pose="unknown", post_processing_readback="unknown",
                first_attempt_basis="first confirmed microwave interaction, not verified initial handle contact",
                first_attempt_status=("observed_grip" if exact_first else "candidate" if candidates else "unknown"),
                first_attempt=exact_first, earliest_confirmed_grip=earliest, first_native_open=first_open,
                retry_status=retry_status,recovery=recovery,
                attempts=attempts[:_MAX_DETAIL],attempts_total=len(attempts),
                close_proxies=candidates[:_MAX_DETAIL],close_proxies_total=len(candidates),
                early_toggles=toggles[:_MAX_DETAIL],early_toggles_total=len(toggles),
                overlapping_execution_anomalies=anomalies[:_MAX_DETAIL])


def counts(items):
    """Episode-level only: missing scope and truncated windows are not negatives."""
    result = Counter()
    for item in items:
        if item.get("valid") is not True:
            continue
        door = (item.get("flow") or {}).get("door_attempts", {})
        result["first_"+door.get("first_attempt_status","unknown")] += 1
        result["retry_"+door.get("retry_status","unknown")] += 1
        result["recovery_"+door.get("recovery","unknown")] += 1
    return dict(result)
