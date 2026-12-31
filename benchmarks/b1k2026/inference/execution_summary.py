"""Pure post-run summaries of existing B1K2026 inference/application receipts.

This module is deliberately not imported by the serving path.  It never writes
artifacts and reports unavailable pre-safety or request-attempt evidence as
unknown rather than treating missing rows as zero.
"""
from math import isclose, isfinite, radians, degrees
from collections.abc import Mapping

from .action_safety import POSITION_CHANNELS, POSITION_LIMITS


_POSITION_NAMES = (
    "torso_joint1", "torso_joint2", "torso_joint3", "torso_joint4",
    *(f"left_arm_joint{i}" for i in range(1, 8)),
    *(f"right_arm_joint{i}" for i in range(1, 8)),
)
_CHANNEL_GROUP = {
    **{channel: "torso" for channel in range(3, 7)},
    **{channel: "left_arm" for channel in range(7, 14)},
    **{channel: "right_arm" for channel in range(15, 22)},
}
_POSITION_LIMIT_BY_CHANNEL = dict(zip(POSITION_CHANNELS, POSITION_LIMITS))
_POSITION_NAME_BY_CHANNEL = dict(zip(POSITION_CHANNELS, _POSITION_NAMES))
_ACKED = "client_application_acknowledged"


def _sequence(value, name):
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple of records")
    if any(not isinstance(row, Mapping) for row in value):
        raise ValueError(f"{name} contains a non-object record")
    return list(value)


def _integer(value):
    return type(value) is int


def _vector(value):
    if not isinstance(value, (list, tuple)) or len(value) != 23:
        return None
    if any(type(item) not in (int, float) or not isfinite(float(item)) for item in value):
        return None
    return tuple(float(item) for item in value)


def _same_action(left, right, *, abs_tol=1e-6):
    return (left is not None and right is not None
            and all(isclose(a, b, rel_tol=0, abs_tol=abs_tol)
                    for a, b in zip(left, right)))


def _single_identity(rows, key, label):
    values = {row.get(key) for row in rows if row.get(key) is not None}
    if len(values) > 1:
        raise ValueError(f"mixed {label} identities in one episode summary")
    return next(iter(values), None)


def _ordered_ticks(rows, key, *, contiguous):
    values = [row.get(key) for row in rows]
    if any(not _integer(value) or value < 1 for value in values):
        return False
    if any(right <= left for left, right in zip(values, values[1:])):
        return False
    return not contiguous or all(right == left + 1 for left, right in zip(values, values[1:]))


def _base(episode_id, control_mode, execution_steps, expected_control_steps):
    if not isinstance(episode_id, str) or not episode_id.strip():
        raise ValueError("episode_id is required to keep evidence episode-scoped")
    if expected_control_steps is not None and (
            not _integer(expected_control_steps) or expected_control_steps < 1):
        raise ValueError("expected_control_steps must be a positive integer")
    if execution_steps is not None and (not _integer(execution_steps) or execution_steps < 1):
        raise ValueError("execution_steps must be a positive integer")
    return dict(
        schema="b1k2026-inference-execution-summary-v1",
        identity={"episode_id": episode_id, "connection_id": None, "epoch": None},
        status="incomplete",
        control_mode=control_mode if isinstance(control_mode, str) and control_mode else "unknown",
        execution_steps=execution_steps,
        expected_control_steps=expected_control_steps,
        prediction={
            "pre_te_or_full_chunk_action": "unknown",
            "native_action_before_mux_safety": "unknown",
            "measured_state": "unknown",
        },
        actions={
            "server_rows": 0,
            "applied_rows": None,
            "acknowledged_control_steps": None,
            "unacknowledged_request_count": None,
            "applied_common_mismatches": None,
            "server_applied_action_mismatch_ticks": None,
        },
        position={
            "status": "unknown",
            "denominator": 0,
            "observed_ticks": 0,
            "changed_ticks": None,
            "gt_0_1_deg_ticks": None,
            "by_joint": {},
        },
        replanning={"count": None, "chunk_lengths": None, "effective_steps": execution_steps},
    )


def _summarize_action_mux(summary, server, applied, common, expected):
    if not server:
        raise ValueError("Action Mux summary requires action_mux_server rows")
    summary["actions"]["server_rows"] = len(server)
    connection = _single_identity(server + applied, "connection_id", "connection")
    summary["identity"]["connection_id"] = connection
    server_ticks = [row.get("tick") for row in server]
    if not _ordered_ticks(server, "tick", contiguous=True):
        summary["status"] = "incomplete"
        summary["position"]["status"] = "invalid_or_noncontiguous_server_ticks"
        return summary

    applied_by_tick = {}
    if applied and not _ordered_ticks(applied, "tick", contiguous=True):
        summary["position"]["status"] = "invalid_or_noncontiguous_applied_ticks"
        return summary
    for row in applied:
        tick = row.get("tick")
        if not _integer(tick) or tick in applied_by_tick:
            summary["position"]["status"] = "invalid_or_duplicate_applied_tick"
            return summary
        applied_by_tick[tick] = row
    aligned_applied = [applied_by_tick[tick] for tick in server_ticks if tick in applied_by_tick]
    complete_apply = len(aligned_applied) == len(server) == len(applied)
    summary["actions"]["applied_rows"] = len(applied)
    summary["actions"]["acknowledged_control_steps"] = len(aligned_applied) if complete_apply else None
    if applied:
        if not complete_apply:
            summary["position"]["status"] = "incomplete_server_applied_tick_coverage"
            return summary
        if any(row.get("event") not in (None, "action_mux_applied") for row in applied):
            summary["position"]["status"] = "invalid_applied_event"
            return summary
        if any(row.get("connection_id") not in (None, connection) for row in applied):
            raise ValueError("Action Mux server/applied connection identity mismatch")
        command_mismatches = 0
        for server_row, applied_row in zip(server, aligned_applied):
            sent, executed = _vector(server_row.get("a_final")), _vector(applied_row.get("applied_action"))
            command_mismatches += int(not _same_action(sent, executed))
        summary["actions"]["server_applied_action_mismatch_ticks"] = command_mismatches
        if any(row.get("dispatch_status") not in (None, _ACKED) for row in server):
            # Legacy unconfirmed server rows can still be joined to the client's
            # durable applied receipt; the receipt is the confirmation source.
            summary["actions"]["server_dispatch_status"] = "contains_unconfirmed_or_legacy_rows"

    common_by_tick = {}
    for row in common:
        if row.get("event") != "step":
            continue
        tick = row.get("tick")
        if not _integer(tick) or tick in common_by_tick:
            summary["position"]["status"] = "invalid_or_duplicate_common_tick"
            return summary
        common_by_tick[tick] = row
    if common:
        if not applied or not complete_apply:
            summary["position"]["status"] = "common_trace_without_complete_applied_receipts"
            return summary
        mismatches = 0
        controls = [row.get("control_tick") for row in aligned_applied]
        if controls != list(range(1, len(controls) + 1)):
            summary["position"]["status"] = "invalid_or_noncontiguous_control_ticks"
            return summary
        for row in aligned_applied:
            common_tick = row.get("control_tick")
            trace = common_by_tick.get(common_tick)
            action = _vector(row.get("applied_action"))
            trace_action = _vector(trace.get("action")) if trace else None
            if trace is None or action is None or trace_action is None:
                mismatches += 1
            elif not _same_action(action, trace_action):
                mismatches += 1
        summary["actions"]["applied_common_mismatches"] = mismatches
        if (len(common_by_tick) != len(aligned_applied)
                or sorted(common_by_tick) != list(range(1, len(common_by_tick) + 1))):
            summary["position"]["status"] = "incomplete_common_trace_coverage"
            return summary

    expected_count = expected if expected is not None else len(server)
    summary["position"]["denominator"] = expected_count
    pair_count = 0
    changed_ticks = gt_ticks = 0
    by_joint = {
        name: dict(changed_ticks=0, gt_0_1_deg_ticks=0,
                   safety_clamp_ticks=0, maximum_delta_deg=0.0)
        for name in _POSITION_NAMES
    }
    source_unknown = False
    source_rows = 0
    override_ticks = 0
    measured_rows = sum(
        _vector(row.get("measured_q_actual")) is not None
        or isinstance(row.get("q_actual"), (list, tuple))
        for row in aligned_applied
    )
    summary["prediction"]["native_action_before_mux_safety"] = "recorded" if server else "unknown"
    summary["prediction"]["measured_state"] = "recorded" if measured_rows else "unknown"
    for row in server:
        before, after = _vector(row.get("a_vla")), _vector(row.get("a_final"))
        if before is None or after is None:
            continue
        pair_count += 1
        row_changed = row_gt = False
        source = row.get("source")
        if isinstance(source, Mapping):
            source_rows += 1
            if any(source.get(group) not in ("MODEL",) for group in ("torso", "left_arm", "right_arm")):
                override_ticks += 1
        else:
            source_unknown = True
        for channel in POSITION_CHANNELS:
            name = _POSITION_NAME_BY_CHANNEL[channel]
            delta = abs(before[channel] - after[channel])
            joint = by_joint[name]
            if delta:
                joint["changed_ticks"] += 1
                row_changed = True
            if delta > radians(0.1):
                joint["gt_0_1_deg_ticks"] += 1
                row_gt = True
            joint["maximum_delta_deg"] = max(joint["maximum_delta_deg"], degrees(delta))
            group = _CHANNEL_GROUP[channel]
            if isinstance(source, Mapping) and source.get(group) == "MODEL":
                lower, upper = _POSITION_LIMIT_BY_CHANNEL[channel]
                clipped = min(max(before[channel], lower), upper)
                if before[channel] != clipped and isclose(after[channel], clipped, rel_tol=0, abs_tol=1e-6):
                    joint["safety_clamp_ticks"] += 1
            else:
                source_unknown = True
        changed_ticks += int(row_changed)
        gt_ticks += int(row_gt)

    complete_vectors = pair_count == len(server) == expected_count
    summary["position"].update(
        status="complete" if complete_vectors else "incomplete_action_pair_coverage",
        observed_ticks=pair_count,
        changed_ticks=changed_ticks if complete_vectors else None,
        gt_0_1_deg_ticks=gt_ticks if complete_vectors else None,
        by_joint=by_joint if complete_vectors else {},
    )
    summary["actions"]["model_override_ticks"] = override_ticks if source_rows == len(server) else None
    summary["actions"]["request_attempt_count"] = None
    if common and summary["actions"]["applied_common_mismatches"]:
        summary["position"]["status"] = "applied_common_action_mismatch"
        summary["position"]["changed_ticks"] = None
        summary["position"]["gt_0_1_deg_ticks"] = None
        summary["position"]["by_joint"] = {}
    if not complete_apply or (expected is not None and len(server) != expected):
        summary["status"] = "incomplete"
    elif complete_vectors:
        summary["status"] = "complete"
    if source_unknown and complete_vectors:
        for channel in POSITION_CHANNELS:
            name = _POSITION_NAME_BY_CHANNEL[channel]
            if any(not isinstance(row.get("source"), Mapping)
                   or row["source"].get(_CHANNEL_GROUP[channel]) != "MODEL" for row in server):
                by_joint[name]["safety_clamp_ticks"] = None
    return summary


def _summarize_stage(summary, stage_rows, common, expected):
    if not stage_rows:
        raise ValueError("stage K16 summary requires stage_chunk_applied rows")
    summary["actions"]["server_rows"] = None
    summary["actions"]["applied_rows"] = len(stage_rows)
    summary["identity"]["connection_id"] = _single_identity(stage_rows, "connection_id", "connection")
    epochs = {row.get("epoch") for row in stage_rows}
    if len(epochs) != 1 or any(not _integer(value) for value in epochs):
        raise ValueError("stage K16 summary requires one reset epoch per episode")
    summary["identity"]["epoch"] = next(iter(epochs))
    if any(row.get("execution_steps") != 16 for row in stage_rows):
        raise ValueError("stage K16 records must retain the native K16 protocol")
    summary["execution_steps"] = 16
    summary["replanning"]["effective_steps"] = 16
    ticks = [row.get("tick") for row in stage_rows]
    controls = [row.get("control_tick") for row in stage_rows]
    if (not _ordered_ticks(stage_rows, "tick", contiguous=True)
            or controls != list(range(1, len(stage_rows) + 1))):
        summary["position"]["status"] = "incomplete_or_out_of_order_stage_ticks"
        summary["position"]["denominator"] = expected if expected is not None else len(stage_rows)
        return summary
    if any(row.get("event") != "stage_chunk_applied" or row.get("dispatch_status") != _ACKED
           for row in stage_rows):
        summary["position"]["status"] = "incomplete_stage_application_acknowledgements"
        return summary
    chunk_indices = [row.get("chunk_index") for row in stage_rows]
    if chunk_indices != [index % 16 for index in range(len(stage_rows))]:
        raise ValueError("stage K16 receipt chunk indices are not ordered")
    action_mismatch = 0
    for row in stage_rows:
        final, applied = _vector(row.get("a_final")), _vector(row.get("a_applied"))
        if final is None or applied is None:
            summary["position"]["status"] = "incomplete_stage_action_vectors"
            summary["position"]["denominator"] = expected if expected is not None else len(stage_rows)
            return summary
        action_mismatch += int(not _same_action(final, applied))
    common_by_tick = {}
    for row in common:
        if row.get("event") != "step":
            continue
        tick = row.get("tick")
        if not _integer(tick) or tick in common_by_tick:
            summary["position"]["status"] = "invalid_or_duplicate_common_tick"
            return summary
        common_by_tick[tick] = row
    common_mismatches = None
    if common:
        common_mismatches = 0
        for row in stage_rows:
            trace = common_by_tick.get(row["control_tick"])
            command = _vector(row.get("a_applied"))
            actual = _vector(trace.get("action")) if trace else None
            common_mismatches += int(not _same_action(command, actual))
        if (len(common_by_tick) != len(stage_rows)
                or sorted(common_by_tick) != list(range(1, len(common_by_tick) + 1))):
            summary["position"]["status"] = "incomplete_common_trace_coverage"
            return summary
    lengths = []
    current = 0
    for index in chunk_indices:
        if index == 0 and current:
            lengths.append(current)
            current = 0
        current += 1
    if current:
        lengths.append(current)
    if any(length > 16 for length in lengths):
        raise ValueError("stage K16 chunk exceeds its native horizon")
    summary["replanning"] = dict(count=len(lengths), chunk_lengths=lengths, effective_steps=16)
    summary["actions"].update(
        acknowledged_control_steps=len(stage_rows),
        applied_common_mismatches=common_mismatches,
        stage_command_mismatch_ticks=action_mismatch,
        request_attempt_count=None,
    )
    summary["prediction"]["native_action_before_mux_safety"] = "unknown"
    summary["prediction"]["measured_state"] = "unknown"
    summary["position"].update(
        status="unknown_pre_safety_action_not_recorded",
        denominator=expected if expected is not None else len(stage_rows),
        observed_ticks=0,
        changed_ticks=None,
        gt_0_1_deg_ticks=None,
        by_joint={},
    )
    if expected is not None and expected != len(stage_rows):
        summary["status"] = "incomplete"
    elif action_mismatch or common_mismatches:
        summary["status"] = "incomplete"
    else:
        summary["status"] = "complete"
    return summary


def summarize_execution_evidence(episode_id, *, control_mode=None, execution_steps=None,
                                 expected_control_steps=None, action_mux_server=None,
                                 action_mux_applied=None, common_motion=None,
                                 stage_chunk_applied=None):
    """Summarize one episode without joining actions across sessions or resets.

    Action Mux rows expose the native wrapper output before Mux/safety and the
    final dispatched action; application receipts and common-motion traces can
    verify physical command delivery. Stage K16 receipts only expose the final
    safety-processed action, so pre-safety limit counts remain unknown.
    """
    server = _sequence(action_mux_server, "action_mux_server")
    applied = _sequence(action_mux_applied, "action_mux_applied")
    common = _sequence(common_motion, "common_motion")
    stage = _sequence(stage_chunk_applied, "stage_chunk_applied")
    if stage and (server or applied):
        raise ValueError("Action Mux and Stage K16 protocols cannot be mixed in one episode")
    summary = _base(episode_id, control_mode, execution_steps, expected_control_steps)
    if stage:
        if execution_steps is not None and execution_steps != 16:
            raise ValueError("Stage K16 summary only accepts execution_steps=16")
        return _summarize_stage(summary, stage, common, expected_control_steps)
    if common and not applied:
        raise ValueError("common-motion verification requires action application receipts")
    if not server and not applied:
        raise ValueError("execution summary requires recorded action evidence")
    return _summarize_action_mux(summary, server, applied, common, expected_control_steps)
