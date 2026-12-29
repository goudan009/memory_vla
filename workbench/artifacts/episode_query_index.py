"""Rebuildable, read-only query sidecar for finalized episode diagnostics.

Raw JSONL and terminal records remain authoritative. The sidecar only stores
verified query projections and is replaced atomically after a complete build.
Any identity, source, detector, or corruption mismatch falls back to the
existing raw reader.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "workbench-episode-query-index-v2"
DB_NAME = "episode-query.sqlite3"
LOCK_NAME = "episode-query.build.lock"
CACHE_DIR = "diagnostics"
SAFE_JOB = re.compile(r"[a-f0-9]{12}\Z")
TERMINAL_STATES = {"complete", "completed", "failed"}
EPISODE_IDENTITY_FIELDS = (
    "key", "unit_id", "instance_id", "rollout_id", "steps", "success",
    "valid", "termination_reason", "attempt_index", "seed", "attempt",
    "source_episode_id",
)
DETECTOR_FILES = (
    "failure_timeline.py",
    "execution_diagnostics.py",
    "behavior_progress.py",
    "configuration_novelty.py",
    "r1pro_control_pose.py",
    "task40_configuration_reference.json",
)

_BUILD_LOCK = threading.Lock()
_BUILDING = set()


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_json(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite query sidecar value")
        return value
    if isinstance(value, (list, tuple)):
        return [_clean_json(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _clean_json(item) for key, item in value.items()}
    raise ValueError("unsupported query sidecar value")


def _json_text(value):
    return json.dumps(
        _clean_json(value), ensure_ascii=True, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def _json_load(raw):
    return json.loads(raw, parse_constant=lambda _value: (_ for _ in ()).throw(
        ValueError("nonfinite query sidecar JSON")))


def _signature(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _real_file(path, root):
    path = Path(path)
    root = Path(root).resolve(strict=True)
    if path.is_symlink():
        raise ValueError("query sidecar source symlink is forbidden")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("query sidecar source is outside the evaluation")
    return resolved


def _relative_source(path, root):
    path = _real_file(path, root)
    return {
        "path": path.relative_to(Path(root).resolve(strict=True)).as_posix(),
        "sha256": _sha_file(path),
        "signature": _signature(path),
    }


def _cached_source(source, root):
    if not isinstance(source, dict) or set(source) != {"path", "sha256", "signature"}:
        raise ValueError("invalid query sidecar source")
    path = source.get("path")
    if not isinstance(path, str) or not path or Path(path).is_absolute():
        raise ValueError("invalid query sidecar source path")
    relative = Path(path)
    if any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError("invalid query sidecar source path")
    resolved = _real_file(Path(root) / relative, root)
    if _signature(resolved) != source.get("signature"):
        raise ValueError("query sidecar source changed")
    if not re.fullmatch(r"[0-9a-f]{64}", source.get("sha256", "")):
        raise ValueError("invalid query sidecar source hash")
    return resolved


def detector_sha256():
    """Bind cached detector output to its current code and immutable inputs."""
    from .failure_timeline import CONFIG, KINDS, SCHEMA as TIMELINE_SCHEMA

    root = Path(__file__).parent
    files = {}
    for name in DETECTOR_FILES:
        path = root / name
        files[name] = _sha_file(path)
    urdf = Path(
        "/nvme3/datasets/b1k2026-assets/data/omnigibson-robot-assets/"
        "models/r1pro/urdf/r1pro.urdf"
    )
    if urdf.is_file():
        files["runtime_urdf"] = _sha_file(urdf)
    payload = {
        "timeline_schema": TIMELINE_SCHEMA,
        "config": CONFIG,
        "kinds": list(KINDS),
        "files": files,
    }
    return _sha_bytes(_json_text(payload).encode("ascii"))


def cache_path(directory):
    return Path(directory).resolve(strict=True) / CACHE_DIR / DB_NAME


def _open_cache(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("query sidecar unavailable")
    connection = sqlite3.connect(
        path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1",
        uri=True,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA mmap_size=0")
    connection.execute("PRAGMA cache_size=-2048")
    return connection


def _metadata(connection):
    rows = connection.execute("SELECT key,value_json FROM metadata").fetchall()
    return {row["key"]: _json_load(row["value_json"]) for row in rows}


def _set_metadata(connection, key, value):
    connection.execute(
        "INSERT OR REPLACE INTO metadata(key,value_json) VALUES (?,?)",
        (key, _json_text(value)),
    )


def _terminal_identity(row):
    return {key: row.get(key) for key in EPISODE_IDENTITY_FIELDS}


def _native_rows(evaluation):
    from .episodes import native_rows
    if evaluation.get("stage_protocol") == "diagnostic-stage-v1":
        return native_rows(evaluation)
    compatible = dict(evaluation)
    if not compatible.get("native_metrics"):
        compatible["native_metrics"] = evaluation.get("metrics") or []
    return native_rows(compatible)


def _episode_uid(job_id, trace_kind, episode_key):
    raw = "\0".join((job_id, trace_kind, episode_key)).encode("utf-8")
    return "episode-" + _sha_bytes(raw)[:32]


def _stable_id(prefix, *parts):
    raw = "\0".join(str(part) for part in parts).encode("utf-8")
    return prefix + _sha_bytes(raw)[:32]


def vector(value, length=None):
    return (
        isinstance(value, (list, tuple))
        and bool(value)
        and (length is None or len(value) == length)
        and all(type(item) in (int, float) and math.isfinite(item) for item in value)
    )


def _pack_vector(value, length):
    if not vector(value, length):
        return None
    return struct.pack("<" + "d" * length, *value)


def _unpack_vector(raw, length):
    if raw is None:
        return None
    if len(raw) != length * 8:
        raise ValueError("invalid packed query vector")
    return list(struct.unpack("<" + "d" * length, raw))


def _merge_truth(physical, spatial):
    truth = {}
    for value in (
        (physical or {}).get("truth"),
        (spatial or {}).get("task40_interaction"),
    ):
        if isinstance(value, dict):
            truth.update(value)
    return truth


def _contact_fields(contacts):
    """Preserve missing, failed sensor read, and measured empty external pairs."""
    if not isinstance(contacts, dict):
        return None, []
    pairs = contacts.get("pairs")
    if contacts.get("available") is not True or not isinstance(pairs, list):
        return 0, []
    if any(not isinstance(p, dict) or p.get("kind") not in ("external", "self", "ground")
           or not isinstance(p.get("robot_link"), str)
           or not isinstance(p.get("other_link"), str) for p in pairs):
        return 0, []
    return 1, sorted({(p["robot_link"], p["other_link"]) for p in pairs
                      if p["kind"] == "external"})


def contact_summary(ticks):
    """Fractions are over measured samples, never all elapsed control ticks."""
    available = [r for r in ticks if r.get("contact_available") == 1]
    hit_count = sum(bool(r.get("contact_pairs")) for r in available)
    return dict(
        scope="external rigid contact only; excludes self and ground",
        recorded_ticks=len(ticks), available_samples=len(available),
        unknown_samples=sum(r.get("contact_available") == 0 for r in ticks),
        unrecorded_ticks=sum(r.get("contact_available") is None for r in ticks),
        contact_samples=hit_count, no_external_contact_samples=len(available)-hit_count,
        external_contact_sample_rate=hit_count/len(available) if available else None,
        limitation="Sampled contact is not collision causation, force, or continuous duration.",
    )


def contact_summary_from_records(records, trace_kind):
    ticks = []
    for r in records:
        if r.get("event") not in (("step",) if trace_kind == "full" else ("restored", "step")):
            continue
        available, pairs = _contact_fields((r.get("spatial_truth") or {}).get("contacts"))
        ticks.append(dict(contact_available=available,
                          contact_pairs=pairs if available else None))
    return contact_summary(ticks)


def apply_contact_summary(summary, report):
    summary["contact_coverage"] = report
    # Historical name retained; make its actual measured denominator explicit.
    summary["physical_contact_rate"] = report["external_contact_sample_rate"]
    summary["physical_contact_rate_scope"] = "external-contact samples / available contact samples"
    if report["available_samples"]:
        summary["missing_fields"] = [k for k in summary.get("missing_fields", [])
                                     if k != "contact pairs"]
    return summary


def _tick_record(trace_kind, record):
    if trace_kind == "full":
        if record.get("event") != "step":
            return None
        tick = record.get("tick")
        physical = {}
        spatial = record.get("spatial_truth") or {}
        action = record.get("action")
        joints = record.get("joint_positions")
    else:
        if record.get("event") not in ("restored", "step"):
            return None
        tick = record.get("control_tick")
        physical = record.get("physical_state") or {}
        spatial = record.get("spatial_truth") or {}
        action = record.get("action")
        joints = physical.get("joint_positions")
    if type(tick) is not int or tick < 0:
        raise ValueError("invalid query sidecar tick")
    truth = _merge_truth(physical, spatial)
    eef = spatial.get("eef_poses") or {}
    contacts = spatial.get("contacts")
    bag_grip = truth.get("bag_held_by_arm") or {}
    microwave_grip = truth.get("microwave_held_by_arm") or {}
    left_action = action[14] if vector(action, 23) else None
    right_action = action[22] if vector(action, 23) else None
    left_gripper = joints[24:26] if vector(joints, 28) else None
    right_gripper = joints[26:28] if vector(joints, 28) else None
    left_eef = (eef.get("left") or {}).get("position") if isinstance(eef.get("left"), dict) else None
    right_eef = (eef.get("right") or {}).get("position") if isinstance(eef.get("right"), dict) else None
    contact_available, contact_pairs = _contact_fields(contacts)
    return dict(
        tick=tick,
        action_blob=_pack_vector(action, 23),
        joint_positions_blob=_pack_vector(joints, 28),
        left_eef_position_blob=_pack_vector(left_eef, 3),
        right_eef_position_blob=_pack_vector(right_eef, 3),
        door_angle_rad=truth.get("door_angle_rad")
        if type(truth.get("door_angle_rad")) in (int, float)
        and math.isfinite(truth.get("door_angle_rad")) else None,
        open_state=truth.get("open") if type(truth.get("open")) is bool else None,
        held_state=truth.get("held") if type(truth.get("held")) is bool else None,
        inside_state=truth.get("inside") if type(truth.get("inside")) is bool else None,
        toggled_on_state=truth.get("toggled_on") if type(truth.get("toggled_on")) is bool else None,
        on_bar_state=truth.get("on_bar") if type(truth.get("on_bar")) is bool else None,
        grasp_unknown=truth.get("grasp_unknown")
        if type(truth.get("grasp_unknown")) is bool else None,
        bag_held_left=bag_grip.get("left") if type(bag_grip.get("left")) is bool else None,
        bag_held_right=bag_grip.get("right") if type(bag_grip.get("right")) is bool else None,
        microwave_held_left=microwave_grip.get("left")
        if type(microwave_grip.get("left")) is bool else None,
        microwave_held_right=microwave_grip.get("right")
        if type(microwave_grip.get("right")) is bool else None,
        left_gripper_command=left_action,
        right_gripper_command=right_action,
        left_gripper_position_blob=_pack_vector(left_gripper, 2),
        right_gripper_position_blob=_pack_vector(right_gripper, 2),
        contact_available=contact_available,
        contact_pairs_json=_json_text(contact_pairs) if contact_available else None,
        source=trace_kind,
    )


def _full_ticks(directory, row):
    from .episode_diagnostics import _file, _json, _validated_common_motion, MAX_MANIFEST

    key = row.get("key", "")
    if not isinstance(key, str) or not key.startswith("native:"):
        raise ValueError("missing native episode identity")
    result = _file(directory, key[7:], MAX_MANIFEST)
    native = _json(result)
    if any(type(native.get(k)) is not type(row.get(k)) or native.get(k) != row.get(k)
           for k in ("instance_id", "rollout_id", "steps", "success")):
        raise ValueError("full-task result identity changed")
    receipt = (native.get("workbench") or {}).get("common_motion")
    if not isinstance(receipt, dict):
        raise ValueError("common motion receipt unavailable")
    rows = _validated_common_motion(result.parent.parent, native, receipt)[1:-1]
    ticks = [_tick_record("full", record) for record in rows]
    names = (rows[0].get("spatial_truth") or {}).get("joint_names") if rows else None
    return [item for item in ticks if item is not None], names


def _stage_ticks(directory, row):
    from .episode_diagnostics import _StageRead

    read = _StageRead(directory, row)
    if read.binding is None:
        raise ValueError("stage trace unavailable")
    records = read.records
    steps = row.get("steps")
    if (not records or records[0].get("event") != "unit_start"
            or records[-1].get("event") != "unit_stop"
            or records[-1].get("paused") is not False
            or [r.get("control_tick") for r in records if r.get("event") == "step"] != list(range(1, steps+1))
            or any(r.get("event") == "backend_error" for r in records)):
        raise ValueError("stage contact trace is not a finalized control sequence")
    ticks = {}
    names = None
    for record in records:
        item = _tick_record("stage", record)
        if item is None:
            continue
        ticks.setdefault(item["tick"], {}).update(item)
        if names is None:
            names = (record.get("spatial_truth") or {}).get("joint_names")
    for record in records:
        if record.get("event") != "door_goal_readback":
            continue
        tick = record.get("control_tick")
        angle = record.get("angle_rad")
        if type(tick) is int and type(angle) in (int, float) and math.isfinite(angle):
            item = ticks.setdefault(tick, dict(
                tick=tick, action_blob=None, joint_positions_blob=None,
                left_eef_position_blob=None, right_eef_position_blob=None,
                door_angle_rad=None, open_state=None, held_state=None,
                inside_state=None, toggled_on_state=None, on_bar_state=None,
                grasp_unknown=None, bag_held_left=None, bag_held_right=None,
                microwave_held_left=None, microwave_held_right=None,
                left_gripper_command=None, right_gripper_command=None,
                left_gripper_position_blob=None, right_gripper_position_blob=None,
                contact_available=None, contact_pairs_json=None,
                source="door_goal_readback",
            ))
            item["door_angle_rad"] = angle
    read.check_current()
    return [ticks[key] for key in sorted(ticks)], names


def _contact_intervals(episode_uid, ticks):
    active = {}
    intervals = []
    from .execution_diagnostics import MAX_GAP
    for item in ticks:
        available = item.get("contact_available")
        if available is None:
            # Native sensors are sampled every six ticks. Do not invent contact
            # between samples, but preserve adjacent observed sample bounds.
            continue
        if available != 1:
            intervals.extend(active.values())
            active.clear()
            continue
        tick = item["tick"]
        pairs = _json_load(item.get("contact_pairs_json") or "[]")
        current = {
            (pair[0], pair[1])
            for pair in pairs
            if isinstance(pair, list) and len(pair) == 2
            and isinstance(pair[0], str) and isinstance(pair[1], str)
        }
        for pair in list(active):
            if pair not in current or tick-active[pair]["end_tick"] > MAX_GAP:
                intervals.append(active.pop(pair))
        for pair in current:
            if pair not in active:
                active[pair] = dict(
                    episode_uid=episode_uid,
                    robot_link=pair[0],
                    other_link=pair[1],
                    start_tick=tick,
                    end_tick=tick,
                    sample_count=0,
                    source="RigidContactAPI.current_only",
                    confidence="observed",
                )
            active[pair]["end_tick"] = tick
            active[pair]["sample_count"] += 1
    intervals.extend(active.values())
    for item in intervals:
        item["interval_uid"] = _stable_id(
            "contact-", episode_uid, item["robot_link"], item["other_link"],
            item["start_tick"], item["end_tick"],
        )
        item["robot_part"] = item["robot_link"].rsplit("/", 1)[-1]
    return intervals


def _create_schema(connection):
    connection.executescript(
        """
        PRAGMA page_size=8192;
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA temp_store=MEMORY;
        CREATE TABLE metadata(key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
        CREATE TABLE episodes(
            episode_uid TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            episode_key TEXT NOT NULL,
            trace_kind TEXT NOT NULL,
            task_id INTEGER,
            steps INTEGER NOT NULL,
            success INTEGER,
            terminal_json TEXT NOT NULL,
            identity_json TEXT NOT NULL,
            timeline_json TEXT NOT NULL,
            timeline_sha256 TEXT NOT NULL,
            sources_json TEXT NOT NULL,
            built_at TEXT NOT NULL,
            UNIQUE(job_id, episode_key)
        );
        CREATE TABLE ticks(
            episode_uid TEXT NOT NULL REFERENCES episodes(episode_uid),
            tick INTEGER NOT NULL,
            action_blob BLOB,
            joint_positions_blob BLOB,
            left_eef_position_blob BLOB,
            right_eef_position_blob BLOB,
            door_angle_rad REAL,
            open_state INTEGER,
            held_state INTEGER,
            inside_state INTEGER,
            toggled_on_state INTEGER,
            on_bar_state INTEGER,
            grasp_unknown INTEGER,
            bag_held_left INTEGER,
            bag_held_right INTEGER,
            microwave_held_left INTEGER,
            microwave_held_right INTEGER,
            left_gripper_command REAL,
            right_gripper_command REAL,
            left_gripper_position_blob BLOB,
            right_gripper_position_blob BLOB,
            contact_available INTEGER,
            contact_pairs_json TEXT,
            source TEXT NOT NULL,
            PRIMARY KEY(episode_uid, tick)
        );
        CREATE TABLE events(
            event_uid TEXT PRIMARY KEY,
            episode_uid TEXT NOT NULL REFERENCES episodes(episode_uid),
            timeline_event_id TEXT,
            kind TEXT NOT NULL,
            category TEXT,
            start_tick INTEGER,
            end_tick INTEGER,
            duration_ticks INTEGER,
            confidence TEXT NOT NULL,
            severity TEXT,
            recovered INTEGER,
            recovery_status TEXT,
            recovery_tick INTEGER,
            operation_recovery_json TEXT,
            stage TEXT,
            prior_related_event_ids_json TEXT NOT NULL,
            evidence_json TEXT NOT NULL
        );
        CREATE TABLE contacts(
            interval_uid TEXT PRIMARY KEY,
            episode_uid TEXT NOT NULL REFERENCES episodes(episode_uid),
            robot_link TEXT NOT NULL,
            robot_part TEXT NOT NULL,
            other_link TEXT NOT NULL,
            start_tick INTEGER NOT NULL,
            end_tick INTEGER NOT NULL,
            sample_count INTEGER NOT NULL,
            source TEXT NOT NULL,
            confidence TEXT NOT NULL
        );
        CREATE TABLE recoveries(
            recovery_uid TEXT PRIMARY KEY,
            episode_uid TEXT NOT NULL REFERENCES episodes(episode_uid),
            event_kind TEXT NOT NULL,
            event_tick INTEGER,
            status TEXT NOT NULL,
            goal_predicate TEXT,
            goal_value INTEGER,
            goal_observed_tick INTEGER,
            last_observed_tick INTEGER,
            window_ticks INTEGER,
            note TEXT
        );
        CREATE TABLE transitions(
            transition_uid TEXT PRIMARY KEY,
            episode_uid TEXT NOT NULL REFERENCES episodes(episode_uid),
            tick INTEGER NOT NULL,
            kind TEXT NOT NULL,
            predicate TEXT,
            value INTEGER,
            stage TEXT,
            evidence_json TEXT NOT NULL
        );
        CREATE INDEX ticks_episode_range ON ticks(episode_uid, tick);
        CREATE INDEX events_episode_range ON events(episode_uid, start_tick, end_tick);
        CREATE INDEX contacts_episode_range ON contacts(episode_uid, start_tick, end_tick);
        CREATE INDEX recoveries_episode_tick ON recoveries(episode_uid, event_tick);
        CREATE INDEX transitions_episode_tick ON transitions(episode_uid, tick);
        """
    )


def _insert(connection, table, values):
    columns = list(values)
    connection.execute(
        f"INSERT INTO {table} ({','.join(columns)}) VALUES "
        f"({','.join('?' for _ in columns)})",
        tuple(values[column] for column in columns),
    )


def _episode_payload(directory, row, job_id, trace_kind, evaluation_source):
    from .episode_diagnostics import _failure_uncached, _file, _json, _StageRead, MAX_MANIFEST

    baseline = _failure_uncached(directory, row)
    if not baseline.get("available") or not isinstance(baseline.get("timeline"), dict):
        raise ValueError("failure timeline unavailable")
    timeline = baseline["timeline"]
    if timeline.get("schema") != "failure-timeline-v6":
        raise ValueError("unexpected failure timeline schema")
    if trace_kind == "full":
        ticks, names = _full_ticks(directory, row)
        key = row.get("key", "")
        result = _file(directory, key[7:], MAX_MANIFEST)
        native = _json(result)
        workbench = native.get("workbench") or {}
        sources = [evaluation_source, _relative_source(result, directory)]
        receipt = workbench.get("common_motion")
        if isinstance(receipt, dict) and isinstance(receipt.get("relative"), str):
            sources.append(_relative_source(result.parent.parent / receipt["relative"], directory))
        progress = workbench.get("progress_timeline")
        if isinstance(progress, str):
            path = result.parent.parent / progress
            if path.exists():
                sources.append(_relative_source(path, directory))
    else:
        ticks, names = _stage_ticks(directory, row)
        read = _StageRead(directory, row)
        if read.binding is None:
            raise ValueError("stage trace unavailable")
        trace, _, _ = read.binding
        sources = [
            evaluation_source,
            _relative_source(trace, directory),
            _relative_source(Path(directory) / "job.json", directory),
        ]
    steps = row.get("steps")
    if type(steps) is not int or steps < 1:
        raise ValueError("terminal step count unavailable")
    if ticks and (ticks[0]["tick"] < 0 or ticks[-1]["tick"] > steps):
        raise ValueError("tick outside terminal range")
    uid = _episode_uid(job_id, trace_kind, row["key"])
    return dict(
        episode_uid=uid,
        job_id=job_id,
        episode_key=row["key"],
        trace_kind=trace_kind,
        task_id=row.get("task_id"),
        steps=steps,
        success=int(timeline["success"]) if type(timeline.get("success")) is bool else None,
        terminal_json=_json_text(_terminal_identity(row)),
        identity_json=_json_text(baseline.get("identity")),
        timeline_json=_json_text(timeline),
        timeline_sha256=_sha_bytes(_json_text(timeline).encode("ascii")),
        sources_json=_json_text(sources),
        built_at=_now(),
        timeline=timeline,
        ticks=ticks,
        joint_names=names,
    )


def _write_episode(connection, payload):
    episode = {key: value for key, value in payload.items()
               if key not in ("timeline", "ticks", "joint_names")}
    _insert(connection, "episodes", episode)
    for item in payload["ticks"]:
        _insert(connection, "ticks", dict(episode_uid=payload["episode_uid"], **item))
    for event in payload["timeline"].get("events") or []:
        recovery = event.get("operation_recovery") or {}
        evidence = event.get("evidence") or {}
        _insert(connection, "events", dict(
            event_uid=_stable_id(
                "event-", payload["episode_uid"], event.get("event_id"), event.get("kind"),
                event.get("start_tick"), event.get("end_tick"), _json_text(evidence),
            ),
            episode_uid=payload["episode_uid"],
            timeline_event_id=event.get("event_id"),
            kind=event["kind"],
            category=event.get("category"),
            start_tick=event.get("start_tick"),
            end_tick=event.get("end_tick"),
            duration_ticks=event.get("duration_ticks"),
            confidence=event["confidence"],
            severity=event.get("severity"),
            recovered=int(event["recovered"]) if type(event.get("recovered")) is bool else None,
            recovery_status=recovery.get("status"),
            recovery_tick=recovery.get("goal_observed_tick"),
            operation_recovery_json=_json_text(event.get("operation_recovery")),
            stage=event.get("stage"),
            prior_related_event_ids_json=_json_text(event.get("prior_related_event_ids") or []),
            evidence_json=_json_text(evidence),
        ))
    for item in _contact_intervals(payload["episode_uid"], payload["ticks"]):
        _insert(connection, "contacts", item)
    for recovery in payload["timeline"].get("operation_recoveries") or []:
        _insert(connection, "recoveries", dict(
            recovery_uid=_stable_id(
                "recovery-", payload["episode_uid"], recovery.get("kind"),
                recovery.get("event_tick"), recovery.get("status"),
                recovery.get("goal_predicate"),
            ),
            episode_uid=payload["episode_uid"],
            event_kind=recovery["kind"],
            event_tick=recovery.get("event_tick"),
            status=recovery["status"],
            goal_predicate=recovery.get("goal_predicate"),
            goal_value=int(recovery["goal_value"])
            if type(recovery.get("goal_value")) is bool else None,
            goal_observed_tick=recovery.get("goal_observed_tick"),
            last_observed_tick=recovery.get("last_observed_tick"),
            window_ticks=recovery.get("window_ticks"),
            note=recovery.get("note"),
        ))
    for milestone in payload["timeline"].get("execution_milestones") or []:
        if milestone.get("kind") == "initial_state":
            continue
        _insert(connection, "transitions", dict(
            transition_uid=_stable_id(
                "transition-", payload["episode_uid"], milestone.get("tick"),
                milestone.get("kind"), milestone.get("predicate"),
            ),
            episode_uid=payload["episode_uid"],
            tick=milestone["tick"],
            kind=milestone["kind"],
            predicate=milestone.get("predicate"),
            value=int(milestone["value"]) if type(milestone.get("value")) is bool else None,
            stage=milestone.get("stage"),
            evidence_json=_json_text({
                key: value for key, value in milestone.items() if key != "kind"
            }),
        ))


def _copy_database(source, destination):
    source_connection = sqlite3.connect(
        Path(source).resolve(strict=True).as_uri() + "?mode=ro&immutable=1",
        uri=True,
    )
    destination_connection = sqlite3.connect(destination)
    try:
        source_connection.backup(destination_connection)
    finally:
        destination_connection.close()
        source_connection.close()


def _cache_metadata_matches(path, evaluation_path, evaluation_sha, detector_sha):
    if path is None or not Path(path).is_file() or Path(path).is_symlink():
        return False
    try:
        connection = _open_cache(path)
    except (OSError, ValueError, sqlite3.Error):
        return False
    try:
        metadata = _metadata(connection)
    except (OSError, ValueError, sqlite3.Error):
        return False
    finally:
        connection.close()
    return (
        metadata.get("schema") == SCHEMA
        and metadata.get("evaluation_path") == "evaluation.json"
        and metadata.get("evaluation_sha256") == evaluation_sha
        and metadata.get("detector_sha256") == detector_sha
    )


def build_index(directory, *, rows=None, keys=None, replace=False):
    """Build or incrementally extend the sidecar, then atomically publish it."""
    directory = Path(directory).resolve(strict=True)
    evaluation_path = _real_file(directory / "evaluation.json", directory)
    evaluation = _json_load(evaluation_path.read_text(encoding="utf-8"))
    job_id = evaluation.get("workbench_job_id")
    if not isinstance(job_id, str) or not SAFE_JOB.fullmatch(job_id):
        raise ValueError("evaluation job identity unavailable")
    if rows is None:
        rows = _native_rows(evaluation)
    if not isinstance(rows, list) or not rows:
        raise ValueError("no registered terminal episodes")
    target_keys = set(keys) if keys is not None else None
    selected = [
        row for row in rows
        if isinstance(row, dict)
        and row.get("valid") is not False
        and row.get("termination_reason") not in ("invalid", "cancelled")
        and isinstance(row.get("key"), str)
        and row["key"].startswith("native:")
        and (target_keys is None or row["key"] in target_keys)
    ]
    if not selected:
        raise ValueError("no eligible terminal episodes")

    cache_dir = directory / CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / DB_NAME
    lock_path = cache_dir / LOCK_NAME
    temp = cache_dir / f".{DB_NAME}.{os.getpid()}.{uuid.uuid4().hex}.pending"
    detector_sha = detector_sha256()
    evaluation_sha = _sha_file(evaluation_path)
    evaluation_source = {
        "path": "evaluation.json",
        "sha256": evaluation_sha,
        "signature": _signature(evaluation_path),
    }

    with lock_path.open("a+b") as lock:
        import fcntl
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            # Another process may have completed the same finalize build while
            # this caller waited for the cross-process lock.
            if replace and cache_complete(directory):
                return destination
            preserve = (
                not replace
                and _cache_metadata_matches(
                    destination, evaluation_path, evaluation_sha, detector_sha
                )
            )
            if preserve:
                _copy_database(destination, temp)
                connection = sqlite3.connect(temp)
                for key in (target_keys or ()):
                    connection.execute(
                        "DELETE FROM ticks WHERE episode_uid IN "
                        "(SELECT episode_uid FROM episodes WHERE episode_key=?)",
                        (key,),
                    )
                    for table in ("events", "contacts", "recoveries", "transitions"):
                        connection.execute(
                            f"DELETE FROM {table} WHERE episode_uid IN "
                            "(SELECT episode_uid FROM episodes WHERE episode_key=?)",
                            (key,),
                        )
                    connection.execute("DELETE FROM episodes WHERE episode_key=?", (key,))
                connection.commit()
            else:
                connection = sqlite3.connect(temp)
                _create_schema(connection)
                _insert(connection, "metadata", dict(
                    key="schema", value_json=_json_text(SCHEMA)))
                _insert(connection, "metadata", dict(
                    key="evaluation_path", value_json=_json_text("evaluation.json")))
                _insert(connection, "metadata", dict(
                    key="evaluation_sha256", value_json=_json_text(evaluation_sha)))
                _insert(connection, "metadata", dict(
                    key="evaluation_signature", value_json=_json_text(evaluation_source["signature"])))
                _insert(connection, "metadata", dict(
                    key="detector_sha256", value_json=_json_text(detector_sha)))
                _insert(connection, "metadata", dict(
                    key="built_at", value_json=_json_text(_now())))
                _insert(connection, "metadata", dict(
                    key="complete", value_json=_json_text(False)))
                _insert(connection, "metadata", dict(
                    key="truth_policy", value_json=_json_text(
                        "raw JSONL remains authoritative; sidecar is rebuildable "
                        "and missing values remain NULL")))
                connection.commit()
            try:
                failures = []
                for row in selected:
                    trace_kind = "stage" if row.get("unit_id") else "full"
                    try:
                        payload = _episode_payload(
                            directory, row, job_id, trace_kind, evaluation_source)
                    except (
                        OSError, ValueError, TypeError, KeyError, AttributeError,
                        OverflowError,
                    ) as error:
                        failures.append(dict(
                            episode_key=row["key"],
                            reason=str(error)[:240],
                        ))
                        continue
                    _write_episode(connection, payload)
                _set_metadata(connection, "skipped", failures)
                _set_metadata(
                    connection,
                    "complete",
                    bool(replace and not failures and len(selected) == len([
                        row for row in rows
                        if isinstance(row, dict)
                        and row.get("valid") is not False
                        and row.get("termination_reason") not in ("invalid", "cancelled")
                        and isinstance(row.get("key"), str)
                        and row["key"].startswith("native:")
                    ])),
                )
                connection.commit()
                integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
                foreign_keys = connection.execute("PRAGMA foreign_key_check").fetchall()
                if integrity != "ok" or foreign_keys:
                    raise ValueError("query sidecar integrity failure")
                connection.execute("PRAGMA optimize")
                connection.commit()
            finally:
                connection.close()
            vacuum = sqlite3.connect(temp)
            vacuum.execute("VACUUM")
            vacuum.close()
            os.chmod(temp, 0o444)
            with temp.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temp, destination)
            directory_fd = os.open(cache_dir, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            try:
                temp.unlink()
            except FileNotFoundError:
                pass
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return destination


def _validated_episode(connection, directory, row, expected_job=None):
    metadata = _metadata(connection)
    if metadata.get("schema") != SCHEMA:
        raise ValueError("query sidecar schema mismatch")
    evaluation_path = _real_file(Path(directory) / "evaluation.json", directory)
    if metadata.get("evaluation_sha256") != _sha_file(evaluation_path):
        raise ValueError("evaluation changed")
    if metadata.get("evaluation_signature") != _signature(evaluation_path):
        raise ValueError("evaluation changed")
    if metadata.get("detector_sha256") != detector_sha256():
        raise ValueError("detector configuration changed")
    key = row.get("key")
    if not isinstance(key, str):
        raise ValueError("episode key unavailable")
    episode = connection.execute(
        "SELECT * FROM episodes WHERE episode_key=?", (key,)
    ).fetchone()
    if episode is None:
        raise ValueError("episode missing from query sidecar")
    if expected_job is not None and episode["job_id"] != expected_job:
        raise ValueError("query sidecar job identity differs")
    if _json_load(episode["terminal_json"]) != _terminal_identity(row):
        raise ValueError("terminal identity differs")
    sources = _json_load(episode["sources_json"])
    if not isinstance(sources, list) or not sources:
        raise ValueError("query sidecar source list unavailable")
    for source in sources:
        _cached_source(source, directory)
    return episode, metadata


def cached_failure(directory, row):
    """Return the exact failure-diagnostic contract on a verified cache hit."""
    try:
        directory = Path(directory).resolve(strict=True)
        path = cache_path(directory)
        connection = _open_cache(path)
        try:
            episode, _ = _validated_episode(connection, directory, row)
            timeline = _json_load(episode["timeline_json"])
            identity = _json_load(episode["identity_json"])
        finally:
            connection.close()
        if _sha_bytes(_json_text(timeline).encode("ascii")) != episode["timeline_sha256"]:
            raise ValueError("query sidecar timeline digest mismatch")
        return dict(available=True, identity=identity, timeline=timeline)
    except (
        OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError,
        sqlite3.Error,
    ):
        return None


def cache_complete(directory):
    """Cheaply report whether the last atomic build covered the evaluation."""
    try:
        directory = Path(directory).resolve(strict=True)
        evaluation_path = _real_file(directory / "evaluation.json", directory)
        connection = _open_cache(cache_path(directory))
        try:
            metadata = _metadata(connection)
            if (
                metadata.get("schema") != SCHEMA
                or metadata.get("evaluation_sha256") != _sha_file(evaluation_path)
                or metadata.get("evaluation_signature") != _signature(evaluation_path)
                or metadata.get("detector_sha256") != detector_sha256()
                or metadata.get("complete") is not True
            ):
                return False
            rows = _native_rows(
                _json_load(evaluation_path.read_text(encoding="utf-8")))
            expected = {
                row["key"] for row in rows
                if isinstance(row, dict)
                and row.get("valid") is not False
                and row.get("termination_reason") not in ("invalid", "cancelled")
                and isinstance(row.get("key"), str)
                and row["key"].startswith("native:")
            }
            actual = {
                row["episode_key"]
                for row in connection.execute("SELECT episode_key FROM episodes")
            }
            return bool(expected) and expected <= actual
        finally:
            connection.close()
    except (
        OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError,
        sqlite3.Error,
    ):
        return False


def query_interval(directory, row, start_tick, end_tick):
    """Read a bounded, verified tick/event/contact interval from the sidecar."""
    if (
        type(start_tick) is not int
        or type(end_tick) is not int
        or start_tick < 0
        or end_tick < start_tick
    ):
        raise ValueError("invalid diagnostic interval")
    directory = Path(directory).resolve(strict=True)
    connection = _open_cache(cache_path(directory))
    try:
        episode, _ = _validated_episode(connection, directory, row)
        uid = episode["episode_uid"]
        ticks = [_decode_tick(item) for item in connection.execute(
            "SELECT * FROM ticks WHERE episode_uid=? AND tick BETWEEN ? AND ? ORDER BY tick",
            (uid, start_tick, end_tick),
        )]
        events = [dict(item) for item in connection.execute(
            "SELECT * FROM events WHERE episode_uid=? "
            "AND start_tick<=? AND end_tick>=? ORDER BY start_tick,end_tick,kind",
            (uid, end_tick, start_tick),
        )]
        for event in events:
            if event["recovered"] is not None:
                event["recovered"] = bool(event["recovered"])
            event["event_id"] = event.pop("timeline_event_id")
            event["prior_related_event_ids"] = _json_load(
                event.pop("prior_related_event_ids_json"))
            operation_recovery = event.pop("operation_recovery_json")
            event["operation_recovery"] = (
                _json_load(operation_recovery) if operation_recovery is not None else None
            )
            event["evidence"] = _json_load(event.pop("evidence_json"))
        contacts = [dict(item) for item in connection.execute(
            "SELECT * FROM contacts WHERE episode_uid=? "
            "AND start_tick<=? AND end_tick>=? ORDER BY start_tick,end_tick,robot_link",
            (uid, end_tick, start_tick),
        )]
        recoveries = []
        for item in connection.execute(
            "SELECT * FROM recoveries WHERE episode_uid=? "
            "AND event_tick BETWEEN ? AND ? ORDER BY event_tick",
            (uid, start_tick, end_tick),
        ):
            value = dict(item)
            if value["goal_value"] is not None:
                value["goal_value"] = bool(value["goal_value"])
            recoveries.append(value)
        transitions = []
        for item in connection.execute(
            "SELECT * FROM transitions WHERE episode_uid=? AND tick BETWEEN ? AND ? ORDER BY tick",
            (uid, start_tick, end_tick),
        ):
            value = dict(item)
            if value["value"] is not None:
                value["value"] = bool(value["value"])
            value["evidence"] = _json_load(value.pop("evidence_json"))
            transitions.append(value)
        return dict(
            schema=SCHEMA,
            episode_key=episode["episode_key"],
            job_id=episode["job_id"],
            interval=dict(start_tick=start_tick, end_tick=end_tick),
            ticks=ticks,
            events=events,
            contacts=contacts,
            recoveries=recoveries,
            transitions=transitions,
        )
    finally:
        connection.close()


def read_contact_evidence(directory, row):
    """Read exact sampled external contacts and indexed intervals for one episode."""
    steps = row.get("steps")
    if row.get("valid") is False or type(steps) is not int or steps < 1:
        raise ValueError("select a valid finalized episode with measured control steps")
    directory = Path(directory).resolve(strict=True)
    try:
        data = query_interval(directory, row, 0, steps)
        ticks, intervals = data["ticks"], data["contacts"]
        source = "verified_episode_query_index"
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, sqlite3.Error):
        raw, _ = _stage_ticks(directory, row) if row.get("unit_id") else _full_ticks(directory, row)
        ticks = [_decode_tick(item) for item in raw]
        intervals = _contact_intervals(row["key"], raw)
        source = "validated_raw_trace"
    report = contact_summary(ticks)
    samples = []
    for r in ticks:
        available = r.get("contact_available")
        if available is None:
            continue
        pairs = r.get("contact_pairs")
        samples.append(dict(tick=r["tick"], available=available,
                            pairs=[dict(robot_link=p[0], other_link=p[1], kind="external")
                                   for p in pairs] if available else None))
    # The existing indexed intervals bound observed samples; never fill unmeasured ticks.
    intervals = sorted(({k:v for k,v in item.items() if k not in ("episode_uid", "interval_uid")}
                        for item in intervals),
                       key=lambda item:(item["start_tick"],item["end_tick"],item["robot_link"],item["other_link"]))
    return dict(source=source, summary=report, samples=samples, intervals=intervals)


def _decode_tick(row):
    item = dict(row)
    item["action"] = _unpack_vector(item.pop("action_blob"), 23)
    item["joint_positions"] = _unpack_vector(item.pop("joint_positions_blob"), 28)
    item["left_eef_position"] = _unpack_vector(item.pop("left_eef_position_blob"), 3)
    item["right_eef_position"] = _unpack_vector(item.pop("right_eef_position_blob"), 3)
    item["left_gripper_positions"] = _unpack_vector(item.pop("left_gripper_position_blob"), 2)
    item["right_gripper_positions"] = _unpack_vector(item.pop("right_gripper_position_blob"), 2)
    for key in (
        "open_state", "held_state", "inside_state", "toggled_on_state",
        "on_bar_state", "grasp_unknown", "bag_held_left", "bag_held_right",
        "microwave_held_left", "microwave_held_right", "contact_available",
    ):
        if item[key] is not None:
            item[key] = bool(item[key])
    raw_pairs = item.pop("contact_pairs_json", None)
    item["contact_pairs"] = _json_load(raw_pairs) if raw_pairs is not None else None
    return item


def after_finalize(directory):
    """Synchronously rebuild the complete sidecar from a terminal evaluation."""
    directory = Path(directory).resolve(strict=True)
    evaluation = _json_load((directory / "evaluation.json").read_text(encoding="utf-8"))
    if evaluation.get("state") not in TERMINAL_STATES:
        return False
    rows = _native_rows(evaluation)
    if not rows:
        return False
    build_index(directory, rows=rows, replace=True)
    return True


def request_finalize_build(directory):
    """Start one in-process finalize build; the flock serializes across workers."""
    try:
        directory = Path(directory).resolve(strict=True)
        if cache_complete(directory):
            return False
        marker = ("finalize", str(directory))
        with _BUILD_LOCK:
            if marker in _BUILDING:
                return False
            _BUILDING.add(marker)

        def run():
            try:
                after_finalize(directory)
            except Exception:
                # Cache publication is optional; polling must remain unchanged.
                pass
            finally:
                with _BUILD_LOCK:
                    _BUILDING.discard(marker)

        threading.Thread(
            target=run, name="episode-query-index-finalize", daemon=True
        ).start()
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def request_lazy_build(directory, row):
    """Rebuild one missing historical episode without delaying raw fallback."""
    try:
        key = row.get("key")
        if not isinstance(key, str) or not key.startswith("native:"):
            return False
        directory = Path(directory).resolve(strict=True)
        evaluation = _json_load((directory / "evaluation.json").read_text(encoding="utf-8"))
        if evaluation.get("state") not in TERMINAL_STATES:
            return False
        marker = ("episode", str(directory), key)
        with _BUILD_LOCK:
            if marker in _BUILDING:
                return False
            _BUILDING.add(marker)

        def run():
            try:
                rows = _native_rows(evaluation)
                build_index(directory, rows=rows, keys=[key], replace=False)
            except (
                OSError, ValueError, TypeError, KeyError, AttributeError,
                OverflowError, sqlite3.Error,
            ):
                pass
            finally:
                with _BUILD_LOCK:
                    _BUILDING.discard(marker)

        threading.Thread(
            target=run, name="episode-query-index-lazy", daemon=True
        ).start()
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False
