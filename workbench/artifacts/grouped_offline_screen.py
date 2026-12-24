"""Bounded offline failure screening for one registered evaluation episode.

This module never rolls a simulator forward. It only joins an already verified
failure timeline with exact native observation receipts and, when a registered
decoder is supplied, validates one reset decode at an observation anchor.
"""
from __future__ import annotations

from pathlib import Path
import re
import json
import hashlib

import numpy as np

from .failure_timeline import KINDS

SCHEMA = "b1k2026-grouped-offline-screen-v1"
SAFE = re.compile(r"[A-Za-z0-9_.:-]{1,220}\Z")
GROUPS = {"left_arm": 7, "right_arm": 7, "torso": 4}
EXPECTED_ACTION_DELTAS = list(range(16))
R1PRO_ACTION_KEYS = ["base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"]
R1PRO_ACTION_WIDTHS = {"base": 3, "torso": 4, "left_arm": 7, "left_gripper": 1,
                       "right_arm": 7, "right_gripper": 1}


def r1pro_action_contract(processor_identity):
    """Return the official R1Pro physical action contract, without decoding."""
    if not isinstance(processor_identity, dict) or not processor_identity:
        raise ValueError("processor identity is required for R1Pro action contract")
    return {
        "action_keys": list(R1PRO_ACTION_KEYS),
        "action_widths": dict(R1PRO_ACTION_WIDTHS),
        "action_shape": [1, 16, 23],
        "absolute_groups": ["base", "left_gripper", "right_gripper"],
        "relative_groups": ["torso", "left_arm", "right_arm"],
        "action_units": {
            "base": "native_base_velocity_command",
            "torso": "native_joint_position_delta",
            "left_arm": "native_joint_position_delta",
            "left_gripper": "native_gripper_command",
            "right_arm": "native_joint_position_delta",
            "right_gripper": "native_gripper_command",
        },
        "processor_identity": dict(processor_identity),
        "process_input_verified": True,
        "processor_verified": True,
        "action_decode": "official_processor_decode_action",
    }


def validate_r1pro_action_contract(contract, processor_identity=None):
    expected = r1pro_action_contract(processor_identity or contract.get("processor_identity"))
    for key in ("action_keys", "action_widths", "action_shape", "absolute_groups",
                "relative_groups", "action_units", "processor_identity",
                "process_input_verified", "processor_verified", "action_decode"):
        if contract.get(key) != expected[key]:
            raise ValueError("R1Pro physical action contract mismatch: " + key)
    return dict(contract)


def _safe(value, name):
    if not isinstance(value, str) or not SAFE.fullmatch(value) or value in (".", ".."):
        raise ValueError("invalid " + name)
    return value


def _finite_array(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{name}: invalid decoded action interface")
    return np.asarray(array, dtype=np.float64)


def decode_groups(decoded, *, horizon=16, saturation_mask=None):
    """Validate and summarize native physical action groups.

    Saturated finite values are legal and are reported as a risk hint, not a
    failure. Only malformed or non-finite decoder output is hard rejected.
    """
    if not isinstance(decoded, dict) or set(decoded) != set(GROUPS):
        raise ValueError("decoded action groups are incomplete")
    result = {}
    for group, width in GROUPS.items():
        value = _finite_array(decoded[group], (horizon, width), group)
        count = None
        hints = ["saturation_not_measured_from_physical_decode"]
        if saturation_mask is not None:
            mask = np.asarray(saturation_mask[group], dtype=bool)
            if mask.shape != value.shape:
                raise ValueError("saturation mask does not match decoded action")
            count = int(mask.sum())
            hints = ["processor_clipped_output"] if count else []
        result[group] = {
            "shape": list(value.shape),
            "first_step": value[0].tolist(),
            "min": float(value.min()),
            "max": float(value.max()),
            "saturated_channels": count,
            "risk_hints": hints,
        }
    return result


def validate_decoder_contract(contract, *, checkpoint_sha256):
    """Fail closed unless the native N1.7 processor contract is explicit."""
    if not isinstance(contract, dict) or contract.get("schema") != "gr00t-n1.7-r1pro-native-v1":
        raise ValueError("native decoder contract missing")
    if contract.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("native decoder checkpoint identity mismatch")
    if contract.get("process_input_verified") is not True or contract.get("processor_verified") is not True:
        raise ValueError("native processor contract is not verified")
    if contract.get("state_delta_indices") != [0] or contract.get("action_delta_indices") != EXPECTED_ACTION_DELTAS:
        raise ValueError("unexpected native temporal contract")
    if contract.get("language_key_count") != 1 or contract.get("model_identity_verified") is not True:
        raise ValueError("native model identity or language contract incomplete")
    if (contract.get("action_shape") != [1, 16, 23]
            or contract.get("action_decode") != "official_processor_decode_action"
            or contract.get("relative_reference") != "last_observed_state_frame"):
        raise ValueError("native physical action decode contract incomplete")
    return dict(contract)


def paired_execution_seed(job_id, episode_key, anchor_tick, repeat=0):
    """Stable execution seed bound to the pair and this exact anchor."""
    if (not isinstance(job_id, str) or not isinstance(episode_key, str)
            or type(anchor_tick) is not int or anchor_tick < 0
            or type(repeat) is not int or repeat < 0):
        raise ValueError("invalid paired execution seed identity")
    payload = f"grouped-anchor-v1\0{job_id}\0{episode_key}\0{anchor_tick}\0{repeat}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7fffffff


def _anchors(ticks, start, end):
    before = [tick for tick in ticks if tick < start]
    after = [tick for tick in ticks if tick > end]
    return {
        "before_tick": before[-1] if before else None,
        "after_tick": after[0] if after else None,
        "exact_ticks": [tick for tick in ticks if start <= tick <= end],
    }


def group_timeline(timeline, ticks):
    """Separate observed, candidate and unknown categories without inference."""
    if not isinstance(timeline, dict) or not isinstance(timeline.get("events"), list):
        raise ValueError("failure timeline is unavailable")
    exact_ticks = sorted({int(t) for t in ticks if type(t) is int and t >= 0})
    observed, candidate = [], []
    for event in timeline["events"]:
        if not isinstance(event, dict) or event.get("kind") not in KINDS:
            continue
        item = {
            "event_id": event.get("event_id"),
            "kind": event["kind"],
            "category": event.get("category"),
            "confidence": event.get("confidence"),
            "severity": event.get("severity"),
            "start_tick": event.get("start_tick"),
            "end_tick": event.get("end_tick"),
            "stage": event.get("stage"),
            "evidence": event.get("evidence"),
        }
        if type(item["start_tick"]) is not int or type(item["end_tick"]) is not int:
            continue
        item.update(_anchors(exact_ticks, item["start_tick"], item["end_tick"]))
        if event.get("confidence") == "observed" and event.get("severity") != "warning":
            observed.append(item)
        elif event.get("confidence") == "candidate":
            candidate.append(item)
    known = {event["kind"] for event in observed + candidate}
    unknown = [kind for kind in KINDS if kind not in known and not timeline.get("coverage", {}).get(kind)]
    return {
        "observed": observed,
        "candidate": candidate,
        "unknown": [{"kind": kind, "reason": "no verified coverage"} for kind in unknown],
        "first_observed_event_id": timeline.get("first_observed_event_id"),
    }


def exact_replay_receipts(output, job, row):
    """Read exact native journal samples; missing raw NPZ stays unknown."""
    from benchmarks.b1k2026.evaluation.native_diagnostic_client import _journal, _scope
    from workbench.artifacts.episode_diagnostics import _terminal, _json

    root = Path(output).resolve(strict=True)
    if not root.is_relative_to(Path(output).resolve()):
        raise ValueError("invalid registered output")
    if row.get("unit_id"):
        binding = _terminal(root, row)
        if not binding:
            return []
        trace, _, identity = binding
        trace_root = trace.parent.parent
        records = [_json_line for _json_line in (Path(trace).read_text().splitlines()) if _json_line.strip()]
        records = [__import__("json").loads(line) for line in records]
        receipt = records[-1].get("native_capture_journal") if records else None
        expected = dict(job_id=job["job_id"], scope=_scope(trace_root), episode=row["unit_id"],
                        attempt=row.get("attempt"), checkpoint_sha256=job["checkpoint_sha256"],
                        **(job.get("native_diagnostics") or {}))
        samples = _journal(trace_root, receipt, expected) if receipt else []
    else:
        rel = Path(row["key"][len("native:"):])
        result_path = root / rel
        native = _json(result_path)
        extra = native.get("workbench") or {}
        receipt = extra.get("native_capture_journal")
        expected = dict(job_id=job["job_id"], scope=_scope(root),
                        episode=f"full-i{native['instance_id']}-r{native['rollout_id']}", attempt=1,
                        checkpoint_sha256=job["checkpoint_sha256"], **(job.get("native_diagnostics") or {}))
        samples = _journal(root, receipt, expected) if receipt else []
    result = []
    for request, _, evidence in samples:
        raw = evidence.get("raw_observation") if isinstance(evidence, dict) else None
        result.append({
            "control_tick": request["identity"]["tick"],
            "request_id": request["request_id"],
            "observation_sha256": request["observation_sha256"],
            "exact_observation": raw,
            "request": request,
            "replay_root": str(trace.parent.parent if row.get("unit_id") else output),
            "status": "observed" if raw else "unknown",
            "reason": None if raw else (evidence.get("raw_observation_error") if evidence else "raw replay unavailable"),
        })
    return result


def load_verified_replay(output, request, receipt):
    """Re-read NPZ bytes and recompute the wire fingerprint, not receipt-only."""
    from benchmarks.b1k2026.evaluation.native_diagnostic_client import _verified_replay
    from benchmarks.b1k2026.evaluation.decision_binding import fingerprint

    verified = _verified_replay(output, request, receipt)
    if not verified:
        raise ValueError("exact native replay receipt is unavailable")
    path = Path(output) / verified["relative"]
    with np.load(path, allow_pickle=False) as archive:
        fields = {name: np.asarray(archive[name]) for name in archive.files}
    recovered = fingerprint(fields)
    if recovered != {k: request[k] for k in ("fields", "observation_sha256")}:
        raise ValueError("native replay fingerprint differs after NPZ read")
    return fields, verified


def registered_anchor(root, evaluation_job_id, episode_key, observation_tick, request_sha256):
    """Resolve one anchor through the versioned evaluation index and artifacts."""
    if not isinstance(evaluation_job_id, str) or not re.fullmatch(r"[0-9a-f]{12}", evaluation_job_id):
        raise ValueError("invalid registered evaluation job id")
    if not isinstance(episode_key, str) or not episode_key.startswith("native:"):
        raise ValueError("exact native episode key required")
    if type(observation_tick) is not int or observation_tick < 0:
        raise ValueError("invalid exact observation tick")
    if not isinstance(request_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", request_sha256):
        raise ValueError("invalid observation request SHA")
    root = Path(root).resolve(strict=True)
    index = root / "Output/research_data/evaluations.csv"
    if not index.is_file():
        raise ValueError("registered evaluation index unavailable")
    import csv
    matches = []
    with index.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("job_id") == evaluation_job_id:
                matches.append(row)
    if len(matches) != 1:
        raise ValueError("evaluation job is not uniquely registered")
    output = (root / matches[0]["output_rel"]).resolve(strict=True)
    if not output.is_relative_to(root):
        raise ValueError("evaluation output escapes registered root")
    job_path = output / "job.json"
    job = json.loads(job_path.read_text())
    from workbench.artifacts.episodes import native_rows
    rows = native_rows(job)
    if not rows and job.get("stage_protocol") == "diagnostic-stage-v1":
        units = []
        for env_path in sorted(output.glob("env*/stage_diagnostics.json")):
            env_data = json.loads(env_path.read_text())
            env_name = env_path.parent.name
            for unit in env_data.get("records", env_data.get("units", [])):
                item = dict(unit, valid=True, attempt_index=unit.get("attempt_index", 1))
                if isinstance(item.get("video_ref"), str) and item["video_ref"].startswith("videos/"):
                    item["video_ref"] = env_name + "/" + item["video_ref"]
                units.append(item)
        if not units:
            stage_path = output / "stage_diagnostics.json"
            stage = json.loads(stage_path.read_text()) if stage_path.is_file() else {}
            units = [dict(unit, valid=True, attempt_index=unit.get("attempt_index", 1))
                     for unit in ((stage.get("plan") or {}).get("units") or [])]
        rows = native_rows({**job, "stage_records": units})
    selected = [row for row in rows if row.get("key") == episode_key]
    if len(selected) != 1:
        raise ValueError("episode key is not uniquely recorded in evaluation job")
    row = selected[0]
    receipts = exact_replay_receipts(output, {**job, "job_id": evaluation_job_id}, row)
    selected_receipts = [item for item in receipts
                         if item["control_tick"] == observation_tick and item["request_id"] == request_sha256]
    if len(selected_receipts) != 1:
        raise ValueError("exact observation tick/request receipt not found")
    # The journal request is needed for an independent NPZ fingerprint check.
    from benchmarks.b1k2026.evaluation.native_diagnostic_client import _journal, _scope
    from workbench.artifacts.episode_diagnostics import _terminal
    if row.get("unit_id"):
        trace, _, _ = _terminal(output, row)
        trace_root = trace.parent.parent
        records = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
        journal = records[-1].get("native_capture_journal")
        expected = dict(job_id=evaluation_job_id, scope=_scope(trace_root), episode=row["unit_id"],
                        attempt=row.get("attempt"), checkpoint_sha256=job["checkpoint_sha256"],
                        **(job.get("native_diagnostics") or {}))
        journal_rows = _journal(trace_root, journal, expected)
    else:
        result_path = output / Path(episode_key[len("native:"):])
        native = json.loads(result_path.read_text())
        extra = native.get("workbench") or {}
        journal = extra.get("native_capture_journal")
        expected = dict(job_id=evaluation_job_id, scope=_scope(output),
                        episode=f"full-i{native['instance_id']}-r{native['rollout_id']}", attempt=1,
                        checkpoint_sha256=job["checkpoint_sha256"], **(job.get("native_diagnostics") or {}))
        journal_rows = _journal(output, journal, expected) if journal else []
    match = next((item for item in journal_rows if item[0]["request_id"] == request_sha256), None)
    if match is None:
        raise ValueError("native journal request identity unavailable")
    request, _, evidence = match
    raw = evidence.get("raw_observation") if isinstance(evidence, dict) else None
    if not raw:
        raise ValueError("exact raw observation NPZ unavailable")
    replay_root = trace_root if row.get("unit_id") else output
    fields, verified = load_verified_replay(replay_root, request, raw)
    identity = job.get("policy_identity") or {}
    language = identity.get("language") or {}
    source = identity.get("source") or {}
    return {
        "root": root, "output": output, "job": job, "row": row, "request": request,
        "replay_fields": fields, "replay_receipt": verified,
        "replay_root": replay_root,
        "source_language": language, "source_processor": source.get("verified_files"),
        "source_checkpoint_sha256": identity.get("checkpoint_sha256") or job.get("checkpoint_sha256"),
    }


def screen_episode(*, job_id, episode_key, row, timeline, output, job, decoder=None):
    """Build one deduplicated, evidence-bound offline screen result."""
    _safe(job_id, "job_id")
    if row.get("key") != episode_key:
        raise ValueError("episode identity mismatch")
    from workbench.artifacts.episode_diagnostics import _terminal

    binding = _terminal(output, row) if row.get("unit_id") else None
    ticks = []
    if binding:
        ticks = [int(__import__("json").loads(line)["control_tick"])
                 for line in binding[0].read_text().splitlines()
                 if line.strip() and __import__("json").loads(line).get("event") in ("restored", "step")]
    receipts = exact_replay_receipts(output, job, row)
    groups = group_timeline(timeline, ticks)
    decode = {"status": "unknown", "reason": "registered native decoder unavailable", "anchors": []}
    if decoder is not None:
        for repeat, receipt in enumerate(receipts):
            if receipt.get("status") != "observed":
                continue
            try:
                receipt = dict(receipt, execution_seed=paired_execution_seed(
                    job_id, episode_key, receipt["control_tick"], repeat))
                decoded = decoder(receipt)
                if not isinstance(decoded, dict) or set(decoded) != {"groups", "contract"}:
                    raise ValueError("native decoder result contract missing")
                validate_decoder_contract(decoded["contract"], checkpoint_sha256=job["checkpoint_sha256"])
                decode["anchors"].append({"control_tick": receipt["control_tick"],
                                          "request_id": receipt["request_id"],
                                          "execution_seed": receipt["execution_seed"],
                                          "prediction": {k: np.asarray(v).tolist()
                                                         for k, v in decoded["groups"].items()},
                                          "groups": decode_groups(decoded["groups"],
                                              saturation_mask=decoded.get("saturation_mask"))})
                decode["status"] = "candidate"
            except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
                decode["reason"] = type(exc).__name__ + ": " + str(exc)[:240]
    return {
        "schema": SCHEMA,
        "job_id": job_id,
        "episode_key": episode_key,
        "paired_instance_id": row.get("instance_id") or row.get("source_episode_id"),
        "paired_seed": row.get("seed"),
        "dedupe_key": [job_id, episode_key],
        "failure_categories": groups,
        "exact_observation_receipts": [{key: value for key, value in receipt.items()
                                         if key not in ("request", "replay_root")}
                                        for receipt in receipts],
        "native_reset_decode": decode,
        "limitations": [
            "offline screen is observation-only; no continuous replay or simulator step",
            "candidate decode is not model success and does not replace history recovery",
            "release_outside is never upgraded to accidental-drop attribution",
        ],
    }


def dedupe(results):
    unique = {}
    for result in results:
        key = tuple(result.get("dedupe_key", ()))
        if len(key) == 2 and key not in unique:
            unique[key] = result
    return list(unique.values())
