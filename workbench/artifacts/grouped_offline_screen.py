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
    """Read exact native journal samples bound to their own environment/action."""
    from benchmarks.b1k2026.evaluation.native_diagnostic_client import _journal, _scope, MAX_JOURNAL
    from benchmarks.b1k2026.evaluation.decision_binding import action_signature
    from workbench.artifacts.episode_diagnostics import (
        _StageRead, _full_result_binding, _validated_common_motion, _file,
    )

    from benchmarks.b1k2026.evaluation import native_diagnostics as nd
    root=Path(output).resolve(strict=True)
    configuration=nd.config(job.get("native_diagnostics"))
    if row.get("valid") is not True:
        raise ValueError("valid terminal episode required for exact replay")
    if row.get("unit_id"):
        read=_StageRead(root,row)
        if read.binding is None:return []
        trace,_,_=read.binding
        replay_root=trace.parent.parent
        records=read.records
        steps=row["steps"]
        if (not records or records[0].get("event")!="unit_start"
                or records[-1].get("event")!="unit_stop" or records[-1].get("paused") is not False
                or any(r.get("event")=="backend_error" for r in records)):
            raise ValueError("native stage trace is not finalized")
        applied=[r for r in records if r.get("event")=="step"]
        if [r.get("control_tick") for r in applied]!=list(range(1,steps+1)):
            raise ValueError("native stage action sequence changed")
        actions={r["control_tick"]:r["action"] for r in applied}
        model_rows=[r for r in records if r.get("event")=="model_action"]
        if len({r.get("control_tick") for r in model_rows})!=len(model_rows):
            raise ValueError("ambiguous stage returned action")
        predicted={r["control_tick"]:r["action"] for r in model_rows}
        receipt=records[-1].get("native_capture_journal")
        expected=dict(job_id=job["job_id"],scope=_scope(replay_root),episode=row["unit_id"],
            attempt=row.get("attempt_index",1),checkpoint_sha256=job["checkpoint_sha256"],
            **(configuration or {}))
    else:
        result_path,native=_full_result_binding(root,row)
        # The full registered result's parent determines environment, never
        # a guessed job root or a sibling with the same instance/rollout.
        replay_root=result_path.parent.parent
        extra=native.get("workbench") or {}
        receipt=extra.get("native_capture_journal")
        if not receipt:return []
        motion=_validated_common_motion(replay_root,native,extra.get("common_motion"))
        steps=native["steps"]
        applied=motion[1:-1]
        if ([r.get("tick") for r in applied]!=list(range(1,steps+1))
                or any(r.get("event")!="step" for r in applied)):
            raise ValueError("native full action sequence changed")
        actions={r["tick"]:r["action"] for r in applied}
        predicted=None
        expected=dict(job_id=job["job_id"],scope=_scope(replay_root),
            episode=f"full-i{native['instance_id']}-r{native['rollout_id']}",attempt=1,
            checkpoint_sha256=job["checkpoint_sha256"],**(configuration or {}))
    if not receipt:return []
    if not configuration or not isinstance(receipt,dict) or receipt.get("schema")!=nd.SCHEMA:
        raise ValueError("frozen native diagnostic configuration/receipt unavailable")
    identity=receipt.get("identity") or {}
    nd.check_identity(dict(identity,tick=0))
    if receipt.get("relative")!=f"diagnostics/native_requests/{identity['nonce']}.jsonl":
        raise ValueError("journal path mismatch")
    # Journal and NPZ directories must remain scoped to this exact native
    # environment. Existing journal verifier checks identity, hash and digest.
    _file(replay_root,receipt.get("relative",""),MAX_JOURNAL)
    for part in ("diagnostics","diagnostics/native_observations"):
        if (replay_root/part).is_symlink():
            raise ValueError("native replay directory symlink forbidden")
    samples=_journal(replay_root,receipt,expected,unique_ticks=True)
    result=[]
    for request,signature,evidence in samples:
        tick=request["identity"]["tick"]
        if tick+1 not in actions:
            continue
        try:
            applied_signature=action_signature(np.asarray(actions[tick+1],dtype=np.float32))
            if signature!=applied_signature or (predicted is not None and
                    (tick not in predicted or signature!=action_signature(np.asarray(predicted[tick],dtype=np.float32)))):
                continue
        except (TypeError,ValueError,RuntimeError):
            continue
        raw=evidence.get("raw_observation") if isinstance(evidence,dict) else None
        result.append(dict(control_tick=tick,request_id=request["request_id"],
            observation_sha256=request["observation_sha256"],exact_observation=raw,request=request,
            replay_root=str(replay_root),status="observed" if raw else "unknown",
            reason=None if raw else (evidence.get("raw_observation_error") or "raw replay unavailable")))
    if row.get("unit_id"):read.check_current()
    return result


def load_verified_replay(output, request, receipt):
    """Re-read NPZ bytes and recompute wire fingerprint, not receipt-only."""
    import io
    import zipfile
    from benchmarks.b1k2026.evaluation.native_diagnostic_client import _verified_replay, MAX_REPLAY_BYTES, MAX_REPLAY_RAW
    from benchmarks.b1k2026.evaluation.decision_binding import fingerprint
    from workbench.artifacts.episode_diagnostics import _file

    if not isinstance(receipt,dict) or not receipt.get("relative"):
        raise ValueError("exact native replay receipt is unavailable")
    # _journal has already validated the request. Recheck its canonical path
    # here independently; the wire fingerprint itself is recomputed below.
    rid=request.get("request_id")
    if not isinstance(rid,str) or not re.fullmatch(r"[0-9a-f]{64}",rid) or receipt["relative"]!=f"diagnostics/native_observations/{rid}.npz":
        raise ValueError("exact native replay receipt is unavailable")
    # Reject symlinks at every path component before the existing verifier.
    path=_file(output,receipt["relative"],MAX_REPLAY_BYTES)
    verified=_verified_replay(output,request,receipt)
    if not verified:
        raise ValueError("exact native replay receipt is unavailable")
    # Load exactly the bytes whose digest we re-check; no reopened NPZ race.
    with path.open("rb") as stream:
        raw=stream.read(MAX_REPLAY_BYTES+1)
    if (len(raw)>MAX_REPLAY_BYTES or len(raw)!=receipt.get("bytes")
            or hashlib.sha256(raw).hexdigest()!=receipt.get("sha256")):
        raise ValueError("exact native replay bytes changed")
    # Bound decompression as well as compressed bytes. NPY headers add a
    # small per-wire-field overhead to the producer's raw array budget.
    with zipfile.ZipFile(io.BytesIO(raw)) as compressed:
        members=compressed.infolist();names={m.filename for m in members}
        expected_names={k+".npy" for k in request["fields"]}
        if (len(members)!=len(names) or names!=expected_names
                or sum(m.file_size for m in members)>MAX_REPLAY_RAW+4096*len(members)):
            raise ValueError("native replay NPZ field/size budget mismatch")
    with np.load(io.BytesIO(raw),allow_pickle=False) as archive:
        fields={name:np.asarray(archive[name]) for name in archive.files}
    recovered=fingerprint(fields)
    if recovered!={k:request[k] for k in ("fields","observation_sha256")}:
        raise ValueError("native replay fingerprint differs after NPZ read")
    return fields,verified


def _bound_replay_policy(job,output,replay_root):
    """Select the actual child service receipt for multi-env evidence."""
    if replay_root==output:
        return job.get("policy_identity") or {}
    children=job.get("parallel_environments") or []
    matches=[child for child in children if isinstance(child.get("output"),str)
             and Path(child["output"])==replay_root]
    if len(matches)!=1:
        raise ValueError("registered replay environment service identity unavailable or ambiguous")
    policy=matches[0].get("serve_spec")
    if (not isinstance(policy,dict) or policy.get("checkpoint_sha256")!=job.get("checkpoint_sha256")
            or policy.get("protocol")!="b1k2026_websocket"):
        raise ValueError("registered replay environment policy/checkpoint identity mismatch")
    return policy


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
    if not index.is_file() or index.is_symlink() or not index.resolve().is_relative_to(root):
        raise ValueError("registered evaluation index unavailable")
    import csv
    matches = []
    with index.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("job_id") == evaluation_job_id:
                matches.append(row)
    if len(matches) != 1:
        raise ValueError("evaluation job is not uniquely registered")
    relative=Path(matches[0]["output_rel"])
    if relative.is_absolute() or any(part in ("",".","..") for part in relative.parts):
        raise ValueError("invalid registered evaluation output path")
    output=root
    for part in relative.parts:
        output=output/part
        if output.is_symlink():raise ValueError("registered evaluation output symlink forbidden")
    output=output.resolve(strict=True)
    if not output.is_relative_to(root):
        raise ValueError("evaluation output escapes registered root")
    from workbench.artifacts.episode_diagnostics import _grouped_registered_job
    output,job,row=_grouped_registered_job(output,{"key":episode_key},evaluation_job_id)
    receipts=exact_replay_receipts(output,job,row)
    selected=[item for item in receipts if item["control_tick"]==observation_tick and item["request_id"]==request_sha256]
    if len(selected)!=1:
        raise ValueError("exact observation tick/request receipt not found")
    item=selected[0]
    raw=item.get("exact_observation")
    if not raw:
        raise ValueError("exact raw observation NPZ unavailable")
    request=item["request"]
    replay_root=Path(item["replay_root"])
    fields,verified=load_verified_replay(replay_root,request,raw)
    identity=_bound_replay_policy(job,output,replay_root)
    if identity.get("checkpoint_sha256") not in (None,job.get("checkpoint_sha256")):
        raise ValueError("registered replay policy checkpoint identity mismatch")
    # Remote freeze consumes the actual selected environment's policy
    # receipt, not a sibling endpoint; the on-disk job remains untouched.
    job=dict(job,policy_identity=identity)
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
    receipts=exact_replay_receipts(output,job,row)
    ticks=[r["control_tick"] for r in receipts if r.get("status")=="observed"]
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
