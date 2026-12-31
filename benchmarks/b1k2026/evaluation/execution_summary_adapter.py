"""Read-only, episode-scoped adapter for post-run execution summaries.

The evaluator owns artifact discovery. This module accepts only the exact
episode file list from a completed evaluation manifest and never walks dirs.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path, PurePosixPath
from collections.abc import Mapping

from benchmarks.b1k2026.inference.execution_summary import summarize_execution_evidence


_SCHEMA = "b1k2026-execution-evidence-manifest-v1"
_FILE_KINDS = {
    "action_mux_server", "action_mux_applied", "common_motion",
    "stage_chunk_applied",
}


def _unknown_summary(entry):
    episode_id = entry["episode_id"]
    return {
        "schema": "b1k2026-inference-execution-summary-v1",
        "identity": {"episode_id": episode_id, "connection_id": None, "epoch": None},
        "status": "incomplete",
        "control_mode": entry.get("control_mode") or "unknown",
        "execution_steps": entry.get("execution_steps"),
        "expected_control_steps": entry.get("expected_control_steps"),
        "prediction": {"pre_te_or_full_chunk_action": "unknown",
                       "native_action_before_mux_safety": "unknown",
                       "measured_state": "unknown"},
        "actions": {"server_rows": 0, "applied_rows": None,
                    "acknowledged_control_steps": None,
                    "unacknowledged_request_count": None,
                    "applied_common_mismatches": None,
                    "server_applied_action_mismatch_ticks": None},
        "position": {"status": "unknown_action_evidence_missing",
                     "denominator": entry.get("expected_control_steps") or 0,
                     "observed_ticks": 0, "changed_ticks": None,
                     "gt_0_1_deg_ticks": None, "by_joint": {}},
        "replanning": {"count": None, "chunk_lengths": None,
                       "effective_steps": entry.get("execution_steps")},
    }


def _count(value, source):
    if type(value) is int and value >= 0:
        return {"value": value, "status": "recorded", "source": source}
    return {"value": None, "status": "unknown", "source": None}


def _execution_counts(summary, performance):
    scopes = performance.get("scopes") if isinstance(performance, Mapping) else None
    if not isinstance(scopes, Mapping):
        scopes = {}
    policy = scopes.get("policy_forward_including_transport")
    apply = scopes.get("apply_actions_sim_render_metrics")
    native_step = scopes.get("native_step")
    policy_calls = policy.get("calls") if isinstance(policy, Mapping) else None
    apply_calls = apply.get("calls") if isinstance(apply, Mapping) else None
    native_steps = native_step.get("calls") if isinstance(native_step, Mapping) else None
    acked = summary["actions"].get("acknowledged_control_steps")
    blocks = summary["replanning"].get("count")
    return {
        "model_invocations": _count(None, None),
        "policy_forward_including_transport": _count(
            policy_calls, "native_metrics.evaluation_performance.scopes.policy_forward_including_transport.calls"),
        "apply_actions_calls": _count(
            apply_calls, "native_metrics.evaluation_performance.scopes.apply_actions_sim_render_metrics.calls"),
        "native_step_calls": _count(
            native_steps, "native_metrics.evaluation_performance.scopes.native_step.calls"),
        "application_acknowledged_control_steps": _count(
            acked, "action_mux_or_stage_application_receipts" if acked is not None else None),
        "action_blocks": _count(blocks, "stage_chunk_applied.chunk_index" if blocks is not None else None),
    }


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from error
            if not isinstance(row, dict):
                raise ValueError(f"non-object JSONL row at {path}:{line_number}")
            rows.append(row)
    return rows


def _listed_file(root: Path, relative: object) -> tuple[str, Path]:
    if not isinstance(relative, str) or not relative:
        raise ValueError("evidence file path must be a non-empty relative string")
    posix = PurePosixPath(relative)
    if posix.is_absolute() or ".." in posix.parts or "\\" in relative:
        raise ValueError("evidence file path must stay relative to the artifact root")
    if str(posix) != relative or not posix.parts:
        raise ValueError("evidence file path must be normalized")
    candidate = root.joinpath(*posix.parts)
    current = root
    for part in posix.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("evidence file paths may not traverse symlinks")
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as error:
        raise ValueError("listed evidence file is missing or outside the artifact root") from error
    if not resolved.is_file():
        raise ValueError("listed evidence path is not a regular file")
    return relative, resolved


def _check_identity(expected: object, summary: dict) -> None:
    if expected is None:
        return
    if not isinstance(expected, Mapping):
        raise ValueError("episode identity must be an object")
    actual = summary["identity"]
    for key, value in expected.items():
        if key not in ("connection_id", "epoch"):
            raise ValueError(f"unsupported evidence identity field: {key}")
        if actual.get(key) != value:
            raise ValueError(f"episode {key} identity mismatch")


def summarize_declared_execution_manifest(artifact_root, manifest: Mapping) -> dict:
    """Summarize only manifest-listed files, one episode at a time.

    ``manifest`` has schema ``b1k2026-execution-evidence-manifest-v1`` and an
    ``episodes`` list. Each episode names its exact JSONL files and protocol
    identity; file paths are relative to ``artifact_root``.
    """
    if not isinstance(manifest, Mapping) or manifest.get("schema") != _SCHEMA:
        raise ValueError(f"execution evidence manifest schema must be {_SCHEMA}")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError("execution evidence manifest episodes must be a list")
    root = Path(artifact_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("artifact root must be a directory")

    episode_ids = set()
    path_owners = {}
    prepared = []
    for entry in episodes:
        if not isinstance(entry, Mapping):
            raise ValueError("episode manifest entries must be objects")
        episode_id = entry.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id.strip() or episode_id in episode_ids:
            raise ValueError("episode ids must be unique non-empty strings")
        episode_ids.add(episode_id)
        files = entry.get("files")
        if not isinstance(files, Mapping) or (not files and not entry.get("missing_files")):
            raise ValueError(f"episode {episode_id} must list its evidence files")
        resolved_files = {}
        for kind, relative in files.items():
            if kind not in _FILE_KINDS:
                raise ValueError(f"unsupported evidence file kind: {kind}")
            normalized, path = _listed_file(root, relative)
            owner = path_owners.setdefault(normalized, episode_id)
            if owner != episode_id:
                raise ValueError("one evidence file cannot belong to multiple episodes")
            if kind in resolved_files:
                raise ValueError(f"duplicate {kind} file for episode {episode_id}")
            resolved_files[kind] = (normalized, path)
        prepared.append((entry, resolved_files))

    results = []
    for entry, files in prepared:
        episode_id = entry["episode_id"]
        records = {kind: _read_jsonl(path) for kind, (_, path) in files.items()}
        missing = list(entry.get("missing_files", []))
        integrity_errors = []
        checks = entry.get("file_checks") or {}
        if not isinstance(checks, Mapping):
            raise ValueError("episode file_checks must be an object")
        for kind, check in checks.items():
            if kind not in files or not isinstance(check, Mapping):
                raise ValueError("file checks must bind a listed evidence file")
            _, path = files[kind]
            if check.get("sha256") and _digest(path) != check["sha256"]:
                integrity_errors.append(f"{kind}:sha256_mismatch")
            if ("rows" in check and type(check["rows"]) is int
                    and check["rows"] != len(records[kind])):
                integrity_errors.append(f"{kind}:row_count_mismatch")
        if "stage_chunk_applied" in records:
            summary = summarize_execution_evidence(
                episode_id,
                control_mode=entry.get("control_mode"),
                execution_steps=entry.get("execution_steps"),
                expected_control_steps=entry.get("expected_control_steps"),
                common_motion=records.get("common_motion"),
                stage_chunk_applied=records["stage_chunk_applied"],
            )
        elif records.get("action_mux_server") or records.get("action_mux_applied"):
            summary = summarize_execution_evidence(
                episode_id,
                control_mode=entry.get("control_mode"),
                execution_steps=entry.get("execution_steps"),
                expected_control_steps=entry.get("expected_control_steps"),
                action_mux_server=records.get("action_mux_server"),
                action_mux_applied=records.get("action_mux_applied"),
                common_motion=records.get("common_motion"),
            )
        else:
            summary = _unknown_summary(entry)
        if integrity_errors:
            summary = _unknown_summary(entry)
            summary["position"]["status"] = "invalid_declared_evidence_integrity"
        if not integrity_errors:
            _check_identity(entry.get("identity"), summary)
        if missing or integrity_errors:
            summary["status"] = "incomplete"
            if summary["position"]["status"] == "complete":
                summary["position"]["status"] = "incomplete_declared_files_missing"
                summary["position"]["changed_ticks"] = None
                summary["position"]["gt_0_1_deg_ticks"] = None
                summary["position"]["by_joint"] = {}
        summary["execution_counts"] = _execution_counts(
            summary, entry.get("performance"))
        results.append({
            "episode_id": episode_id,
            "identity": dict(entry.get("native_identity") or {}),
            "files": {kind: relative for kind, (relative, _) in files.items()},
            "missing_files": missing,
            "integrity_errors": integrity_errors,
            "summary": summary,
        })

    complete = sum(result["summary"]["status"] == "complete" for result in results)
    return {
        "schema": "b1k2026-execution-summary-v1",
        "status": "complete" if results and complete == len(results) else "incomplete",
        "coverage": {"listed_episodes": len(results), "complete_episodes": complete},
        "episodes": results,
    }


def _native_identity(relative: str, root: Path) -> tuple[dict, int]:
    _, path = _listed_file(root, relative)
    try:
        native = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read listed native episode artifact: {relative}") from error
    if not isinstance(native, dict):
        raise ValueError("listed native episode artifact must contain an object")
    instance_id, rollout_id, steps = (
        native.get("instance_id"), native.get("rollout_id"), native.get("steps"))
    if any(type(value) is not int or value < 0 for value in (instance_id, rollout_id)):
        raise ValueError("native episode artifact has invalid instance/rollout identity")
    if type(steps) is not int or steps < 1:
        raise ValueError("native episode artifact has invalid step count")
    return {"instance_id": instance_id, "rollout_id": rollout_id}, steps


def summarize_full_evaluation(evaluation_path) -> dict:
    """Read a completed native evaluation using only its listed episode keys.

    The Action Mux paths follow evaluator.py's existing per-environment naming:
    ``action_mux_{server,applied}/{instance_id}_r{rollout_id}.jsonl``. No
    directory scan or tick-only cross-episode join is performed.
    """
    evaluation_path = Path(evaluation_path)
    if evaluation_path.is_symlink() or not evaluation_path.is_file():
        raise ValueError("evaluation manifest must be a regular non-symlink file")
    evaluation_path = evaluation_path.resolve(strict=True)
    root = evaluation_path.parent.resolve(strict=True)
    try:
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("evaluation manifest is invalid JSON") from error
    if not isinstance(evaluation, dict):
        raise ValueError("evaluation manifest must be a JSON object")
    result = summarize_full_evaluation_manifest(evaluation_path.parent, evaluation)
    result["source_fingerprint"] = full_evaluation_source_fingerprint(
        evaluation_path.parent, evaluation)
    return result


def summarize_full_evaluation_manifest(artifact_root, evaluation: Mapping) -> dict:
    """Summarize a not-yet-published terminal manifest in memory."""
    if not isinstance(evaluation, Mapping):
        raise ValueError("evaluation manifest must be a JSON object")
    root = Path(artifact_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("evaluation artifact root must be a directory")
    keys = evaluation.get("native_episode_keys")
    metrics = evaluation.get("metrics")
    if not isinstance(keys, list) or not isinstance(metrics, list):
        raise ValueError("evaluation manifest must list native_episode_keys and metrics")
    metric_by_identity = {}
    for metric in metrics:
        if not isinstance(metric, dict):
            raise ValueError("evaluation metrics entries must be objects")
        pair = (metric.get("instance_id"), metric.get("rollout_id"))
        if any(type(value) is not int or value < 0 for value in pair):
            raise ValueError("evaluation metric has invalid native episode identity")
        if pair in metric_by_identity:
            raise ValueError("evaluation has duplicate native episode metric identities")
        metric_by_identity[pair] = metric
    entries = []
    seen_native = set()
    seen_identity = set()
    for relative in keys:
        if not isinstance(relative, str):
            raise ValueError("evaluation native episode keys must be relative path strings")
        if relative in seen_native:
            raise ValueError("evaluation native episode keys must be unique")
        seen_native.add(relative)
        identity, steps = _native_identity(relative, root)
        pair = (identity["instance_id"], identity["rollout_id"])
        if pair in seen_identity:
            raise ValueError("evaluation native episode identities must be unique")
        seen_identity.add(pair)
        metric = metric_by_identity.get(pair)
        if metric is None or metric.get("steps") != steps:
            raise ValueError("native episode key and metric identity/step count mismatch")
        if type(steps) is not int or steps < 1:
            raise ValueError("evaluation metric step count must be positive")
        environment = PurePosixPath(relative).parent.parent
        stem = f'{identity["instance_id"]}_r{identity["rollout_id"]}.jsonl'
        action_paths = {
            kind: str(environment / folder / stem)
            for kind, folder in (
                ("action_mux_server", "action_mux_server"),
                ("action_mux_applied", "action_mux_applied"),
            )
        }
        missing = [kind for kind, path in action_paths.items()
                   if not (root.joinpath(*PurePosixPath(path).parts).is_file())]
        existing = {kind: path for kind, path in action_paths.items() if kind not in missing}
        entries.append({
            "episode_id": f'{identity["instance_id"]}:{identity["rollout_id"]}',
            "native_identity": identity,
            "control_mode": evaluation.get("control_mode"),
            "expected_control_steps": steps,
            "files": existing,
            "missing_files": missing,
            "performance": metric.get("evaluation_performance"),
        })
    return summarize_declared_execution_manifest(
        root,
        {"schema": _SCHEMA, "job_id": evaluation.get("workbench_job_id"),
         "episodes": entries},
    )


def full_evaluation_source_fingerprint(artifact_root, evaluation: Mapping) -> str:
    """Cheap cache identity from manifest and exact listed evidence stat data."""
    root = Path(artifact_root).resolve(strict=True)
    keys = evaluation.get("native_episode_keys")
    metrics = evaluation.get("metrics")
    if not isinstance(keys, list) or not isinstance(metrics, list):
        raise ValueError("evaluation manifest must list native_episode_keys and metrics")
    evidence = []
    metric_by_pair = {
        (metric.get("instance_id"), metric.get("rollout_id")): metric
        for metric in metrics if isinstance(metric, Mapping)
    }
    for relative in keys:
        _, native = _listed_file(root, relative)
        native_stat = native.stat()
        evidence.append(["native", relative, native_stat.st_ino, native_stat.st_size,
                         native_stat.st_mtime_ns, native_stat.st_ctime_ns])
        native_data = json.loads(native.read_text(encoding="utf-8"))
        pair = (native_data.get("instance_id"), native_data.get("rollout_id"))
        metric = metric_by_pair.get(pair)
        if metric is None:
            evidence.append(["metric_missing", relative, *pair])
            continue
        environment = PurePosixPath(relative).parent.parent
        stem = f"{pair[0]}_r{pair[1]}.jsonl"
        for kind, folder in (("server", "action_mux_server"),
                             ("applied", "action_mux_applied")):
            candidate = root.joinpath(*PurePosixPath(str(environment / folder / stem)).parts)
            if candidate.is_symlink():
                raise ValueError("listed action evidence may not be a symlink")
            try:
                stat = candidate.stat()
                signature = [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            except FileNotFoundError:
                signature = None
            evidence.append([kind, relative, *pair, signature])
    encoded = json.dumps({"keys": keys, "metrics": metrics, "evidence": evidence},
                         sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def summarize_stage_diagnostics(stage_diagnostics_path) -> dict:
    """Summarize terminal K16 receipts listed by one stage diagnostics file.

    Retry receipts are consumed only when their exact attempt artifact id is
    present in the terminal record; otherwise they remain unknown rather than
    searching for a similarly named journal.
    """
    path = Path(stage_diagnostics_path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("stage diagnostics must be a regular non-symlink file")
    path = path.resolve(strict=True)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("stage diagnostics is invalid JSON") from error
    if not isinstance(payload, dict) or payload.get("protocol") != "diagnostic-stage-v1":
        raise ValueError("stage diagnostics protocol mismatch")
    plan = payload.get("plan") or {}
    if plan.get("stage_chunk_ack") is not True:
        raise ValueError("stage diagnostics is not a K16 application-ack run")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("stage diagnostics records must be a list")
    entries = []
    fingerprint_rows = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("stage diagnostics record must be an object")
        unit_id = record.get("unit_id")
        if not isinstance(unit_id, str) or not unit_id:
            raise ValueError("stage diagnostics record is missing unit identity")
        receipt = record.get("stage_chunk_receipt") or {}
        steps = record.get("steps")
        acknowledged = receipt.get("ack_count")
        if (receipt.get("complete") is not True or type(steps) is not int
                or type(acknowledged) is not int or acknowledged != steps
                or receipt.get("native_applied_count") != steps):
            entries.append({
                "episode_id": unit_id,
                "control_mode": "receding_horizon",
                "execution_steps": 16,
                "expected_control_steps": steps if type(steps) is int else None,
                "files": {},
                "missing_files": ["stage_chunk_applied:terminal_receipt_incomplete"],
            })
            continue
        attempt_index = record.get("attempt_index", 1)
        artifact_id = record.get("attempt_artifact_id")
        if type(attempt_index) is not int or attempt_index < 1:
            raise ValueError("stage diagnostics has invalid attempt identity")
        if attempt_index > 1 and (not isinstance(artifact_id, str) or not artifact_id):
            entries.append({
                "episode_id": unit_id,
                "control_mode": "receding_horizon",
                "execution_steps": 16,
                "expected_control_steps": steps,
                "files": {},
                "missing_files": ["stage_chunk_applied:attempt_artifact_id_missing"],
            })
            continue
        stem = artifact_id or unit_id
        relative = f"stage_chunk_applied/{stem}.jsonl"
        epoch_values = receipt.get("cache_epochs")
        identity = {"epoch": epoch_values[0]} if isinstance(epoch_values, list) and len(epoch_values) == 1 else None
        if not (path.parent / relative).is_file():
            fingerprint_rows.append([unit_id, attempt_index, "missing"])
            entries.append({
                "episode_id": unit_id,
                "native_identity": {"unit_id": unit_id, "attempt_index": attempt_index},
                "control_mode": "receding_horizon",
                "execution_steps": 16,
                "expected_control_steps": steps,
                "identity": identity,
                "files": {},
                "missing_files": ["stage_chunk_applied"],
            })
            continue
        journal_path = path.parent / relative
        journal_stat = journal_path.stat()
        fingerprint_rows.append([unit_id, attempt_index, steps,
            journal_stat.st_ino, journal_stat.st_size,
            journal_stat.st_mtime_ns, journal_stat.st_ctime_ns,
            receipt.get("journal_sha256")])
        entries.append({
            "episode_id": unit_id,
            "native_identity": {"unit_id": unit_id, "attempt_index": attempt_index},
            "control_mode": "receding_horizon",
            "execution_steps": 16,
            "expected_control_steps": steps,
            "identity": identity,
            "files": {"stage_chunk_applied": relative},
            "file_checks": {"stage_chunk_applied": {
                "sha256": receipt.get("journal_sha256"), "rows": acknowledged,
            }},
        })
    result = summarize_declared_execution_manifest(
        path.parent,
        {"schema": _SCHEMA, "episodes": entries},
    )
    encoded = json.dumps(fingerprint_rows, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True).encode()
    result["source_fingerprint"] = hashlib.sha256(encoded).hexdigest()
    return result


def summarize_parallel_stage_execution(artifact_root, stage_plan: Mapping) -> dict:
    """Aggregate child stage evidence using only the frozen environment list.

    The parent runner calls this after its children exit. Child plans bind the
    exact unit set; environment, unit, and attempt remain part of each output
    identity so equal unit/tick values in different workers cannot collide.
    """
    from benchmarks.b1k2026.evaluation.stage_artifacts import read_stage_artifact

    root = Path(artifact_root).resolve(strict=True)
    environments = stage_plan.get("environments")
    if not isinstance(environments, list) or not environments:
        raise ValueError("parallel stage plan must list environments")
    expected_root_units = stage_plan.get("units")
    if not isinstance(expected_root_units, list):
        raise ValueError("parallel stage plan must list root units")
    expected_root = {unit.get("unit_id") for unit in expected_root_units
                     if isinstance(unit, Mapping)}
    if len(expected_root) != len(expected_root_units) or None in expected_root:
        raise ValueError("parallel stage plan has invalid root unit identities")

    episodes = []
    seen_units = set()
    fingerprints = []
    for environment in environments:
        if not isinstance(environment, Mapping):
            raise ValueError("parallel environment entry must be an object")
        directory = environment.get("output")
        child_plan = environment.get("plan")
        if (not isinstance(directory, str) or Path(directory).name != directory
                or not directory.startswith("env") or not isinstance(child_plan, Mapping)):
            raise ValueError("parallel environment identity is invalid")
        folder = root / directory
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("parallel environment artifact is missing or unsafe")
        units = child_plan.get("units")
        if not isinstance(units, list):
            raise ValueError("parallel child plan must list units")
        child_unit_ids = [unit.get("unit_id") for unit in units if isinstance(unit, Mapping)]
        if len(child_unit_ids) != len(units) or len(set(child_unit_ids)) != len(child_unit_ids):
            raise ValueError("parallel child plan has invalid unit identities")
        if not set(child_unit_ids).issubset(expected_root):
            raise ValueError("parallel child units are outside the root plan")
        if seen_units.intersection(child_unit_ids):
            raise ValueError("parallel child plans overlap units")
        seen_units.update(child_unit_ids)
        artifact = read_stage_artifact(folder, child_plan, include_records=True)
        if artifact is None:
            records = []
        else:
            records = artifact["records"]
        by_id = {record["unit_id"]: record for record in records}
        if len(by_id) != len(records) or not set(by_id).issubset(child_unit_ids):
            raise ValueError("parallel child terminal records do not match frozen units")

        execution = None
        if child_plan.get("stage_chunk_ack") is True and artifact is not None:
            execution = summarize_stage_diagnostics(folder / "stage_diagnostics.json")
            fingerprints.append([directory, execution.get("source_fingerprint")])
            execution_by_id = {}
            for episode in execution["episodes"]:
                native = episode.get("identity") or {}
                unit_id = native.get("unit_id")
                if unit_id in execution_by_id:
                    raise ValueError("parallel child execution summary duplicates a unit")
                execution_by_id[unit_id] = episode
        else:
            execution_by_id = {}
            fingerprints.append([directory, "execution_receipts_not_recorded"])

        for unit in units:
            unit_id = unit["unit_id"]
            record = by_id.get(unit_id)
            if record is None:
                entry = {"episode_id": unit_id, "control_mode": "unknown",
                         "execution_steps": None, "expected_control_steps": None,
                         "files": {}, "missing_files": ["terminal_unit_record"]}
                summary = _unknown_summary(entry)
                summary["unknown"] = ["terminal_unit_record_missing"]
                attempt_index = None
                files = {}
                missing = entry["missing_files"]
            elif execution is not None and unit_id in execution_by_id:
                episode = execution_by_id[unit_id]
                record_attempt = record.get("attempt_index", 1)
                if episode.get("identity", {}).get("attempt_index") not in (None, record_attempt):
                    raise ValueError("parallel child attempt does not match its execution receipt")
                summary = episode["summary"]
                attempt_index = record_attempt
                files = {kind: f"{directory}/{relative}"
                         for kind, relative in episode.get("files", {}).items()}
                missing = list(episode.get("missing_files", []))
            else:
                entry = {"episode_id": unit_id, "control_mode": "unknown",
                         "execution_steps": None, "expected_control_steps": record.get("steps"),
                         "files": {}, "missing_files": ["stage_chunk_applied"]}
                summary = _unknown_summary(entry)
                summary["unknown"] = ["stage_action_evidence_not_recorded"]
                attempt_index = record.get("attempt_index", 1)
                files = {}
                missing = entry["missing_files"]
            episodes.append({
                "episode_id": f"{directory}/{unit_id}",
                "identity": {"environment": directory, "unit_id": unit_id,
                             "attempt_index": attempt_index},
                "files": files,
                "missing_files": missing,
                "integrity_errors": [],
                "summary": summary,
            })

    if seen_units != expected_root:
        raise ValueError("parallel child environment list does not cover root units")
    complete = sum(episode["summary"].get("status") == "complete" for episode in episodes)
    result = {
        "schema": "b1k2026-execution-summary-v1",
        "status": "complete" if episodes and complete == len(episodes) else "incomplete",
        "coverage": {"listed_episodes": len(episodes), "complete_episodes": complete},
        "episodes": episodes,
    }
    encoded = json.dumps(fingerprints, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True).encode()
    result["source_fingerprint"] = hashlib.sha256(encoded).hexdigest()
    return result
