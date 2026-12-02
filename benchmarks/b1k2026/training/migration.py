"""Safe migration of legacy additive-training artifacts into their Train root.

The 84120d2 lifecycle writes new additive phases in-place.  This module is
deliberately separate from the training worker so that historical artifacts can
be audited and migrated without importing a frozen worker or starting a job.
Only a completed, unreferenced ``continuations/appendNNN`` tree is eligible.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path


APPEND_RUN = re.compile(r"^(b1k2026__v0__v00__train\d{3,})__append(\d{3,})$")
APPEND_DIR = re.compile(r"^append\d{3,}$")
STEP_DIR = re.compile(r"^step\d{6,}$")


def split_append_run(value: str) -> tuple[str, str] | None:
    match = APPEND_RUN.fullmatch(value or "")
    return (match[1], f"append{match[2]}") if match else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree(path: Path) -> dict:
    """Return a deterministic manifest, including symlink targets."""
    if path.is_symlink():
        return {"bytes": 0, "files": {".": {"kind": "symlink", "target": os.readlink(path)}}}
    if path.is_file():
        size = path.stat().st_size
        return {"bytes": size, "files": {".": {"kind": "file", "bytes": size, "sha256": _sha256(path)}}}
    files, total = {}, 0
    if not path.exists():
        return {"bytes": 0, "files": {}}
    for item in sorted(path.rglob("*")):
        rel = str(item.relative_to(path))
        if item.is_symlink():
            files[rel] = {"kind": "symlink", "target": os.readlink(item)}
        elif item.is_file():
            size = item.stat().st_size
            total += size
            files[rel] = {"kind": "file", "bytes": size, "sha256": _sha256(item)}
    return {"bytes": total, "files": files}


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text()) if path.is_file() else default
    except (OSError, ValueError, TypeError):
        return default


def _process_uses(path: Path) -> list[dict]:
    """Find live processes whose command line still names *path*.

    This runs on the device owning the artifact (including the A100 remote
    manager) and is intentionally conservative: an unreadable process is not
    treated as safe to move.
    """
    needle = str(path.resolve())
    result = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            raw = (proc / "cmdline").read_bytes()
            if needle.encode() in raw:
                result.append({"pid": int(proc.name), "command": raw.decode(errors="replace").replace("\0", " ").strip()})
        except (OSError, ValueError):
            continue
    return result


def _record(marker: Path, active_runs: set[str]) -> dict:
    plan = _read_json(marker, {}) or {}
    source = marker.parent
    parent = source.parent.parent
    status = _read_json(source / "status.json", {}) or {}
    append = source.name
    run = plan.get("workbench_job_id") or plan.get("run_id")
    parsed = split_append_run(run or "")
    base_run = parsed[0] if parsed else plan.get("run_id")
    active = bool(run in active_runs or status.get("state") in {"starting", "running", "queued", "waiting_for_gpus"}
                  or _process_uses(source))
    steps = []
    for step in sorted(source.iterdir()) if source.is_dir() else ():
        if step.is_dir() and STEP_DIR.fullmatch(step.name):
            index = _read_json(step / "checkpoint_index.json")
            checkpoint = step / "checkpoint"
            steps.append({"name": step.name, "step": int(step.name[4:]),
                          "path": str(step), "checkpoint": str(checkpoint) if checkpoint.exists() else None,
                          "checkpoint_sha256": (index or {}).get("checkpoint_sha256"),
                          "tree": _tree(step)})
    record = dict(run=run, base_run=base_run, append=append, source=str(source), target=str(parent),
                  status=status.get("state"), active=active, active_processes=_process_uses(source),
                  optimizer_steps=plan.get("optimizer_steps") or (max((x["step"] for x in steps), default=None)),
                  file_bytes=sum(x["tree"]["bytes"] for x in steps), steps=steps,
                  source_job_sha256=_sha256(marker) if marker.is_file() else None)
    return record


def scan(root, *, run: str | None = None, active_runs=()) -> list[dict]:
    """Scan all legacy append records below a canonical B1K-2026 root."""
    root = Path(root).resolve()
    selected_identity = split_append_run(run) if run else None
    active = set(active_runs)
    markers = sorted(root.glob("train*/continuations/append*/job.json"))
    records = []
    for marker in markers:
        if not APPEND_DIR.fullmatch(marker.parent.name):
            continue
        record = _record(marker, active)
        if selected_identity is None or record["run"] == run or (
                record["base_run"] == selected_identity[0] and record["append"] == selected_identity[1]):
            records.append(record)
    return records


def _token(record: dict) -> str:
    payload = {k: record[k] for k in ("run", "base_run", "append", "source", "target", "steps", "source_job_sha256")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def preview(root, *, run: str | None = None, active_runs=()) -> dict:
    records = scan(root, run=run, active_runs=active_runs)
    if not records:
        raise ValueError("未找到可迁移的 continuations/appendNNN 记录")
    if len(records) != 1:
        raise ValueError("追加训练身份不唯一，必须显式指定 run")
    record = records[0]
    if record["active"]:
        raise ValueError("追加训练或其评估仍在使用，暂缓迁移")
    if record["status"] not in {"complete", "paused", "failed", None}:
        raise ValueError("追加训练尚未进入可迁移终态")
    source = Path(record["source"])
    target = Path(record["target"])
    conflicts = []
    for item in record["steps"]:
        destination = target / item["name"]
        if destination.exists():
            existing = _tree(destination)
            if existing != item["tree"]:
                conflicts.append({"source": item["path"], "target": str(destination), "reason": "内容不同"})
    if conflicts:
        raise ValueError("目标 checkpoint 已存在且内容冲突")
    receipt = dict(schema="b1k2026-continuation-migration-v1", state="preview", created_at=time.time(),
                   record=record, expected_target=str(target), conflicts=conflicts)
    receipt["expected_migration_digest"] = _token(record)
    return receipt


def _merge_tree(source: Path, target: Path) -> list[str]:
    """Move a tree without replacing any existing file."""
    moved = []
    target.mkdir(parents=True, exist_ok=True)
    for item in sorted(source.iterdir()):
        destination = target / item.name
        if destination.exists() or destination.is_symlink():
            if _tree(item) != _tree(destination):
                raise ValueError(f"迁移目标冲突: {destination}")
            if item.is_dir() and not item.is_symlink():
                moved.extend(_merge_tree(item, destination))
                if item.exists() and not any(item.iterdir()):
                    item.rmdir()
            elif item.exists() or item.is_symlink():
                item.unlink()
            continue
        os.replace(item, destination)
        moved.append(str(destination))
    return moved


def _rewrite(value, old: str, new: str):
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [_rewrite(x, old, new) for x in value]
    if isinstance(value, dict):
        return {k: _rewrite(v, old, new) for k, v in value.items()}
    return value


def _atomic_json(path: Path, value):
    pending = path.with_suffix(path.suffix + ".migration-pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def migrate(root, *, run: str, expected_migration_digest: str, active_runs=(), confirm=False) -> dict:
    if confirm is not True:
        raise ValueError("迁移需要与 preview 匹配的 confirm=true")
    check = preview(root, run=run, active_runs=active_runs)
    if check["expected_migration_digest"] != expected_migration_digest:
        raise ValueError("迁移预览已过期，请重新 preview")
    record = check["record"]
    source, target = Path(record["source"]), Path(record["target"])
    parent_job = target / "job.json"
    parent_before = parent_job.read_bytes() if parent_job.is_file() else None
    archive = target / "migration_archive" / record["append"]
    archive.mkdir(parents=True, exist_ok=True)
    # Curves and recovery events are one logical stream after migration.  A
    # duplicate optimizer step is retained only when the serialized record is
    # different; no values are interpolated or fabricated.
    for name in ("metrics.jsonl", "loss.jsonl", "resume_events.jsonl", "additional_events.jsonl"):
        source_file, target_file = source / name, target / name
        if not source_file.is_file():
            continue
        if not target_file.exists():
            os.replace(source_file, target_file)
            continue
        rows = []
        seen = set()
        for path in (target_file, source_file):
            for line in path.read_text(errors="replace").splitlines():
                if not line.strip():
                    continue
                parsed = None
                try:
                    parsed = json.loads(line)
                    key = (parsed.get("step"), parsed.get("optimizer_step"), json.dumps(parsed, sort_keys=True)) if isinstance(parsed, dict) else line
                except ValueError:
                    key = line
                if key not in seen:
                    seen.add(key)
                    rows.append((parsed if parsed is not None else line, key))
        def sort_key(pair):
            value = pair[0]
            return (value.get("step", value.get("optimizer_step", 10**18)) if isinstance(value, dict) else 10**18,
                    json.dumps(value, sort_keys=True, ensure_ascii=False) if isinstance(value, dict) else str(value))
        rows.sort(key=sort_key)
        with target_file.open("w") as stream:
            for value, _ in rows:
                stream.write((json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else str(value)) + "\n")
        source_file.unlink()
    source_log, target_log = source / "train.log", target / "train.log"
    if source_log.is_file():
        if target_log.exists():
            with target_log.open("a") as stream:
                stream.write("\n--- migrated continuation append log ---\n")
                stream.write(source_log.read_text(errors="replace"))
            source_log.unlink()
        else:
            os.replace(source_log, target_log)
    # Preserve the exact old execution identity and all metadata outside step
    # directories as an audit artifact; it is no longer an output directory.
    for item in sorted(source.iterdir()):
        if item.is_dir() and STEP_DIR.fullmatch(item.name):
            _merge_tree(item, target / item.name)
            if item.exists() and not any(item.iterdir()):
                item.rmdir()
        else:
            os.replace(item, archive / item.name)
    if source.exists() and not any(source.iterdir()):
        source.rmdir()
    old_prefix = str(source)
    new_prefix = str(target)
    latest = max(record["steps"], key=lambda item: item["step"], default=None)
    if parent_job.is_file() and latest:
        parent = _read_json(parent_job, {}) or {}
        parent = _rewrite(parent, old_prefix, new_prefix)
        parent["run_id"] = record["base_run"]
        parent["workbench_job_id"] = record["base_run"]
        parent["output"] = new_prefix
        parent["artifact_path"] = "Output/B1k2026/v0/v00/" + target.name
        parent["optimizer_steps"] = max(parent.get("optimizer_steps") or 0, latest["step"])
        parent["continuation_migration"] = dict(schema="b1k2026-continuation-migration-v1", append=record["append"],
            source=old_prefix, migrated_at=time.time(), legacy_job_sha256=record["source_job_sha256"])
        _atomic_json(parent_job, parent)
        for name in ("run.json", "status.json", "checkpoint_index.json"):
            path = target / name
            value = _read_json(path)
            if value is None:
                continue
            value = _rewrite(value, old_prefix, new_prefix)
            value = _rewrite(value, record["run"], record["base_run"])
            if name == "run.json":
                value.update(workbench_job_id=record["base_run"], output=new_prefix,
                             optimizer_steps=latest["step"])
            elif name == "status.json":
                value.update(state="complete", step=latest["step"])
            elif name == "checkpoint_index.json":
                value.update(checkpoint=str(target / latest["name"] / "checkpoint"),
                             artifact_path="Output/B1k2026/v0/v00/" + target.name,
                             run_id=record["base_run"], optimizer_step=latest["step"])
            _atomic_json(path, value)
    # Operational JSON inside the moved step/evaluation trees must resolve to
    # the canonical Train identity.  Keep an exact copy before rewriting so
    # immutable historical evidence remains auditable.
    raw_archive = archive / "raw_before_path_rewrite"
    for step in sorted(target.glob("step[0-9]*")):
        if not step.is_dir():
            continue
        for path in step.rglob("*.json"):
            try:
                value = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            rewritten = _rewrite(_rewrite(value, old_prefix, new_prefix), record["run"], record["base_run"])
            if rewritten == value:
                continue
            rel = path.relative_to(target)
            raw = raw_archive / rel
            raw.parent.mkdir(parents=True, exist_ok=True)
            if not raw.exists():
                raw.write_bytes(path.read_bytes())
            _atomic_json(path, rewritten)
    event = dict(recorded_at=time.time(), event="migrate-continuation", run_id=record["base_run"],
                 legacy_run=record["run"], append=record["append"], source=old_prefix, target=new_prefix,
                 expected_migration_digest=expected_migration_digest, archive=str(archive),
                 parent_job_sha256=(hashlib.sha256(parent_before).hexdigest() if parent_before else None),
                 steps=[x["step"] for x in record["steps"]])
    with (target / "additional_events.jsonl").open("a") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    receipt = dict(check, state="migrated", migrated_at=event["recorded_at"], event=event,
                   archive=str(archive), target=str(target))
    _atomic_json(archive / "migration_receipt.json", receipt)
    return receipt


def manager_preview(manager, request):
    root = Path(manager.experiment_root) / "Output/B1k2026/v0/v00"
    rows = manager.snapshot().get("jobs", [])
    active = [row["run"] for row in rows if row.get("worker_alive") or row.get("state") in
              {"starting", "running", "queued", "waiting_for_gpus"}]
    return preview(root, run=request.get("run", request.get("run_id")), active_runs=active)


def manager_migrate(manager, request):
    root = Path(manager.experiment_root) / "Output/B1k2026/v0/v00"
    rows = manager.snapshot().get("jobs", [])
    active = [row["run"] for row in rows if row.get("worker_alive") or row.get("state") in
              {"starting", "running", "queued", "waiting_for_gpus"}]
    return migrate(root, run=request.get("run", request.get("run_id")),
                   expected_migration_digest=request.get("expected_migration_digest"),
                   active_runs=active, confirm=request.get("confirm") is True)
