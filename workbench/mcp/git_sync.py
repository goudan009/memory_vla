"""Trigger the existing fixed-repository sync service and verify its outcome."""
from __future__ import annotations

import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    from .git_reader import _git, _head, _root, _text
except ImportError:
    from git_reader import _git, _head, _root, _text

UNIT = "memory-vla-workbench-ui-sync.service"
SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def validate_commit(expected_commit: str) -> str:
    if not SHA.fullmatch(expected_commit):
        raise ValueError("expected_commit must be a full lowercase Git commit SHA.")
    return expected_commit


def _receipt(root: Path, since: datetime) -> dict | None:
    path = Path(_text(_git(root, "rev-parse", "--path-format=absolute",
                           "--git-path", "workbench-sync-status.json")))
    try:
        with path.open("rb") as stream:
            raw = stream.read(32769)
        if len(raw) > 32768:
            return None
        value = json.loads(raw)
        if not isinstance(value, dict) or value.get("schema") != 1:
            return None
        stamp = datetime.fromisoformat(value["checked_at"])
        if stamp < since:
            return None
        # Only return the existing receipt's bounded, non-secret fields.
        receipt = {k: value[k] for k in ("checked_at", "status", "reason",
                "local_before", "remote", "local_after") if k in value}
        paths = value.get("paths")
        if isinstance(paths, list):
            receipt["paths"] = [v[:1024] for v in paths[:100]
                                if isinstance(v, str) and v and not v.startswith("/")
                                and ".." not in Path(v).parts]
        blockers = value.get("blockers")
        if isinstance(blockers, list):
            receipt["blockers"] = [
                {k: b[k][:512] for k in ("kind", "device", "job_id", "state", "reason")
                 if isinstance(b.get(k), str)}
                for b in blockers[:50] if isinstance(b, dict)]
        return receipt
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _snapshot(root: Path, expected: str) -> dict:
    head = _head(root)
    included = _git(root, "merge-base", "--is-ancestor", expected, head,
                    optional=True) is not None
    return {"head": head, "expected_commit": expected,
            "expected_commit_in_head": included}


def sync_git(root: Path, expected_commit: str) -> dict:
    expected = validate_commit(expected_commit)
    root = _root(root)
    since = datetime.now(timezone.utc)
    before = _snapshot(root, expected)
    # No arbitrary commands, paths, service names, or force options.
    # The existing oneshot owns its normal Git lock and merge policy.
    try:
        result = subprocess.run(
            ["/usr/bin/systemctl", "--user", "start", "--no-block", UNIT],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=8, check=False,
        )
    except subprocess.TimeoutExpired:
        return dict(ok=False, status="trigger_unknown", submitted=None,
                    unit=UNIT, **_snapshot(root, expected))
    except OSError:
        return dict(ok=False, status="trigger_failed", submitted=False,
                    unit=UNIT, **before)
    if result.returncode:
        return dict(ok=False, status="trigger_failed", submitted=False,
                    exit_code=result.returncode, unit=UNIT, **before)

    deadline = time.monotonic() + 12
    while True:
        receipt = _receipt(root, since)
        current = _snapshot(root, expected)
        if current["expected_commit_in_head"]:
            return dict(ok=True, status="commit_in_head", submitted=True,
                        unit=UNIT, receipt=receipt, **current)
        if receipt is not None and receipt.get("status") in ("deferred", "failed"):
            return dict(ok=False, status=receipt["status"], submitted=True,
                        unit=UNIT, receipt=receipt, **current)
        if time.monotonic() >= deadline:
            return dict(ok=False, status="pending", submitted=True,
                        unit=UNIT, receipt=receipt, **current)
        time.sleep(0.5)
