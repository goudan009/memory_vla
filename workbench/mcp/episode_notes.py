"""Bounded, identity-scoped episode notes using the existing Workbench API."""
from __future__ import annotations

import hashlib
import json
import httpx

try:
    from .workbench_client import WorkbenchError
except ImportError:
    from workbench_client import WorkbenchError

ROUTE = "/api/episode-notes"


def _fail(message, code="invalid_operation"):
    raise WorkbenchError(code, message)


def _keys(row):
    if row.get("stage_protocol") == "diagnostic-stage-v1":
        keys = ["native:" + r["unit_id"] for r in row.get("stage_records", [])
                if isinstance(r, dict) and isinstance(r.get("unit_id"), str)]
    else:
        keys = ["native:" + k for k in row.get("native_episode_keys", []) if isinstance(k, str)]
    if len(set(keys)) != len(keys):
        _fail("recorded episode keys are ambiguous")
    return keys


async def _read(workbench, job_id, index, key):
    record = await workbench._request(ROUTE, params={
        "run": "b1k2026/" + job_id, "episode_index": index, "episode_key": key})
    if (not isinstance(record, dict) or record.get("episode_index") != index
            or record.get("key", key) != key or not isinstance(record.get("notes"), str)):
        _fail("episode note identity mismatch", "invalid_response")
    return {"episode_index": index, "episode_key": key, "notes": record["notes"]}


async def read_notes(workbench, job_id, row):
    # The existing bulk endpoint returns all recorded notes in one request.
    keys = _keys(row)
    data = await workbench._request("/api/human-review", params={"run": "b1k2026/" + job_id})
    entries = data.get("episodes") if isinstance(data, dict) else None
    if not isinstance(entries, dict) or set(entries) != set(keys):
        _fail("episode inventory changed; refresh exact keys", "invalid_response")
    result = []
    for index, key in enumerate(keys, 1):
        entry = entries[key]
        if not isinstance(entry, dict):
            _fail("invalid episode review entry", "invalid_response")
        note = entry.get("notes")
        if note is None:
            result.append(dict(episode_index=index, episode_key=key, notes=""))
        elif (isinstance(note, dict) and note.get("key") == key
              and note.get("episode_index") == index and isinstance(note.get("notes"), str)):
            result.append(dict(episode_index=index, episode_key=key, notes=note["notes"]))
        else:
            _fail("episode note identity mismatch", "invalid_response")
    return result


async def _post(workbench, job_id, index, key, notes):
    try:
        async with httpx.AsyncClient(base_url=workbench.base_url, timeout=20,
                trust_env=False, follow_redirects=False) as client:
            response = await client.post(ROUTE, json={
                "run": "b1k2026/" + job_id, "episode_index": index,
                "episode_key": key, "notes": notes})
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise WorkbenchError("submission_unknown", "Note write response unavailable; read back before retrying") from exc
    if (response.status_code != 200 or not isinstance(data, dict)
            or data.get("key") != key or data.get("episode_index") != index
            or data.get("notes") != notes):
        _fail("Workbench rejected or did not confirm exact note; read back before retrying",
              "submission_unknown" if response.status_code >= 500 or response.status_code == 200 else "native_rejected")


async def append_notes(workbench, job_id, row, entries, preview, preview_sha256):
    if not isinstance(entries, list) or not 1 <= len(entries) <= 50:
        _fail("episode_notes requires 1..50 entries")
    keys = _keys(row)
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"episode_index", "episode_key", "notes"}:
            _fail("each entry requires episode_index, episode_key, notes")
        index, key, note = entry["episode_index"], entry["episode_key"], entry["notes"]
        if (type(index) is not int or not 1 <= index <= len(keys) or key != keys[index-1]
                or key in seen or not isinstance(note, str) or not note.strip() or len(note) > 2000):
            _fail("invalid, duplicate or mismatched recorded episode note")
        seen.add(key)
    current = {r["episode_key"]: r for r in await read_notes(workbench, job_id, row)}
    plan = []
    for entry in entries:
        index, key, note = entry["episode_index"], entry["episode_key"], entry["notes"].strip()
        old = current[key]["notes"]
        # Preserve human edits; identical appended blocks are idempotent.
        new = old if old == note or old.endswith("\n\n" + note) else (old + "\n\n" + note if old else note)
        if len(new) > 2000:
            _fail("appended note would exceed Workbench's 2000 character limit")
        plan.append(dict(episode_index=index, episode_key=key, before=old, notes=new))
    sha = hashlib.sha256(json.dumps({"job_id": job_id, "plan": plan}, ensure_ascii=False,
                            sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if preview:
        return dict(ok=True, status="preview", job_id=job_id, operation="append_episode_notes",
                    preview_sha256=sha, entries=plan)
    if sha != preview_sha256:
        _fail("notes changed or preview mismatch; obtain fresh preview", "preview_mismatch")
    verified = []
    for entry in plan:
        index, key, note = entry["episode_index"], entry["episode_key"], entry["notes"]
        try:
            observed = await _read(workbench, job_id, index, key)
            if observed["notes"] != entry["before"]:
                _fail("note changed since preview", "preview_mismatch")
            if note != observed["notes"]:
                await _post(workbench, job_id, index, key, note)
            check = await _read(workbench, job_id, index, key)
            if check["notes"] != note:
                _fail("note read-back mismatch", "submission_unknown")
            verified.append(check)
        except (WorkbenchError, httpx.HTTPError) as exc:
            return dict(ok=False, status="partial" if verified else "unconfirmed", job_id=job_id,
                        operation="append_episode_notes", verified=verified,
                        failed_episode_key=key, error=str(exc), note="Read notes before a fresh preview; no automatic replay.")
    return dict(ok=True, status="verified", job_id=job_id, operation="append_episode_notes",
                verified=verified, count=len(verified))
