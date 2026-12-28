"""Cache-only MCP projection of the Workbench's registered dataset distribution API."""
from __future__ import annotations

import json
import re

from .operations import bounded
from .workbench_client import WorkbenchError

# IDs can include registered split components. Never interpolate an ID into a URL.
_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*(?:/[a-zA-Z0-9][a-zA-Z0-9._-]*)*")
_REPORT = "/api/data/distribution"
_MAX_WARNING_BYTES = 4096
_MAX_WARNINGS = 32
_STEP_FIELDS = ("k", "count", "q01", "q99", "midpoint", "effective_min", "effective_max",
                "zero_normalized_raw", "zero_normalized", "range_ratio", "one_sided",
                "still_fraction", "clip_fraction", "clip_low_fraction", "clip_high_fraction", "flags")
_CHANNEL_FIELDS = ("id", "name", "group", "unit", "mode", "action_index", "bounds_source")


def _invalid(message):
    raise WorkbenchError("invalid_operation", message)


def _malformed():
    raise WorkbenchError("invalid_response", "Unexpected Workbench distribution cache schema.")


def _project(row, fields):
    return {key: row[key] for key in fields if key in row}


def _warning_summary(report):
    # Diagnostics can fall back to empirical bounds or have an empty horizon
    # population. Those caveats are required even on a no-flags response.
    warnings = report.get("warnings", [])
    if not isinstance(warnings, list) or any(
        not isinstance(item, str) or not item or not item.isprintable() for item in warnings
    ):
        _malformed()
    items, used = [], 2  # JSON list delimiters.
    for warning in warnings:
        nbytes = len(json.dumps(warning, ensure_ascii=False).encode("utf-8")) + (1 if items else 0)
        if len(items) >= _MAX_WARNINGS or used + nbytes > _MAX_WARNING_BYTES:
            break
        items.append(warning)
        used += nbytes
    return {"warnings": items, "warnings_total": len(warnings),
            "warnings_truncated": len(items) < len(warnings)}


async def read_distribution(client, *, section, dataset_id, channel_id, k, offset, limit):
    """Read a fixed GET endpoint; no refresh flag, cache generation, command or file API."""
    if section not in ("datasets", "summary", "channels", "channel"):
        _invalid("distribution section must be datasets, summary, channels or channel")
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 200:
        _invalid("offset >= 0 and limit 1..200 required")
    if section == "datasets":
        if any(x is not None for x in (dataset_id, channel_id, k)):
            _invalid("datasets accepts only pagination")
        payload = await client._request(_REPORT + "/datasets")
        rows = payload.get("datasets") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or not all(isinstance(row, dict) and isinstance(row.get("id"), str) for row in rows):
            _malformed()
        return {"ok": True, "status": "ok", **bounded([_project(row, ("id", "label")) for row in rows], offset, limit)}
    if not isinstance(dataset_id, str) or len(dataset_id) > 256 or not _ID.fullmatch(dataset_id):
        _invalid("exact registered dataset_id required; use section=datasets")
    if section == "channel":
        if not isinstance(channel_id, str) or not 0 < len(channel_id) <= 256 or not channel_id.isprintable():
            _invalid("channel requires exact channel_id from section=channels")
        if k is not None and (type(k) is not int or k < 0):
            _invalid("k must be a nonnegative integer for a relative channel")
    elif channel_id is not None or k is not None:
        _invalid("channel_id and k are only valid for section=channel")

    payload = await client._request(_REPORT, params={"dataset_id": dataset_id})
    if not isinstance(payload, dict) or payload.get("dataset_id") != dataset_id:
        _malformed()
    status = payload.get("status")
    if status in ("missing", "stale"):
        return {"ok": False, "status": "cache_" + status, "dataset_id": dataset_id,
                "message": "Generate or refresh this dataset in the Workbench distribution panel."}
    report = payload.get("report")
    if status != "ready" or not isinstance(report, dict) or report.get("schema_version") != 1:
        _malformed()
    channels = report.get("channels")
    if not isinstance(channels, list):
        _malformed()
    base = {"ok": True, "status": "ready", "dataset_id": dataset_id,
            **_warning_summary(report),
            **_project(payload, ("fingerprint",)),
            **_project(report, ("schema_version", "horizon", "frame_count", "episode_count",
                                 "profile", "population", "clipping"))}
    rows = []
    for channel in channels:
        if not isinstance(channel, dict) or not isinstance(channel.get("id"), str):
            _malformed()
        if section == "channel" and channel["id"] != channel_id:
            continue
        steps = channel.get("steps")
        if not isinstance(steps, list) or not all(
            isinstance(step, dict) and "k" in step and isinstance(step.get("flags"), list)
            and all(isinstance(flag, str) for flag in step["flags"]) for step in steps
        ):
            _malformed()
        header = _project(channel, _CHANNEL_FIELDS)
        if section == "channel":
            if k is not None:
                if channel.get("mode") != "relative":
                    _invalid("absolute channels use global statistics; omit k")
                steps = [step for step in steps if step["k"] == k]
                if not steps:
                    _invalid("k is outside this channel's recorded horizon")
            return {**base, "channel": header,
                    **bounded([_project(step, _STEP_FIELDS) for step in steps], offset, limit)}
        flagged = [step for step in steps if step["flags"]]
        if section == "summary" and not flagged:
            continue
        rows.append({**header, "flags": sorted({flag for step in flagged for flag in step["flags"]}),
                     "flagged_steps": [step["k"] for step in flagged]})
    if section == "channel":
        _invalid("unknown channel_id; use section=channels")
    rows.sort(key=lambda row: (-len(row["flags"]), -len(row["flagged_steps"]), row["id"]))
    return {**base, **bounded(rows, offset, limit)}
