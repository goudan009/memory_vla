"""Read independent engineering evidence without mutating training artifacts."""
import json
from datetime import datetime, timezone, timedelta
import re
from pathlib import Path

REGISTRY = Path("Output/B1k2026/engineering/registry.json")


def agent_activity(item, now=None):
    """Last reported activity, not a process-liveness guarantee."""
    session = item.get('agent_session')
    if not isinstance(session, str) or not session.strip():
        return None
    if item.get('status') not in ('running', 'in_progress', 'testing', 'fixing'):
        return None
    now = now or datetime.now(timezone.utc)
    stamp = item.get('agent_updated_at')
    try:
        observed = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
        if observed.tzinfo is None:
            raise ValueError('missing timezone')
        age = now - observed
        fresh = timedelta(0) <= age <= timedelta(minutes=30)
    except (AttributeError, TypeError, ValueError, OverflowError):
        fresh = False
    return dict(session=session, updated_at=stamp if isinstance(stamp, str) else None,
                fresh=fresh)


def engineering_catalog(root, report_id=None):
    root = Path(root).resolve()
    registry = root / REGISTRY
    if not registry.is_file():
        return {"jobs": []}
    data = json.loads(registry.read_text(encoding="utf-8"))
    if data.get("schema") != "b1k2026-engineering-registry-v1":
        raise ValueError("unknown engineering registry schema")
    records, ids, legacy = [], set(), set()
    for item in data["records"]:
        key = item["eng_id"]
        old = item.get("legacy_run_id")
        if not re.fullmatch(r"eng[0-9]{3,}", key) or key in ids or (old and old in legacy):
            raise ValueError("duplicate or invalid engineering identity")
        ids.add(key)
        if old:
            legacy.add(old)
        report = (root / item["report"]).resolve()
        if not report.is_relative_to(root) or report.suffix != ".md":
            raise ValueError("invalid engineering evidence path")
        row = dict(item, benchmark="b1k2026", report_available=report.is_file())
        row.pop("agent_activity", None)
        activity = agent_activity(item)
        if activity is not None:
            row["agent_activity"] = activity
        records.append(row)
    if report_id is not None:
        row = next((r for r in records if r["eng_id"] == report_id), None)
        if row is None or not row["report_available"]:
            raise ValueError("engineering evidence is unavailable")
        return {"report": (root / row["report"]).read_text(encoding="utf-8"), "eng_id": report_id}
    return {"jobs": records}
