"""Read independent engineering evidence without mutating training artifacts."""
import json
import re
from pathlib import Path

REGISTRY = Path("Output/B1k2026/engineering/registry.json")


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
        records.append(row)
    if report_id is not None:
        row = next((r for r in records if r["eng_id"] == report_id), None)
        if row is None or not row["report_available"]:
            raise ValueError("engineering evidence is unavailable")
        return {"report": (root / row["report"]).read_text(encoding="utf-8"), "eng_id": report_id}
    return {"jobs": records}
