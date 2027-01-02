"""Bound, atomic Task40 contact reports and offline terminal-job backfill."""
import argparse
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from . import episode_diagnostics as ed
from . import task40_collision as rules
from .episode_query_index import _native_rows

NAME = "task40_collision_report.json"
_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError)


@lru_cache(maxsize=1)
def _detector():
    from . import episode_query_index, task40_flow
    from benchmarks.b1k2026.evaluation import spatial_truth
    h = hashlib.sha256(rules.SCHEMA.encode())
    for source in (__file__, rules.__file__, ed.__file__, episode_query_index.__file__,
                   task40_flow.__file__, spatial_truth.__file__, rules.spec.__file__):
        h.update(Path(source).read_bytes())
    return h.hexdigest()


def revision(directory, rows):
    return hashlib.sha256((_detector() + ":" + ed._report_revision(directory, rows)).encode()).hexdigest()


def _read(path, rev):
    try:
        data = ed._json(ed._file(path.parent, path.name, ed.MAX_TRACE))
        if (data.get("schema") == rules.SCHEMA and data.get("revision") == rev
                and data.get("status") == "complete" and isinstance(data.get("rows"), list)
                and len(data["rows"]) == data.get("total") and isinstance(data.get("_pair_counts"), dict)):
            return data
    except _ERRORS:
        pass
    return None


def build(directory, rows):
    directory, ordered = ed._report_args(directory, rows)
    path = ordered.with_name(NAME)
    path.parent.mkdir(exist_ok=True)
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError("unsafe collision report destination")
    fd = os.open(path.parent / ".task40_collision_report.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rev = revision(directory, rows)
        cached = _read(path, rev)
        if cached is not None:
            return cached
        episodes, pair_counts = [], []
        for row in rows:
            if ed._REPORT_STOP:
                raise ValueError("report worker stopping")
            summary = {k: row.get(k) for k in ("key", "episode_index", "instance_id", "rollout_id", "steps", "valid")}
            episodes.append(summary)
            if row.get("valid") is not True:
                continue
            try:
                native_path, native = ed._full_result_binding(directory, row)
                ed._require_full_validity(native_path, native)
            except _ERRORS:
                summary.update(valid=None, reason="native terminal identity or validity unverified")
                continue
            try:
                record, pairs = ed._full_episode(directory, row, collision_only=True)
                summary.update(record)
                if not record["global_metrics"]["samples"]:
                    summary["reason"] = "no verified contact samples"
                pair_counts.append({scope:[[r,o,n,1] for (r,o),n in counts.items()]
                                    for scope,counts in pairs.items()})
            except _ERRORS:
                summary["reason"] = "incomplete or invalid source evidence"
        all_pairs = rules.merge_pairs(pair_counts)
        terminal = ed._json(ed._file(directory, "evaluation.json", ed.MAX_MANIFEST))
        scope = ("engineering" if terminal.get("engineering_smoke") is True or
                 terminal.get("research_denominator_eligible") is False else "registered_full_task")
        report = dict(rules.summarize(episodes, all_pairs), rows=episodes, _pair_counts=all_pairs,
                      revision=rev, status="complete", scope=scope)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                             prefix=".collision-report-", delete=False) as f:
                tmp = Path(f.name)
                json.dump(report, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                f.flush()
                os.fsync(f.fileno())
            ed._report_args(directory, rows)
            if revision(directory, rows) != rev or ed._REPORT_STOP:
                raise ValueError("collision report source changed")
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        return report


def get(directory, rows):
    """Hot path: stat bound inputs and read small sibling JSON; never parse raw JSONL."""
    directory, ordered = ed._report_args(directory, rows)
    rev = revision(directory, rows)
    report = _read(ordered.with_name(NAME), rev)
    if report is not None:
        return report
    with ed._REPORT_LOCK:
        failed = ed._REPORT_RETRY.get(str(directory), 0) > time.monotonic()
    ed.request_ordered_report(directory, rows, collision_only=True)
    return dict(schema=rules.SCHEMA, status="unknown" if failed else "pending", revision=rev)


def registered_view(scopes, resolve, *, include_rows=False):
    """One opt-in request. Never partially pool an unbuilt or duplicate batch."""
    if (not 1 <= len(scopes) <= 32 or len(set(scopes)) != len(scopes)
            or any(not s.startswith("b1k2026/") for s in scopes)):
        raise ValueError("select 1–32 distinct registered B1K2026 evaluations")
    batches = []
    seen = set()
    for scope in scopes:
        directory, rows = resolve(scope)
        canonical = Path(directory).resolve()
        if canonical in seen:
            raise ValueError("duplicate physical evaluation")
        seen.add(canonical)
        batches.append(get(directory, rows))
    if len(batches) == 1:
        return {k:v for k,v in batches[0].items() if k not in ("_pair_counts", "rows") or (k == "rows" and include_rows)}
    pending = {s:b["status"] for s,b in zip(scopes,batches) if b["status"] != "complete"}
    if pending:
        status = "unknown" if "unknown" in pending.values() else "pending"
        return dict(schema=rules.SCHEMA, status=status, waiting=pending)
    pairs = rules.merge_pairs(b["_pair_counts"] for b in batches)
    rows = [r for b in batches for r in b["rows"]]
    summaries = [dict(run=s, scope=b["scope"], total=b["total"], global_metrics=b["global_metrics"],
                      stages=[{k:v for k,v in stage.items() if k != "top_pairs"} for stage in b["stages"]],
                      unexpected_external=b["unexpected_external"],
                      self_collision=b["self_collision"], top_self_pairs=b["top_self_pairs"],
                      unclassified_external_objects=b["unclassified_external_objects"],
                      transitions=b["transitions"], top_pairs=b["top_pairs"],
                      top_pairs_by_episodes=b["top_pairs_by_episodes"],
                      revision=b["revision"]) for s,b in zip(scopes,batches)]
    return dict(rules.summarize(rows, pairs), status="complete", batches=summaries,
                scope="pooled_registered_jobs")


def backfill(directory, *, experiment=False):
    """Explicit offline entry point. Skip unrelated/running jobs, never touch their outputs."""
    root = Path(directory).resolve(strict=True)
    paths = sorted(root.rglob("evaluation.json")) if experiment else [root / "evaluation.json"]
    for path in paths:
        if path.resolve()!=path or not path.is_relative_to(root):
            raise ValueError("unsafe evaluation manifest path")
        data = ed._json(ed._file(path.parent, path.name, ed.MAX_MANIFEST))
        if experiment and (data.get("task_id") not in ("make_microwave_popcorn", 40) or
                data.get("stage_protocol") == "diagnostic-stage-v1" or
                data.get("state") not in ("complete","completed","failed","cancelled","canceled","stopped","exited","interrupted") or
                not data.get("native_episode_keys")):
            continue
        if data.get("task_id") == 40:
            data = dict(data, task_id="make_microwave_popcorn")
        listed = _native_rows(data)
        report = build(path.parent, [dict(listed[i], episode_index=ordinal) for ordinal,i in
                                    enumerate(ed._selected_report_indices(data), 1)])
        yield str(path.parent), report["revision"], report["total"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory")
    cli.add_argument("--experiment", action="store_true", help="recurse over terminal Task40 evaluations")
    args = cli.parse_args()
    for item in backfill(args.directory, experiment=args.experiment):
        print(json.dumps(item, ensure_ascii=False))
