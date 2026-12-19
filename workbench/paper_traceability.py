"""Read-only links between frozen manuscripts and registered evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

SCHEMA = "paper-traceability-v1"
ID = r"[A-Za-z0-9_-]{1,128}"
SHA = r"[0-9a-f]{64}"
DRAFT = r"paper/drafts/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.md"
MAX_BYTES = 512 * 1024


def _exact(pattern, value):
    return isinstance(value, str) and bool(re.fullmatch(pattern, value))


def _obj(value):
    return value if isinstance(value, dict) else {}


def _read(root, relative, parent):
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root / parent) or not path.is_file():
        raise ValueError("文档不可读")
    with path.open("rb") as f:
        value = f.read(MAX_BYTES + 1)
    if len(value) > MAX_BYTES:
        raise ValueError("文档大小超限")
    return value


def _draft(root, paper, preview):
    path, revision, sha = (paper.get(k) for k in ("manuscript", "paper_revision", "manuscript_sha256"))
    if not (_exact(DRAFT, path) and _exact(r"[0-9a-f]{40}", revision) and _exact(SHA, sha)):
        raise ValueError("稿件身份未冻结")
    out = dict(path=path, revision=revision, url=f"https://github.com/goudan009/memory_vla/blob/{revision}/{path}")
    if preview:
        try:
            data = _read(root, path, "paper/drafts")
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("工作台副本和冻结稿件不同")
            out.update(state="verified_snapshot", text=data.decode("utf-8"))
        except (OSError, ValueError):
            out.update(state="snapshot_unavailable")
    return out


def stage_pairing(plan, records, row):
    """Use existing validated native stage units, not path or name heuristics."""
    keys = ("protocol", "scene_protocol", "registry_sha256", "bundle_sha256",
            "source_episode_id", "source_sha256", "task_prompt", "selection")
    mode = _obj(row.get("policy_identity")).get("control_mode")
    if (not all(plan.get(k) for k in keys) or not mode or type(row.get("rtc")) is not bool
            or not plan.get("units") or not isinstance(records, list)):
        return None
    registered = {r.get("unit_id"): r for r in records}
    if len(registered) != len(records):
        return None
    units = {}
    for unit in plan["units"]:
        seed = unit.get("seed")
        rec = _obj(registered.get(unit.get("unit_id")))
        if (type(seed) is not int or seed in units or rec.get("seed") != seed
                or type(rec.get("valid")) is not bool):
            return None
        condition = {k: unit.get(k) for k in ("state_ref", "budgets", "hold_steps", "stages", "execution")}
        if not all(condition.values()):
            return None
        units[seed] = (condition, rec["valid"])
    if len(units) != len(registered):
        return None
    return dict(config={**{k: plan[k] for k in keys}, "controller": mode, "rtc": row["rtc"],
                        "door_condition": plan.get("door_condition"), "door_completion": plan.get("door_completion"),
                        "recovery_mode": row.get("recovery_mode")},
                units=units)


def _measurement(row):
    source, outcome = (("stage_metric_records", "sequence_success")
                       if row.get("stage_protocol") == "diagnostic-stage-v1" else ("native_metrics", "success"))
    records, planned = row.get(source), row.get("requested_episodes")
    if (not isinstance(records, list) or not records or type(planned) is not int or planned <= 0
            or any(type(_obj(r).get("valid")) is not bool for r in records)):
        return None
    valid = [r for r in records if r["valid"]]
    if not 0 < len(valid) <= planned or any(type(r.get(outcome)) is not bool for r in valid):
        return None
    return dict(successes=sum(r[outcome] for r in valid), effective_n=len(valid), planned_n=planned,
                invalid_rows=len(records) - len(valid))


def _evaluation(e, lookup):
    eval_id, run, sha = (e.get(k) for k in ("eval_id", "run_id", "checkpoint_sha256"))
    out = {k: e.get(k) for k in ("label", "method_version", "run_id", "checkpoint_sha256", "eval_id")}
    if not (_exact(ID, eval_id) and _exact(ID, run) and _exact(SHA, sha)):
        return dict(out, verification="mismatch"), None
    row = _obj(lookup(eval_id))
    if not row:
        return dict(out, verification="unavailable"), None
    policy = _obj(row.get("policy_identity"))
    training = _obj(policy.get("training_identity"))
    actual_run = training.get("run_id")
    observed_shas = {v for v in (row.get("checkpoint_sha256"), policy.get("checkpoint_sha256"),
                                 training.get("checkpoint_sha256")) if isinstance(v, str) and v}
    alternate = row.get("policy_identities")
    if isinstance(alternate, list):
        observed_shas.update(p["checkpoint_sha256"] for p in alternate if isinstance(p, dict)
                             and isinstance(p.get("checkpoint_sha256"), str) and p["checkpoint_sha256"])
    state = row.get("state")
    out["workbench_state"] = state
    if row.get("id") != eval_id or observed_shas - {sha} or (actual_run and actual_run != run):
        return dict(out, verification="mismatch"), None
    if row.get("engineering_smoke") is True or row.get("research_denominator_eligible") is False:
        return dict(out, verification="not_research_record"), None
    if state in ("failed", "cancelled", "canceled", "interrupted", "error"):
        return dict(out, verification="terminal_no_result"), None
    if not actual_run or not observed_shas:
        return dict(out, verification="identity_unknown"), None
    if state not in ("complete", "completed"):
        return dict(out, verification="not_complete"), None
    value = _measurement(row)
    if value is None:
        return dict(out, verification="no_valid_result"), None
    if any(k in e and e[k] != value[k] for k in ("successes", "effective_n")):
        return dict(out, verification="mismatch"), None
    return dict(out, verification="observed", measurement=value), row.get("paper_pairing")


def _comparison(e, lookup):
    left, a = _evaluation(_obj(e.get("a")), lookup)
    right, b = _evaluation(_obj(e.get("b")), lookup)
    out = dict(a=left, b=right, verification="pairing_unknown")
    if left.get("eval_id") == right.get("eval_id") or "mismatch" in (left["verification"], right["verification"]):
        return dict(out, verification="mismatch")
    if not a or not b:
        return out
    if (a["config"] != b["config"] or a["units"].keys() != b["units"].keys()
            or any(cond != b["units"][seed][0] for seed, (cond, _) in a["units"].items())):
        return dict(out, verification="different_conditions")
    n = sum(valid and b["units"][seed][1] for seed, (_, valid) in a["units"].items())
    if not n:
        return out
    return dict(out, verification="matched_conditions" if n == len(a["units"]) else "matched_subset", paired_n=n)


def _diagnostic(e, read_receipt):
    out = {k: e.get(k) for k in ("receipt_id", "run_id", "method_version", "checkpoint_sha256",
                                "artifact", "artifact_sha256", "observation")}
    request, sha, name, digest = (out[k] for k in ("receipt_id", "checkpoint_sha256", "artifact", "artifact_sha256"))
    if not (_exact(ID, request) and _exact(SHA, sha) and _exact(SHA, digest) and isinstance(name, str)):
        return dict(out, verification="mismatch")
    record = _obj(read_receipt(request))
    if not record:
        return dict(out, verification="unavailable")
    if record.get("request_id") != request:
        return dict(out, verification="mismatch")
    if record.get("status") != "passed":
        return dict(out, verification="not_complete")
    real_sha = _obj(_obj(record.get("plan")).get("data_input")).get("checkpoint_sha256")
    artifact = _obj(_obj(record.get("artifacts")).get(name))
    artifact_sha = artifact.get("sha256")
    if real_sha not in (None, sha) or artifact_sha not in (None, digest):
        return dict(out, verification="mismatch")
    if not real_sha or not artifact_sha or artifact.get("status") != "ok":
        return dict(out, verification="unavailable")
    # Receipt/weight/artifact identity is not an independent window recount.
    return dict(out, verification="receipt_verified")


class UnknownDraft(ValueError):
    pass


def traceability(root: Path, lookup, read_receipt, *, draft_id=None):
    raw = _obj(json.loads(_read(root, "paper/traceability/manifest.json", "paper/traceability")))
    papers = raw.get("papers")
    if raw.get("schema") != SCHEMA or not isinstance(papers, list) or not 0 < len(papers) <= 8:
        raise ValueError("论文登记清单格式无效")
    cache = {}

    def exact_lookup(eval_id):
        if eval_id not in cache:
            if len(cache) >= 64:
                return None
            try:
                cache[eval_id] = lookup(eval_id)
            except (OSError, ValueError, KeyError, TypeError):
                cache[eval_id] = None
        return cache[eval_id]

    out, seen = [], set()
    for paper in papers:
        paper_id = _obj(paper).get("paper_id")
        if not _exact(ID, paper_id) or paper_id in seen:
            raise ValueError("论文身份无效或重复")
        seen.add(paper_id)
        if draft_id is not None and paper_id != draft_id:
            continue
        doc = _draft(root, paper, draft_id is not None)
        if draft_id is not None:
            return dict(schema=SCHEMA, manuscript=doc)
        experiments = paper.get("experiments")
        if not isinstance(experiments, list) or len(experiments) > 30:
            raise ValueError("论文实验清单无效")
        items, claims = [], set()
        for record in experiments:
            fields = ("paper_experiment_id", "claim_id", "question", "scientific_status", "review_status", "limits", "next")
            item = {k: record[k] for k in fields}
            claim = item["claim_id"]
            if not (_exact(ID, item["paper_experiment_id"]) and _exact(ID, claim)) or claim in claims:
                raise ValueError("论点身份无效或重复")
            claims.add(claim)
            values = record.get("evidence", [])
            if not isinstance(values, list) or len(values) > 12:
                raise ValueError("论文证据格式无效")
            item["evidence"] = []
            for e in values:
                kind = e.get("type")
                if kind == "evaluation":
                    fact, _ = _evaluation(e, exact_lookup)
                elif kind == "paired_comparison":
                    fact = _comparison(e, exact_lookup)
                elif kind == "diagnostic_receipt":
                    try:
                        fact = _diagnostic(e, read_receipt)
                    except (ValueError, OSError, KeyError, TypeError):
                        fact = dict(verification="unavailable", receipt_id=e.get("receipt_id"))
                else:
                    raise ValueError("未知证据类型")
                item["evidence"].append(dict(fact, type=kind, label=e.get("label")))
            items.append(item)
        out.append(dict(paper_id=paper_id, title=paper["title"], manuscript=doc, experiments=items))
    if draft_id is not None:
        raise UnknownDraft(draft_id)
    return dict(schema=SCHEMA, papers=out)

