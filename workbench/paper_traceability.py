"""Read-only links between frozen manuscripts and registered evidence."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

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


def _local_git_blob(root, revision, path):
    """A registered object lookup only; fail closed without fetching or checkout."""
    if not (root / ".git").exists():
        raise ValueError("本地无冻结版本")
    env = {"PATH": os.environ.get("PATH", os.defpath), "LC_ALL": "C",
           "GIT_NO_LAZY_FETCH": "1", "GIT_PROTOCOL_FROM_USER": "0",
           "GIT_ALLOW_PROTOCOL": "", "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0",
           "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    git = ["git", "-C", str(root), "--no-replace-objects", "-c", "protocol.allow=never",
           "cat-file"]
    object_name = f"{revision}:{path}"
    kwargs = dict(env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                  stderr=subprocess.DEVNULL, check=True, timeout=2)
    try:
        size = int(subprocess.run([*git, "-s", object_name], **kwargs).stdout)
        if not 0 < size <= MAX_BYTES:
            raise ValueError("冻结稿件大小超限")
        data = subprocess.run([*git, "blob", object_name], **kwargs).stdout
        if len(data) != size:
            raise ValueError("冻结稿件长度不符")
        return data
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("本地无冻结版本") from exc


def _revisions(paper):
    path = paper.get("manuscript")
    if not _exact(DRAFT, path):
        raise ValueError("稿件路径未登记")
    active = _obj(paper.get("current_revision"))
    historical = paper.get("historical_revisions", [])
    if not isinstance(historical, list) or len(historical) > 256:
        raise ValueError("历史版本登记无效")
    registered, seen = [], set()
    raw_current = dict(version_id=paper.get("version_id"), id=active.get("id", "current"), label=active.get("label", "已登记稿件"),
                       summary=active.get("summary", ""), revision=paper.get("paper_revision"),
                       sha256=paper.get("manuscript_sha256"))
    for entry in [raw_current, *historical]:
        entry = _obj(entry)
        revision_id, label = entry.get("id"), entry.get("label")
        revision, checksum, summary = entry.get("revision"), entry.get("sha256"), entry.get("summary", "")
        if (not _exact(ID, revision_id) or revision_id in seen
                or not _exact(r"[0-9a-f]{40}", revision) or not _exact(SHA, checksum)
                or not isinstance(label, str) or not 0 < len(label) <= 100
                or not isinstance(summary, str) or len(summary) > 500):
            raise ValueError("稿件身份未冻结或重复")
        # The stable manuscript ID changes only at an explicit milestone.
        version_id = entry.get("version_id") or paper.get("version_id") or revision_id
        if not _exact(ID, version_id):
            raise ValueError("稿件版本标识无效")
        seen.add(revision_id)
        docs = dict(version_id=version_id, id=revision_id, label=label, summary=summary, revision=revision,
                    url=f"https://github.com/goudan009/memory_vla/blob/{revision}/{path}",
                    current=not registered)
        registered.append((docs, checksum))
    return path, registered


def _draft(root, path, registered, preview):
    docs, checksum = registered
    out = dict(path=path, version_id=docs["version_id"], revision=docs["revision"], url=docs["url"], revision_id=docs["id"],
               label=docs["label"], summary=docs["summary"], current=docs["current"],
               manuscript_sha256=checksum)
    if not preview:
        return out
    try:
        data = _read(root, path, "paper/drafts")
    except (OSError, ValueError):
        data = b""
    try:
        if hashlib.sha256(data).hexdigest() != checksum:
            data = _local_git_blob(root, docs["revision"], path)
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("文本与冻结摘要不符")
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


class InvalidReaderQuery(ValueError):
    pass


class StaleEvidenceRevision(ValueError):
    """A reader requested evidence from a different frozen manuscript."""


def _reader_anchors(experiment, revision_ids):
    raw = experiment.get("anchors", [])
    if not isinstance(raw, list) or len(raw) > max(8, len(revision_ids) * 8):
        raise ValueError("稿件证据定位信息无效")
    out = []
    per_snapshot = {}
    for anchor in raw:
        anchor = _obj(anchor)
        rev, heading, quote = anchor.get("revision_id"), anchor.get("heading"), anchor.get("quote")
        if (not _exact(ID, rev) or rev not in revision_ids
                or not isinstance(heading, str) or not 0 < len(heading) <= 200
                or (quote is not None and (not isinstance(quote, str) or not 0 < len(quote) <= 300))):
            raise ValueError("稿件证据定位信息无效")
        per_snapshot[rev] = per_snapshot.get(rev, 0) + 1
        if per_snapshot[rev] > 8:
            raise ValueError("单次修订的证据定位过多")
        out.append(dict(revision_id=rev, heading=heading, **({"quote": quote} if quote else {})))
    return out


def _resolved_evidence(values, lookup, read_receipt):
    result = []
    for e in values:
        kind = e.get("type")
        if kind == "evaluation":
            fact, _ = _evaluation(e, lookup)
        elif kind == "paired_comparison":
            fact = _comparison(e, lookup)
        elif kind == "diagnostic_receipt":
            try:
                fact = _diagnostic(e, read_receipt)
            except (ValueError, OSError, KeyError, TypeError):
                fact = dict(verification="unavailable", receipt_id=e.get("receipt_id"))
        else:
            raise ValueError("未知证据类型")
        result.append(dict(fact, type=kind, label=e.get("label")))
    return result


def traceability(root: Path, lookup, read_receipt, *, draft_id=None, revision_id=None,
                 view=None, selected_paper=None, selected_claim=None,
                 compare_from=None, compare_to=None, compare_offset=None, evidence_commit=None):
    if (view not in (None, "reader", "evidence", "compare")
            or (draft_id is not None and not _exact(ID, draft_id))
            or (revision_id is not None
                and ((draft_id is None and view != "evidence") or not _exact(ID, revision_id)))
            or (draft_id is not None and view is not None)
            or (view in ("evidence", "compare") and not _exact(ID, selected_paper))
            or (view not in ("evidence", "compare") and selected_paper is not None)
            or (view == "evidence" and not _exact(ID, selected_claim))
            or (view == "evidence" and not (_exact(ID, revision_id)
                                          and _exact(r"[0-9a-f]{40}", evidence_commit)))
            or (view != "evidence" and evidence_commit is not None)
            or (view != "evidence" and selected_claim is not None)
            or (view == "compare" and not (_exact(ID, compare_from) and _exact(ID, compare_to)
                                          and compare_from != compare_to))
            or (compare_offset is not None and not _exact(r"[0-9]{1,4}", compare_offset))
            or (view != "compare" and any(value is not None
                                          for value in (compare_from, compare_to, compare_offset)))):
        raise InvalidReaderQuery("论文读取参数无效")
    raw = _obj(json.loads(_read(root, "paper/traceability/manifest.json", "paper/traceability")))
    papers = raw.get("papers")
    if raw.get("schema") != SCHEMA or not isinstance(papers, list) or not 0 <= len(papers) <= 8:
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
        if ((draft_id is not None and paper_id != draft_id)
                or (view in ("evidence", "compare") and paper_id != selected_paper)):
            continue
        path, revisions = _revisions(paper)
        if view == "evidence":
            current = revisions[0][0]
            if (revision_id, evidence_commit) != (current["id"], current["revision"]):
                raise StaleEvidenceRevision("稿件版本已变更，请刷新后再查看证据。")
        if view == "compare":
            from workbench.paper_compare import compare_markdown

            registered = {rec[0]["id"]: rec for rec in revisions}
            if compare_from not in registered or compare_to not in registered:
                raise UnknownDraft("compare")
            old = _draft(root, path, registered[compare_from], True)
            new = _draft(root, path, registered[compare_to], True)
            left, right = old.pop("text", None), new.pop("text", None)
            both = left is not None and right is not None
            offset = int(compare_offset or 0)
            data = (compare_markdown(left, right, offset) if both else
                    dict(summary=dict(added=0, removed=0, changed=0, ambiguous=0, omitted=0,
                                      row_count=0, source_truncated=False),
                         sections=[], rows=[], offset=offset, next_offset=None))
            return dict(schema=SCHEMA, comparison={"state": "ready" if both else "snapshot_unavailable",
                                                     "from": old, "to": new, **data})
        if draft_id is not None:
            registered = (revisions[0] if revision_id is None else
                          next((entry for entry in revisions if entry[0]["id"] == revision_id), None))
            if registered is None:
                raise UnknownDraft(revision_id)
            return dict(schema=SCHEMA, manuscript=_draft(root, path, registered, True))
        doc = _draft(root, path, revisions[0], False)
        rev_ids = {meta["id"] for meta, _ in revisions}
        experiments = paper.get("experiments")
        if not isinstance(experiments, list) or len(experiments) > 30:
            raise ValueError("论文实验清单无效")
        items, claims = [], set()
        for record in experiments:
            fields = ("paper_experiment_id", "claim_id", "question", "scientific_status",
                      "review_status", "limits", "next")
            item = {k: record[k] for k in fields}
            claim = item["claim_id"]
            if not (_exact(ID, item["paper_experiment_id"]) and _exact(ID, claim)) or claim in claims:
                raise ValueError("论点身份无效或重复")
            claims.add(claim)
            if view == "evidence" and claim != selected_claim:
                continue
            values = record.get("evidence", [])
            if not isinstance(values, list) or len(values) > 12:
                raise ValueError("论文证据格式无效")
            item["anchors"] = _reader_anchors(record, rev_ids)
            item["evidence_count"] = len(values)
            item["evidence"] = [] if view == "reader" else _resolved_evidence(values, exact_lookup, read_receipt)
            if view == "evidence":
                return dict(schema=SCHEMA, experiment=item, paper_revision={
                    "revision_id": revision_id, "commit": evidence_commit,
                })
            items.append(item)
        out.append(dict(paper_id=paper_id, title=paper["title"], manuscript=doc, experiments=items,
                        revisions=[meta for meta, _ in revisions]))
    if draft_id is not None or view in ("evidence", "compare"):
        raise UnknownDraft(draft_id or selected_claim or selected_paper)
    return dict(schema=SCHEMA, papers=out)
