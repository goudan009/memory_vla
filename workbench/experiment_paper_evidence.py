"""Read-only experiment-to-manuscript references for exact native results."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlencode

from workbench.experiments.evaluation_ledger import STAGES, describe
from workbench.paper_traceability import (
    ID, SCHEMA, SHA, _evaluation, _exact, _obj, _read, _reader_anchors, _revisions,
)

EVIDENCE_SCHEMA = "workbench-paper-evidence-link-v1"


class InvalidEvaluationEvidenceQuery(ValueError):
    pass


def _envelope(state, message, *, reference=None, links=()):
    return dict(schema=EVIDENCE_SCHEMA, state=state, message=message,
                reference=reference, links=list(links))


def _identity(row):
    policy = _obj(row.get("policy_identity"))
    training = _obj(policy.get("training_identity"))
    run_id = training.get("run_id")
    if training.get("complete") is False or training.get("benchmark") not in (None, "b1k2026"):
        return None
    observed = [row.get("checkpoint_sha256"), policy.get("checkpoint_sha256"),
                training.get("checkpoint_sha256")]
    others = row.get("policy_identities")
    if others is not None:
        if not isinstance(others, list) or any(not isinstance(item, dict) for item in others):
            return None
        observed += [item.get("checkpoint_sha256") for item in others]
    shas = [value for value in observed if value is not None and value != ""]
    if (not _exact(ID, run_id) or not shas or any(not _exact(SHA, sha) for sha in shas)
            or len(set(shas)) != 1):
        return None
    return run_id, shas[0]


def _entries(experiment):
    evidence = experiment.get("evidence", [])
    if not isinstance(evidence, list) or len(evidence) > 12:
        raise ValueError("论文证据格式无效")
    for value in evidence:
        entry = _obj(value)
        kind = entry.get("type")
        if kind == "evaluation":
            yield entry
        elif kind == "paired_comparison":
            yield _obj(entry.get("a"))
            yield _obj(entry.get("b"))
        elif kind != "diagnostic_receipt":
            raise ValueError("未知证据类型")


def _links(root, eval_id, row):
    # Read only the bounded manifest, not all manuscripts or other evaluations.
    raw = _obj(json.loads(_read(root, "paper/traceability/manifest.json", "paper/traceability")))
    papers = raw.get("papers")
    if raw.get("schema") != SCHEMA or not isinstance(papers, list) or not 0 <= len(papers) <= 8:
        raise ValueError("论文登记清单格式无效")
    links, paper_ids = [], set()
    registry_conflict = False
    for paper in papers:
        paper = _obj(paper)
        paper_id, title = paper.get("paper_id"), paper.get("title")
        if (not _exact(ID, paper_id) or paper_id in paper_ids
                or not isinstance(title, str) or not 0 < len(title) <= 200):
            raise ValueError("论文身份无效或重复")
        paper_ids.add(paper_id)
        _, revisions = _revisions(paper)
        current, _ = revisions[0]
        experiments = paper.get("experiments")
        if not isinstance(experiments, list) or len(experiments) > 30:
            raise ValueError("论文实验清单无效")
        claim_ids = set()
        for item in experiments:
            item = _obj(item)
            claim_id, question = item.get("claim_id"), item.get("question")
            if (not _exact(ID, claim_id) or claim_id in claim_ids
                    or not isinstance(question, str) or not 0 < len(question) <= 500):
                raise ValueError("论文论点身份无效或重复")
            claim_ids.add(claim_id)
            matching = [entry for entry in _entries(item) if entry.get("eval_id") == eval_id]
            if not matching:
                continue
            # A paired manifest entry can match either side, without saying that
            # this new page verified the pair itself or endorsed the conclusion.
            if any(_evaluation(entry, lambda _exact_id: row)[0]["verification"] != "observed"
                   for entry in matching):
                registry_conflict = True
                continue
            current_anchors = [x for x in _reader_anchors(item, {r[0]["id"] for r in revisions})
                               if x["revision_id"] == current["id"]]
            # The manifest stores the evidence list at claim level. Backlinks
            # only mean current registration, never evidence in an old revision.
            query = urlencode({"section": "paper", "paper": paper_id, "revision": current["id"]})
            url = "/workbench?" + query
            if len(current_anchors) == 1:
                url += "#paper-claim-" + claim_id
            links.append(dict(paper_id=paper_id, title=title, revision_id=current["id"],
                              revision_label=current["label"], claim_id=claim_id, question=question,
                              url=url))
    return links, registry_conflict


def _unique_terminal_units(row):
    """Reject incomplete scans and require proof of unique terminal identities."""
    if row.get("paper_terminal_records_complete") is not True or row.get("detail_error"):
        return False
    stage_protocol = row.get("stage_protocol")
    if stage_protocol == "diagnostic-stage-v1":
        records = row.get("stage_metric_records")
        summary = _obj(row.get("stage_summary"))
        totals = summary.get("units")
        if (not isinstance(records, list) or not isinstance(totals, list) or
                summary.get("planned_units") != row.get("requested_episodes") or
                any(type(_obj(unit).get(key)) is not int or unit[key] < 0
                    for unit in totals for key in ("valid", "success"))):
            return False
        ids = [_obj(record).get("unit_id") for record in records]
        if any(not isinstance(unit, str) or not 0 < len(unit) <= 512 for unit in ids):
            return False
        valid = [unit for unit in records if unit.get("valid") is True]
        sequences = [unit.get("sequence_success") for unit in valid]
        if any(type(result) is not bool for result in sequences):
            return False
        if (sum(unit["valid"] for unit in totals) != len(valid)
                or sum(unit["success"] for unit in totals) != sum(sequences)):
            return False
    elif stage_protocol is None:
        records = row.get("native_metrics")
        if not isinstance(records, list):
            return False
        ids = [(_obj(record).get("instance_id"), _obj(record).get("rollout_id")) for record in records]
        if any(type(field) is not int or field < 0 for unit in ids for field in unit):
            return False
    else:
        return False
    return bool(ids) and len(ids) == len(set(ids)) == row.get("requested_episodes")


def _reference(row, eval_id, run_id, sha, measurement):
    stage_plan = _obj(row.get("stage_plan"))
    if row.get("stage_protocol") == "diagnostic-stage-v1":
        stage_ids = _obj(stage_plan.get("selection")).get("stage_ids") or []
        labels = [STAGES.get(stage_id) for stage_id in stage_ids if isinstance(stage_id, str)]
        descriptor = "阶段评估" + (" · " + "、".join(labels) if labels and all(labels) else "")
        condition = stage_plan.get("door_condition")
        if condition in ("open", "closed"):
            descriptor += " · 门" + ("打开" if condition == "open" else "关闭") + "干预"
    elif row.get("paper_evaluation_scope") == "full":
        descriptor = "完整任务评估"
    else:
        descriptor = "评估（范围待核验）"
    raw_task = row.get("task_id")
    task = str(raw_task) if type(raw_task) is int or _exact(ID, raw_task) else None
    if task:
        descriptor = "任务 " + task + " · " + descriptor
    cap = stage_plan.get("stage_budget_steps") if row.get("stage_protocol") == "diagnostic-stage-v1" else row.get("evaluation_budget_steps")
    if type(cap) is not int or cap <= 0:
        cap = None
        if row.get("stage_protocol") is None:
            caps = [_obj(row.get("evaluation_protocol")).get("max_steps")
                    for row in row["native_metrics"]]
            if caps and all(type(value) is int and value > 0 for value in caps) and len(set(caps)) == 1:
                cap = caps[0]
    success, count, total = [measurement[k] for k in ("successes", "effective_n", "planned_n")]
    label = f"{descriptor}：{success}/{count} 成功（有效 {count} / 计划 {total} 回合）"
    url = "/workbench?" + urlencode({"benchmark": "b1k2026", "node": json.dumps(
        ["eval", "b1k2026", eval_id], separators=(",", ":"))})
    markdown = "\n".join((
        f"- {label}；引用中的步数上限：{str(cap) if cap else '未核实'}。",
        f"- 评估 ID：`{eval_id}`；训练 ID：`{run_id}`",
        f"- 权重 SHA-256：`{sha}`",
        f"- [打开工作台原始评估]({url})",
        "- 这是单条评估的事实记录；不替代配对核验，也不自动确认论文结论。",
    )) + "\n"
    return dict(evaluation_id=eval_id, run_id=run_id, checkpoint_sha256=sha,
                measurement=measurement, label=label, budget_steps=cap, markdown=markdown, url=url)


def experiment_paper_evidence(root: Path, evaluation_id, lookup):
    if not _exact(ID, evaluation_id):
        raise InvalidEvaluationEvidenceQuery("须使用准确的原生评估 ID")
    row = _obj(lookup(evaluation_id))
    if not row:
        return _envelope("unavailable", "找不到这条原生评估，不能生成论文引用。")
    if row.get("id") != evaluation_id:
        return _envelope("ineligible", "评估身份不一致，不能生成论文引用。")
    if (row.get("engineering_smoke") is True or row.get("engineering_only") is True
            or row.get("research_denominator_eligible") is False):
        return _envelope("ineligible", "这是工程检查，不作为科研证据。")
    if row.get("state") not in ("complete", "completed"):
        return _envelope("ineligible", "这条评估没有已完成的科研结果，不生成引用。")
    identity = _identity(row)
    if identity is None:
        return _envelope("ineligible", "未核实训练与权重身份，不生成引用。")
    run_id, sha = identity
    fact, _ = _evaluation(dict(eval_id=evaluation_id, run_id=run_id, checkpoint_sha256=sha),
                          lambda _exact_id: row)
    if fact["verification"] != "observed":
        return _envelope("ineligible", "没有可核实的有效回合，不是成功率 0%。")
    measurement = fact["measurement"]
    if not _unique_terminal_units(row):
        return _envelope("ineligible", "未能核实唯一且完整的原生回合记录，不生成论文引用。")
    if measurement["effective_n"] != measurement["planned_n"]:
        return _envelope("ineligible", "有效回合未达到这批计划数量；可在实验页查看部分结果，不生成论文引用。")
    links, conflict = _links(root, evaluation_id, row)
    if conflict:
        return _envelope("registry_conflict", "这条评估与论文登记的身份或结果不一致，请先核对原始记录。",
                         links=links)
    if (row.get("evaluation_category") == "archived" or row.get("evaluation_archive_reason")
            or describe(row)["evaluation_category"] == "archived"):
        return _envelope("archived", "这是历史口径的归档评估，只保留已登记的去向，不生成新引用。",
                         links=links)
    reference = _reference(row, evaluation_id, run_id, sha, measurement)
    if links:
        return _envelope("paper_linked", "这条评估已登记为下列论点的依据；登记不等于结论成立。",
                         reference=reference, links=links)
    return _envelope("reference_ready", "尚未登记到论文；可复制或下载引用，不会自动关联。",
                     reference=reference)
