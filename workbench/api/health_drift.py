"""Pure helpers for MCP version drift summaries and evaluation UI denoising."""

from __future__ import annotations

import re
from typing import Any

_AUTO_NOTE_RE = re.compile(r"^(auto-[0-9a-fA-F]{8,})(?:\s*[|;,]\s*(.*)|\s+(.*))?$")


def summarize_mcp_version_drift(health: dict[str, Any] | None) -> dict[str, Any]:
    """Summarize whether the running MCP process lags behind repository HEAD."""
    data = health if isinstance(health, dict) else {}
    git_head = str(data.get("git_head") or "").strip() or None
    loaded_head = str(data.get("mcp_loaded_head") or "").strip() or None
    changed_modules = [
        str(m) for m in (data.get("changed_mcp_modules") or []) if str(m).strip()
    ]
    source_changed = bool(data.get("mcp_source_changed"))

    if not git_head or not loaded_head:
        return {
            "status": "unknown",
            "drifted": False,
            "source_changed": source_changed,
            "changed_mcp_modules": changed_modules,
            "git_head_short": git_head[:8] if git_head else None,
            "loaded_head_short": loaded_head[:8] if loaded_head else None,
            "summary": "暂无法确认仓库 HEAD 与 MCP 运行版本是否一致。",
        }

    drifted = git_head != loaded_head
    git_short = git_head[:8]
    loaded_short = loaded_head[:8]

    if not drifted:
        return {
            "status": "synced",
            "drifted": False,
            "source_changed": False,
            "changed_mcp_modules": [],
            "git_head_short": git_short,
            "loaded_head_short": loaded_short,
            "summary": f"MCP 运行版本与仓库 HEAD 一致（{git_short}）。",
        }

    if source_changed or changed_modules:
        mod_text = "、".join(changed_modules[:5]) if changed_modules else "MCP 模块"
        summary = (
            f"MCP 运行版本（{loaded_short}）落后于仓库 HEAD（{git_short}），"
            f"且涉及变更：{mod_text}；建议在空闲时按保护流程重启。"
        )
        status = "restart_recommended"
    else:
        summary = (
            f"MCP 运行版本（{loaded_short}）与仓库 HEAD（{git_short}）不同，"
            "但未检测到 MCP 源码变更，无需立即重启。"
        )
        status = "head_behind_no_mcp_change"

    return {
        "status": status,
        "drifted": True,
        "source_changed": source_changed,
        "changed_mcp_modules": changed_modules,
        "git_head_short": git_short,
        "loaded_head_short": loaded_short,
        "summary": summary,
    }


def split_auto_queue_note(raw_notes: str | None) -> dict[str, str | None]:
    """Separate auto-evaluation queue tracking IDs from human-written notes."""
    text = str(raw_notes or "").strip()
    if not text:
        return {"queue_trace_id": None, "human_notes": None}
    match = _AUTO_NOTE_RE.match(text)
    if not match:
        return {"queue_trace_id": None, "human_notes": text}
    trace_id = match.group(1)
    remainder = (match.group(2) or match.group(3) or "").strip() or None
    return {"queue_trace_id": trace_id, "human_notes": remainder}


def partition_evaluation_records(
    records: list[dict[str, Any]] | None,
) -> dict[str, list[dict[str, Any]]]:
    """Partition evaluations into primary valid items and collapsed no-result items."""
    primary: list[dict[str, Any]] = []
    no_valid_result: list[dict[str, Any]] = []

    for item in records or []:
        if not isinstance(item, dict):
            continue
        category = str(item.get("evaluation_category") or "")
        notes_info = split_auto_queue_note(item.get("notes"))
        enriched = {
            **item,
            "queue_trace_id": notes_info["queue_trace_id"],
            "human_notes": notes_info["human_notes"],
        }
        if category == "no_valid_result":
            no_valid_result.append(enriched)
        else:
            primary.append(enriched)

    return {
        "primary": primary,
        "no_valid_result": no_valid_result,
    }


def partition_inference_records(
    records: list[dict[str, Any]] | None,
) -> dict[str, list[dict[str, Any]]]:
    """Keep active/non-temporary inference jobs visible and fold stopped temporary ones."""
    visible: list[dict[str, Any]] = []
    folded_stopped_temp: list[dict[str, Any]] = []

    for item in records or []:
        if not isinstance(item, dict):
            continue
        is_active = bool(item.get("active"))
        state = str(item.get("state") or "").lower()
        lifecycle = str(item.get("lifecycle") or "").lower()
        if not is_active and state == "stopped" and lifecycle == "temporary":
            folded_stopped_temp.append(item)
        else:
            visible.append(item)

    return {
        "visible": visible,
        "folded_stopped_temp": folded_stopped_temp,
    }
