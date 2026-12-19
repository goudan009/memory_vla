"""Storage watermark alerts and archive recommendations for workbench hosts."""

from __future__ import annotations

from typing import Any

WARNING_PERCENT = 80.0
CRITICAL_PERCENT = 90.0


def classify_disk_level(
    percent: float | int | None,
    *,
    warning_percent: float = WARNING_PERCENT,
    critical_percent: float = CRITICAL_PERCENT,
) -> str:
    """Classify disk usage percentage into ok, warning, critical, or unknown."""
    if percent is None:
        return "unknown"
    try:
        value = float(percent)
    except (TypeError, ValueError):
        return "unknown"
    if value >= critical_percent:
        return "critical"
    if value >= warning_percent:
        return "warning"
    return "ok"


def _format_gb(num_bytes: float | int | None) -> str | None:
    if num_bytes is None:
        return None
    try:
        return f"{float(num_bytes) / (1024 ** 3):.1f} GB"
    except (TypeError, ValueError):
        return None


def summarize_storage_alerts(
    hosts: list[dict[str, Any]] | None,
    *,
    warning_percent: float = WARNING_PERCENT,
    critical_percent: float = CRITICAL_PERCENT,
) -> dict[str, Any]:
    """Evaluate disk usage across hosts and return actionable alert items.

    When A100 `/nvme3` reaches warning/critical while `/nvme2` has more free
    headroom, emits an explicit archive recommendation without mutating disk.
    """
    alerts: list[dict[str, Any]] = []
    highest = "ok"
    severity_rank = {"ok": 0, "unknown": 0, "warning": 1, "critical": 2}

    for host_entry in hosts or []:
        if not isinstance(host_entry, dict):
            continue
        host = str(host_entry.get("host") or "unknown")
        disks = [d for d in (host_entry.get("disks") or []) if isinstance(d, dict)]
        by_mount = {str(d.get("mount") or ""): d for d in disks}

        for disk in disks:
            mount = str(disk.get("mount") or "")
            percent = disk.get("percent")
            level = classify_disk_level(
                percent,
                warning_percent=warning_percent,
                critical_percent=critical_percent,
            )
            if severity_rank.get(level, 0) > severity_rank.get(highest, 0):
                highest = level
            if level not in ("warning", "critical"):
                continue

            free_text = _format_gb(disk.get("free"))
            recommendation = None
            if host.upper() == "A100" and mount == "/nvme3":
                nvme2 = by_mount.get("/nvme2")
                if nvme2 is not None:
                    nvme2_free = _format_gb(nvme2.get("free"))
                    nvme2_pct = nvme2.get("percent")
                    nvme2_level = classify_disk_level(
                        nvme2_pct,
                        warning_percent=warning_percent,
                        critical_percent=critical_percent,
                    )
                    if nvme2_level == "ok":
                        recommendation = (
                            f"建议将旧 checkpoint 或历史录像归档到 /nvme2"
                            f"（当前空余约 {nvme2_free or '充足'}）。"
                        )
            if recommendation is None:
                recommendation = "建议清理已停止的临时产物或归档冷数据。"

            alerts.append(
                {
                    "host": host,
                    "mount": mount,
                    "percent": float(percent),
                    "free_bytes": disk.get("free"),
                    "free_display": free_text,
                    "usage_level": level,
                    "recommendation": recommendation,
                }
            )

    return {
        "highest_level": highest,
        "alert_count": len(alerts),
        "warning_threshold": warning_percent,
        "critical_threshold": critical_percent,
        "alerts": alerts,
    }
