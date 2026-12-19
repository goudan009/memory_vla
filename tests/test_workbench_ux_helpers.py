"""Unit tests for storage watermark alerts, MCP drift summaries, and UI denoising."""

from __future__ import annotations

from workbench.api.health_drift import (
    partition_evaluation_records,
    partition_inference_records,
    split_auto_queue_note,
    summarize_mcp_version_drift,
)
from workbench.resources.storage_alerts import (
    classify_disk_level,
    summarize_storage_alerts,
)


def test_classify_disk_level_thresholds() -> None:
    assert classify_disk_level(None) == "unknown"
    assert classify_disk_level("bad") == "unknown"
    assert classify_disk_level(55.7) == "ok"
    assert classify_disk_level(80.0) == "warning"
    assert classify_disk_level(83.4) == "warning"
    assert classify_disk_level(90.0) == "critical"
    assert classify_disk_level(95.2) == "critical"


def test_summarize_storage_alerts_a100_archive_hint() -> None:
    hosts = [
        {
            "host": "4090",
            "disks": [
                {"mount": "/nvme3", "percent": 55.7, "free": 1582019473408},
            ],
        },
        {
            "host": "A100",
            "disks": [
                {"mount": "/nvme3", "percent": 83.4, "free": 435567239168},
                {"mount": "/nvme2", "percent": 47.6, "free": 1789168820224},
            ],
        },
    ]
    result = summarize_storage_alerts(hosts)
    assert result["highest_level"] == "warning"
    assert result["alert_count"] == 1
    alert = result["alerts"][0]
    assert alert["host"] == "A100"
    assert alert["mount"] == "/nvme3"
    assert alert["usage_level"] == "warning"
    assert "/nvme2" in alert["recommendation"]


def test_summarize_mcp_version_drift_states() -> None:
    synced = summarize_mcp_version_drift(
        {
            "git_head": "c19648e1bd702a2f71ec319138e2d80bd5b1e43b",
            "mcp_loaded_head": "c19648e1bd702a2f71ec319138e2d80bd5b1e43b",
            "mcp_source_changed": False,
        }
    )
    assert synced["status"] == "synced"
    assert synced["drifted"] is False

    behind_no_change = summarize_mcp_version_drift(
        {
            "git_head": "c19648e1bd702a2f71ec319138e2d80bd5b1e43b",
            "mcp_loaded_head": "22572a723b504902333c4f4631da3318592473c8",
            "mcp_source_changed": False,
            "changed_mcp_modules": [],
        }
    )
    assert behind_no_change["status"] == "head_behind_no_mcp_change"
    assert behind_no_change["drifted"] is True

    behind_changed = summarize_mcp_version_drift(
        {
            "git_head": "c19648e1bd702a2f71ec319138e2d80bd5b1e43b",
            "mcp_loaded_head": "22572a723b504902333c4f4631da3318592473c8",
            "mcp_source_changed": True,
            "changed_mcp_modules": ["workbench/mcp/server.py"],
        }
    )
    assert behind_changed["status"] == "restart_recommended"
    assert "workbench/mcp/server.py" in behind_changed["summary"]


def test_split_auto_queue_note() -> None:
    only_auto = split_auto_queue_note("auto-97ab5b95002cebde5d67a990744892b4")
    assert only_auto["queue_trace_id"] == "auto-97ab5b95002cebde5d67a990744892b4"
    assert only_auto["human_notes"] is None

    mixed = split_auto_queue_note("auto-97ab5b95 | 关门补测")
    assert mixed["queue_trace_id"] == "auto-97ab5b95"
    assert mixed["human_notes"] == "关门补测"

    human = split_auto_queue_note("手动复核种子 42")
    assert human["queue_trace_id"] is None
    assert human["human_notes"] == "手动复核种子 42"


def test_partition_evaluations_and_inference() -> None:
    evals = [
        {
            "id": "c247732528c6",
            "evaluation_category": "complete",
            "notes": "auto-13c7b75f8a0a38c07b601fa89b737fcc",
        },
        {
            "id": "c9b8a385e076",
            "evaluation_category": "no_valid_result",
            "notes": "auto-b991fa154a8e45aea6b4a585070d59db",
        },
    ]
    part_eval = partition_evaluation_records(evals)
    assert len(part_eval["primary"]) == 1
    assert part_eval["primary"][0]["queue_trace_id"] == "auto-13c7b75f8a0a38c07b601fa89b737fcc"
    assert part_eval["primary"][0]["human_notes"] is None
    assert len(part_eval["no_valid_result"]) == 1

    infs = [
        {"id": "1", "active": True, "state": "ready", "lifecycle": "temporary"},
        {"id": "2", "active": False, "state": "stopped", "lifecycle": "temporary"},
    ]
    part_inf = partition_inference_records(infs)
    assert len(part_inf["visible"]) == 1
    assert len(part_inf["folded_stopped_temp"]) == 1
