import json
from pathlib import Path

import pytest

from benchmarks.b1k2026.training.migration import migrate, preview, scan, split_append_run


def _fixture(tmp_path):
    root = tmp_path / "Output/B1k2026/v0/v00"
    parent = root / "train007"
    child = parent / "continuations/append001"
    parent.mkdir(parents=True)
    (parent / "job.json").write_text(json.dumps({
        "run_id": "b1k2026__v0__v00__train007", "workbench_job_id": "b1k2026__v0__v00__train007",
        "output": str(parent), "artifact_path": "Output/B1k2026/v0/v00/train007",
        "optimizer_steps": 6000,
    }))
    child.mkdir(parents=True)
    (child / "job.json").write_text(json.dumps({
        "run_id": "b1k2026__v0__v00__train007",
        "workbench_job_id": "b1k2026__v0__v00__train007__append001",
        "output": str(child), "optimizer_steps": 8000,
    }))
    (child / "status.json").write_text(json.dumps({"state": "complete"}))
    checkpoint = child / "step008000/checkpoint"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    (checkpoint / "native").symlink_to(checkpoint)
    (child / "step008000/eval/task040/eval001").mkdir(parents=True)
    (child / "step008000/eval/task040/eval001/evaluation.json").write_text(json.dumps({
        "checkpoint": str(checkpoint), "run_id": "b1k2026__v0__v00__train007__append001"
    }))
    return root, parent, child


def test_split_and_scan_capture_canonical_target(tmp_path):
    root, parent, child = _fixture(tmp_path)
    assert split_append_run("b1k2026__v0__v00__train007__append001") == (
        "b1k2026__v0__v00__train007", "append001")
    record = scan(root)[0]
    assert record["base_run"].endswith("train007")
    assert record["target"] == str(parent)
    assert record["steps"][0]["step"] == 8000


def test_preview_is_read_only_and_migrate_merges_without_overwrite(tmp_path):
    root, parent, child = _fixture(tmp_path)
    before = (child / "step008000/checkpoint/model.safetensors").read_bytes()
    plan = preview(root, run="b1k2026__v0__v00__train007__append001")
    assert plan["state"] == "preview"
    assert child.exists()
    result = migrate(root, run="b1k2026__v0__v00__train007__append001",
                     expected_migration_digest=plan["expected_migration_digest"], confirm=True)
    assert result["state"] == "migrated"
    assert (parent / "step008000/checkpoint/model.safetensors").read_bytes() == before
    evaluation = parent / "step008000/eval/task040/eval001/evaluation.json"
    assert evaluation.is_file()
    assert json.loads(evaluation.read_text())["checkpoint"].startswith(str(parent))
    assert json.loads(evaluation.read_text())["run_id"] == "b1k2026__v0__v00__train007"
    assert not child.exists()
    assert (parent / "migration_archive/append001/job.json").is_file()
    assert (parent / "additional_events.jsonl").is_file()
    job = json.loads((parent / "job.json").read_text())
    assert job["workbench_job_id"] == "b1k2026__v0__v00__train007"
    assert job["optimizer_steps"] == 8000


def test_preview_rejects_active_or_conflicting_records(tmp_path):
    root, parent, child = _fixture(tmp_path)
    (child / "status.json").write_text(json.dumps({"state": "running"}))
    with pytest.raises(ValueError, match="暂缓迁移"):
        preview(root)
    (child / "status.json").write_text(json.dumps({"state": "complete"}))
    (parent / "step008000/checkpoint").mkdir(parents=True)
    (parent / "step008000/checkpoint/model.safetensors").write_bytes(b"different")
    with pytest.raises(ValueError, match="冲突"):
        preview(root)


def test_evaluation_record_normalizes_paths_but_keeps_legacy_audit(tmp_path):
    from workbench.api.server import _normalize_migrated_evaluation

    canonical = tmp_path / "Output/B1k2026/v0/v00/train007/step012000/eval/task040/eval001"
    canonical.mkdir(parents=True)
    legacy = str(canonical).replace("/step012000", "/continuations/append001/step012000")
    checkpoint = legacy.replace("/eval/task040/eval001", "/checkpoint")
    row = {
        "output": legacy,
        "command": "--checkpoint " + checkpoint,
        "policy_identity": {
            "checkpoint": {"path": checkpoint},
            "training_identity": {
                "artifact_path": "Output/B1k2026/v0/v00/train007/continuations/append001"
            },
        },
    }
    normalized = _normalize_migrated_evaluation(row)
    assert normalized["output"] == str(canonical)
    assert "continuations/append001" not in normalized["command"]
    assert normalized["policy_identity"]["checkpoint"]["path"].endswith(
        "train007/step012000/checkpoint")
    assert normalized["legacy_output"] == legacy
    assert normalized["migration_reference"]["preserved"] is True
