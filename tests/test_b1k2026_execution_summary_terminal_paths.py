import json
import hashlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation/scripts"))
from groot_web_launch import LaunchManager


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _file_identity(path):
    stat = path.stat()
    return (hashlib.sha256(path.read_bytes()).hexdigest(), stat.st_ino, stat.st_mtime_ns)


def _registered_job(output, job_id, poll):
    plan = {"job_id": job_id, "kind": "b1k2026_websocket", "version": "V_0_2",
            "output": str(output), "task_id": "make_microwave_popcorn", "rollouts": 10,
            "policy_port": 5511, "checkpoint_sha256": "c" * 64, "request": {}}
    _write_json(output / "job.json", plan)
    return {"id": job_id, "plan": plan,
            "process": SimpleNamespace(pid=123, poll=poll), "gpus": {0},
            "started_at": "2026-12-30 00:00:00"}


def _manager(tmp_path, job):
    manager = LaunchManager.__new__(LaunchManager)
    manager.root = tmp_path
    manager.evaluation = tmp_path / "evaluation"
    manager.evaluation.mkdir(exist_ok=True)
    manager.lock = threading.RLock()
    manager.jobs = [job]
    manager._policy_port = lambda _: 5511
    return manager


def _server_and_applied(connection, ticks=2):
    server, applied = [], []
    for tick in range(1, ticks + 1):
        before = [0.0] * 23
        after = before.copy()
        if tick == ticks:
            before[20] = 1.1
            after[20] = 1.0471980224354958
        server.append({"tick": tick, "connection_id": connection,
                       "a_vla": before, "a_final": after,
                       "source": {"torso": "MODEL", "left_arm": "MODEL",
                                  "right_arm": "MODEL"}})
        applied.append({"event": "action_mux_applied", "tick": tick,
                        "control_tick": tick, "connection_id": connection,
                        "applied_action": after})
    return server, applied


def test_catalog_terminal_transition_publishes_summary_without_detail_request(tmp_path):
    output = tmp_path / "Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval040"
    output.mkdir(parents=True)
    plan = {"job_id": "terminal-catalog-job", "kind": "b1k2026_websocket",
            "version": "V_0_2", "output": str(output), "task_id": "make_microwave_popcorn",
            "rollouts": 1, "policy_port": 5511, "request": {}}
    _write_json(output / "job.json", plan)
    _write_json(output / "evaluation.json", {
        "schema": "b1k2026-evaluation-v1", "workbench_job_id": plan["job_id"],
        "state": "starting", "task_id": 40, "checkpoint_sha256": "c" * 64,
        "native_episode_keys": [], "metrics": [], "artifacts": []})
    native_key = "json/task_301_0.json"
    _write_json(output / native_key, {"instance_id": 301, "rollout_id": 0,
                                     "steps": 2, "success": True})
    server, applied = _server_and_applied("catalog-connection")
    _write_jsonl(output / "action_mux_server/301_r0.jsonl", server)
    _write_jsonl(output / "action_mux_applied/301_r0.jsonl", applied)
    job = {"id": plan["job_id"], "plan": plan,
           "process": SimpleNamespace(pid=123, poll=lambda: 0), "gpus": {0},
           "started_at": "2026-12-30 00:00:00"}
    manager = LaunchManager.__new__(LaunchManager)
    manager.root = tmp_path
    manager.lock = threading.RLock()
    manager.jobs = [job]
    manager._policy_port = lambda _: 5511

    row = manager.snapshot_native(catalog=True)[0]

    archived = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    assert archived["state"] == "complete"
    assert archived["execution_summary"]["coverage"] == {
        "listed_episodes": 1, "complete_episodes": 1}
    assert archived["execution_summary"]["episodes"][0]["summary"]["position"]["changed_ticks"] == 1
    assert row["execution_summary"] == archived["execution_summary"]


def test_catalog_does_not_rescan_or_rewrite_legacy_terminal_archive(tmp_path):
    output = tmp_path / "Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval039"
    output.mkdir(parents=True)
    plan = {"job_id": "legacy-terminal-job", "kind": "b1k2026_websocket",
            "version": "V_0_2", "output": str(output), "task_id": "make_microwave_popcorn",
            "rollouts": 1, "policy_port": 5511, "request": {}}
    _write_json(output / "job.json", plan)
    record_path = output / "evaluation.json"
    _write_json(record_path, {"workbench_job_id": plan["job_id"], "state": "complete",
                              "native_episode_keys": [], "metrics": []})
    before = record_path.stat()
    job = {"id": plan["job_id"], "plan": plan,
           "process": SimpleNamespace(pid=123, poll=lambda: 0), "gpus": {0},
           "started_at": "2026-12-30 00:00:00"}
    manager = LaunchManager.__new__(LaunchManager)
    manager.root = tmp_path
    manager.lock = threading.RLock()
    manager.jobs = [job]
    manager._policy_port = lambda _: 5511

    row = manager.snapshot_native(catalog=True)[0]

    after = record_path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert "execution_summary" not in row
    assert "execution_summary" not in json.loads(record_path.read_text(encoding="utf-8"))


def test_catalog_poll_zero_does_not_replace_bound_failed_terminal_manifest(tmp_path):
    output = tmp_path / "Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval040"
    output.mkdir(parents=True)
    job_id = "failed-but-process-zero"
    metrics = [{"success": False, "q_score": index / 10} for index in range(10)]
    record_path = output / "evaluation.json"
    _write_json(record_path, {"schema": "b1k2026-evaluation-v1", "workbench_job_id": job_id,
        "state": "failed", "task_id": 40, "checkpoint_sha256": "c" * 64,
        "completed_at": "sealed-time", "native_episode_keys": [],
        "metrics": metrics, "execution_summary": {"schema": "old-summary", "coverage": {"complete_episodes": 7}}})
    before = _file_identity(record_path)
    manager = _manager(tmp_path, _registered_job(output, job_id, lambda: 0))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda _: manager.snapshot_native(catalog=True)[0], range(8)))

    assert _file_identity(record_path) == before
    assert json.loads(record_path.read_text(encoding="utf-8"))["metrics"] == metrics
    assert all(row["state"] == "failed" and row.get("archive_state_conflict") == {
        "manifest": "failed", "process": "complete"} for row in rows)


def test_status_read_of_f751_terminal_archive_preserves_metrics_and_file_identity(tmp_path):
    output = tmp_path / "Output/B1k2026/v0/v00/train001/step004000/eval/task040/eval001"
    output.mkdir(parents=True)
    job_id = "f7518606c5f6"
    metrics = [{"instance_id": 301, "rollout_id": index, "success": False,
                "q_score": 0.0, "valid": True} for index in range(10)]
    keys = [f"env01/json/make_microwave_popcorn_301_{index}.json" for index in range(10)]
    record_path = output / "evaluation.json"
    _write_json(record_path, {"schema": "b1k2026-evaluation-v1", "workbench_job_id": job_id,
        "state": "complete", "completed_at": "historical-time", "task_id": 40,
        "checkpoint_sha256": "c" * 64, "native_episode_keys": keys, "metrics": metrics,
        "execution_summary": {"schema": "b1k2026-execution-summary-v1", "status": "complete"}})
    log = tmp_path / "logs/f751.log"
    log.parent.mkdir()
    log.touch()
    job = _registered_job(output, job_id, lambda: 0)
    job.update(log_path=log, command="fixture", process_start=None)
    before = _file_identity(record_path)

    row = _manager(tmp_path, job)._native_status_isolated(job)

    assert "detail_error" not in row, row.get("detail_error")
    assert not row.get("catalog_only")
    assert _file_identity(record_path) == before
    archived = json.loads(record_path.read_text(encoding="utf-8"))
    assert archived["metrics"] == metrics
    assert archived["completed_at"] == "historical-time"
    assert row["execution_summary"] == archived["execution_summary"]


def test_live_terminal_transition_is_still_published_after_new_attempt_data(tmp_path):
    output = tmp_path / "Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval041"
    output.mkdir(parents=True)
    job_id = "new-attempt-identity"
    record_path = output / "evaluation.json"
    _write_json(record_path, {"schema": "b1k2026-evaluation-v1", "workbench_job_id": job_id,
        "state": "starting", "task_id": 40, "checkpoint_sha256": "c" * 64,
        "attempt": 2, "completed_at": "old-time",
        "native_episode_keys": [], "metrics": [], "artifacts": []})
    for index in range(2):
        _write_json(output / f"json/new_{index}.json", {"instance_id": index, "rollout_id": 0,
            "steps": 3, "success": index == 0})
    log = tmp_path / "logs/new-attempt.log"
    log.parent.mkdir()
    log.touch()
    job = _registered_job(output, job_id, lambda: 0)
    job.update(log_path=log, command="fixture", process_start=None)

    row = _manager(tmp_path, job)._native_status_isolated(job)

    archived = json.loads(record_path.read_text(encoding="utf-8"))
    assert archived["state"] == "complete"
    assert archived["attempt"] == 2
    assert len(archived["metrics"]) == 2
    assert archived["execution_summary"]["coverage"] == {
        "listed_episodes": 2, "complete_episodes": 0}
    assert row["execution_summary"] == archived["execution_summary"]


def test_parallel_parent_runner_publishes_environment_scoped_stage_summary(tmp_path, monkeypatch):
    from benchmarks.b1k2026.evaluation import runner
    from benchmarks.b1k2026.evaluation.execution_summary_adapter import summarize_stage_diagnostics
    from benchmarks.b1k2026.evaluation.stage_artifacts import write_stage_artifact
    from benchmarks.b1k2026.evaluation.stage_runner import run_stage_unit
    from test_b1k2026_stage_runner import FixtureBackend
    from hashlib import sha256

    children = []
    parent_units = []
    for slot in (1, 2):
        unit_id = f"env{slot:02d}-unit"
        unit = {"unit_id": unit_id, "source_episode_id": 8180 + slot,
                "state_ref": f"native-state:{slot}", "execution": "independent",
                "stages": [{"stage_id": "door", "occurrence_id": "door",
                            "goal_ref": "door", "prompt": "task"}],
                "budgets": {"door": 4}, "hold_steps": 1, "seed": 40 + slot,
                "attempt": 1}
        child_plan = {"protocol": "diagnostic-stage-v1", "stage_chunk_ack": True,
                      "valid_unit_budget": True, "units": [unit]}
        child_output = tmp_path / f"env{slot:02d}"
        child_output.mkdir()
        record = run_stage_unit(unit, FixtureBackend({"door": 2}), execution="independent",
                                budgets=unit["budgets"], hold_steps=unit["hold_steps"])
        attempt_index = 2 if slot == 2 else 1
        artifact_id = unit_id + "-retry002" if attempt_index > 1 else unit_id
        record.update(seed=unit["seed"], attempt=unit["attempt"] + attempt_index - 1,
                      attempt_index=attempt_index)
        if attempt_index > 1:
            record["attempt_artifact_id"] = artifact_id
        rows = [{"event": "stage_chunk_applied", "connection_id": f"stage-c{slot}",
                 "epoch": slot, "tick": tick, "control_tick": tick,
                 "chunk_index": (tick - 1) % 16, "execution_steps": 16,
                 "dispatch_status": "client_application_acknowledged",
                 "a_final": [0.0] * 23, "a_applied": [0.0] * 23}
                for tick in range(1, record["steps"] + 1)]
        journal = child_output / "stage_chunk_applied" / f"{artifact_id}.jsonl"
        _write_jsonl(journal, rows)
        record["stage_chunk_receipt"] = {
            "complete": True, "native_applied_count": record["steps"],
            "ack_count": record["steps"], "cache_epochs": [slot],
            "journal_sha256": sha256(journal.read_bytes()).hexdigest()}
        write_stage_artifact(child_output, child_plan, [record])
        child_execution = summarize_stage_diagnostics(child_output / "stage_diagnostics.json")
        write_stage_artifact(child_output, child_plan, [record], execution_summary=child_execution)
        children.append({"instance": slot, "output": str(child_output),
                         "eval_spec": {"stage_plan": child_plan},
                         "serve_spec": {}})
        parent_units.append(unit)

    stage_plan = {"protocol": "diagnostic-stage-v1", "valid_unit_budget": True,
                  "units": parent_units,
                  "environments": [{"output": f"env{slot:02d}",
                                    "plan": children[slot - 1]["eval_spec"]["stage_plan"]}
                                   for slot in (1, 2)]}
    _write_json(tmp_path / "job.json", {"stage_plan": stage_plan})

    class CompletedChild:
        pid = 456

        def wait(self):
            return 0

    monkeypatch.setattr(runner.subprocess, "Popen", lambda *args, **kwargs: CompletedChild())
    monkeypatch.setattr(sys, "argv", ["runner.py", "--parallel-specs", json.dumps(children),
                                      "--output", str(tmp_path)])

    assert runner.main() == 0

    root_artifact = json.loads((tmp_path / "stage_diagnostics.json").read_text(encoding="utf-8"))
    execution = root_artifact["execution_summary"]
    assert execution["status"] == "complete"
    assert execution["coverage"] == {"listed_episodes": 2, "complete_episodes": 2}
    assert [(ep["identity"]["environment"], ep["identity"]["unit_id"])
            for ep in execution["episodes"]] == [
                ("env01", "env01-unit"), ("env02", "env02-unit")]
    assert [ep["identity"]["attempt_index"] for ep in execution["episodes"]] == [1, 2]
    assert all(ep["summary"]["actions"]["acknowledged_control_steps"] == ep["summary"]["expected_control_steps"]
               for ep in execution["episodes"])
    assert len({(ep["identity"]["environment"], ep["identity"]["unit_id"],
                 ep["identity"]["attempt_index"]) for ep in execution["episodes"]}) == 2
    assert root_artifact["summary"]["remaining_units"] == 0
    assert json.loads((tmp_path / "runner.json").read_text(encoding="utf-8"))["state"] == "complete"

    stage_job = {"id": "parallel-stage-job", "plan": {
        "job_id": "parallel-stage-job", "kind": "b1k2026_websocket", "version": "V_0_2",
        "output": str(tmp_path), "task_id": "make_microwave_popcorn", "rollouts": 2,
        "policy_port": 5511, "stage_protocol": "diagnostic-stage-v1",
        "stage_chunk_ack": True, "stage_plan": stage_plan, "request": {"stage_chunk_ack": True}},
        "process": SimpleNamespace(pid=456, poll=lambda: 0), "gpus": {0},
        "started_at": "2026-12-30 00:00:00"}
    manager = LaunchManager.__new__(LaunchManager)
    manager.root = tmp_path
    manager.lock = threading.RLock()
    manager.jobs = [stage_job]
    manager._policy_port = lambda _: 5511
    catalog_row = manager.snapshot_native(catalog=True)[0]
    assert catalog_row["execution_summary"]["status"] == "complete"
    assert catalog_row["execution_summary"]["coverage"] == execution["coverage"]
