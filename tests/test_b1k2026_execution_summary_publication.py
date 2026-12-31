import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation/scripts"))
from groot_web_launch import LaunchManager
from test_v12_workbench_route import _fixture_checkpoint, c
from benchmarks.b1k2026.evaluation.stage_job import execute_stage_plan
from test_b1k2026_stage_runner import FixtureBackend


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_full_terminal_publication_adds_execution_summary_before_atomic_archive(tmp_path, monkeypatch):
    manager = LaunchManager(tmp_path, log_root=tmp_path / "logs")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _fixture_checkpoint(checkpoint)
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    behavior = tmp_path / "behavior"
    behavior.mkdir()
    python = tmp_path / "python"
    python.touch()
    monkeypatch.setattr(c, "inspect_upstream", lambda root: dict(root=str(root), revision=c.FORK_REVISION))
    monkeypatch.setattr(manager, "_v12_config", lambda: dict(
        python=python, upstream=upstream, behavior_python=python,
        behavior_root=behavior, checkpoint=checkpoint,
        checkpoint_sha256=c.checkpoint_digest(checkpoint)))
    request = dict(version="V_0_0", benchmark="b1k2026", protocol=c.B1K2026,
                   task="turning_on_radio", instance=3, seed=42, notes="fixture",
                   record_video=True, video_steps_per_render=48, rollouts=1)
    plan = manager.prepare(request)["plan"]
    output = Path(plan["output"])
    plan.update(job_id="fixture-job", started_at="fixture")
    (output / "job.json").write_text(json.dumps(plan))
    (output / "runner.json").write_text(json.dumps(dict(state="complete")))
    (output / "evaluation.json").write_text(json.dumps(dict(
        schema="b1k2026-evaluation-v1", workbench_job_id="fixture-job", state="running",
        task_id=0, checkpoint_sha256=plan["checkpoint_sha256"],
        native_episode_keys=[], metrics=[], artifacts=[])))
    native = output / "json/radio_3_0.json"
    native.parent.mkdir(parents=True)
    native.write_text(json.dumps(dict(instance_id=3, rollout_id=0, steps=2, success=True)))
    server = []
    applied = []
    for tick in (1, 2):
        before = [0.0] * 23
        after = before.copy()
        if tick == 2:
            before[20] = 1.1
            after[20] = 1.0471980224354958
        server.append(dict(tick=tick, connection_id="c1", a_vla=before, a_final=after,
                           source=dict(torso="MODEL", left_arm="MODEL", right_arm="MODEL")))
        applied.append(dict(event="action_mux_applied", tick=tick, control_tick=tick,
                            connection_id="c1", applied_action=after))
    _jsonl(output / "action_mux_server/3_r0.jsonl", server)
    _jsonl(output / "action_mux_applied/3_r0.jsonl", applied)
    log = tmp_path / "logs/fixture.log"
    log.parent.mkdir()
    log.touch()
    manager.jobs.append(dict(id="fixture-job", plan=plan,
        process=SimpleNamespace(pid=0, poll=lambda: 0), gpus={"0"}, log_path=log,
        command="fixture", started_at="fixture", process_start=None))

    terminal_status = manager.snapshot()[0]
    assert terminal_status["execution_summary"]["schema"] == "b1k2026-execution-summary-v1"

    record = json.loads((output / "evaluation.json").read_text())
    summary = record["execution_summary"]
    assert summary["schema"] == "b1k2026-execution-summary-v1"
    assert summary["coverage"]["complete_episodes"] == 1, summary
    assert summary["episodes"][0]["summary"]["position"]["changed_ticks"] == 1
    published_stat = (output / "evaluation.json").stat()

    manager.snapshot()
    repeated_stat = (output / "evaluation.json").stat()
    assert (repeated_stat.st_ino, repeated_stat.st_mtime_ns) == (
        published_stat.st_ino, published_stat.st_mtime_ns)

    archive = json.loads((output / "evaluation.json").read_text())
    archive["state"] = "starting"
    archive["attempt"] = 2
    (output / "evaluation.json").write_text(json.dumps(archive))
    unchanged = [dict(tick=tick, connection_id="c1", a_vla=[0.0] * 23,
                      a_final=[0.0] * 23,
                      source=dict(torso="MODEL", left_arm="MODEL", right_arm="MODEL"))
                 for tick in (1, 2)]
    applied_unchanged = [dict(event="action_mux_applied", tick=tick, control_tick=tick,
                              connection_id="c1", applied_action=[0.0] * 23)
                         for tick in (1, 2)]
    _jsonl(output / "action_mux_server/3_r0.jsonl", unchanged)
    _jsonl(output / "action_mux_applied/3_r0.jsonl", applied_unchanged)
    manager.snapshot()
    refreshed = json.loads((output / "evaluation.json").read_text())["execution_summary"]
    assert refreshed["episodes"][0]["summary"]["position"]["changed_ticks"] == 0

    archive = json.loads((output / "evaluation.json").read_text())
    archive["state"] = "starting"
    archive["attempt"] = 3
    (output / "evaluation.json").write_text(json.dumps(archive))
    (output / "action_mux_server/3_r0.jsonl").write_text("not-json\n")
    manager.snapshot()
    record = json.loads((output / "evaluation.json").read_text())
    assert record["state"] == "complete"
    assert record["execution_summary"]["status"] == "incomplete"
    assert record["execution_summary"]["unknown"] == ["terminal_execution_evidence_unavailable"]

    record.pop("execution_summary")
    evaluation_path = output / "evaluation.json"
    evaluation_path.write_text(json.dumps(record))
    legacy_stat = evaluation_path.stat()
    manager.snapshot()
    preserved_stat = evaluation_path.stat()
    assert (preserved_stat.st_ino, preserved_stat.st_mtime_ns) == (
        legacy_stat.st_ino, legacy_stat.st_mtime_ns)
    assert "execution_summary" not in json.loads(evaluation_path.read_text())


def test_stage_terminal_publication_keeps_execution_summary_with_native_artifact(tmp_path):
    plan = dict(protocol="diagnostic-stage-v1", stage_chunk_ack=True, units=[dict(
        unit_id="u1-attempt1-seed42", source_episode_id=8180, state_ref="native-state:bound",
        execution="independent", stages=[dict(stage_id="a", occurrence_id="a", goal_ref="a", prompt="task")],
        budgets={"a": 4}, hold_steps=1, seed=42, attempt=1)])

    summary = execute_stage_plan(tmp_path, plan, FixtureBackend({"a": 2}),
        initialize_unit=lambda _: None, finalize_unit=lambda _: None)

    assert summary["remaining_units"] == 0
    artifact = json.loads((tmp_path / "stage_diagnostics.json").read_text())
    assert artifact["execution_summary"]["schema"] == "b1k2026-execution-summary-v1"
    assert artifact["execution_summary"]["coverage"]["listed_episodes"] == 1
    published_stat = (tmp_path / "stage_diagnostics.json").stat()
    execute_stage_plan(tmp_path, plan, FixtureBackend({"a": 2}),
        initialize_unit=lambda _: None, finalize_unit=lambda _: None)
    repeated_stat = (tmp_path / "stage_diagnostics.json").stat()
    assert (repeated_stat.st_ino, repeated_stat.st_mtime_ns) == (
        published_stat.st_ino, published_stat.st_mtime_ns)
