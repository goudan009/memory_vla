"""Isolated Workbench and MCP routing for a single fixed native expert replay."""
from copy import deepcopy
import json
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from benchmarks.b1k2026.simulation import restore_probe
from workbench.jobs.benchmarks import BenchmarkManager
from workbench.jobs.registered_benchmarks import RegisteredBenchmarkManager
from workbench.mcp.job_control import EXPERT_DOOR_SE3, _preview_digest, _request_config
from workbench.mcp.workbench_client import WorkbenchError


MODULE = "benchmarks.b1k2026.simulation.expert_door_se3"
RUNNER = "benchmarks/b1k2026/simulation/expert_door_se3.py"
REFERENCE = "2f19af96950a37d78785290cd6fa04ebb4de8940ff39a826c05e79982013aa09"
REQUEST = dict(kind="b1k2026_stage_restore", mode=EXPERT_DOOR_SE3, gpu=0, notes="single expert readback",
               episode=8180, capture_job="20261201-001920-c8eb0e81", seed=42)


def fake_spec(folder):
    return dict(protocol="task40-expert-door-se3-v1", modes=[EXPERT_DOOR_SE3],
                source_sha256={RUNNER: "a" * 64}, behavior_revision="b" * 40, registry_sha256="c" * 64,
                snapshot_sha256="d" * 64, certificate=dict(job=REQUEST["capture_job"], sha256="e" * 64,
                    original_native_expert_job="20261219-232653-c8aee1a3",original_native_expert_sha256="6" * 64),
                expert_certificate_sha256="9" * 64, expert_action_sha256="8" * 64,
                expert_runtime_identity=dict(behavior_revision="b" * 40, omnigibson_version="3.9.3-post2",
                    asset_revision="7" * 64, scene_sha256="6" * 64, controller_sha256="5" * 64,
                    registry_sha256="c" * 64),
                gpu=0, simulation_gpu_uuid="GPU-fixture", seed=42,
                reference_sha256=REFERENCE, frame_interval=[780, 1209], max_actions=429,
                behavior_root=str(folder), python="/usr/bin/python3",
                requests=dict(requests=[dict(source_episode_id=8180, raw_path="/fixture/heldout",
                                             raw_sha256="f" * 64)]))


def test_mode_uses_existing_prepare_and_strict_mcp_fields(tmp_path):
    manager = BenchmarkManager(tmp_path)
    prepare = Mock(return_value={"ready": True, "config": REQUEST})
    with patch.dict(sys.modules, {MODULE: SimpleNamespace(prepare=prepare)}):
        assert manager.prepare(REQUEST) == prepare.return_value
    prepare.assert_called_once_with(manager, REQUEST)
    assert _request_config("benchmark", {**REQUEST, "benchmark": "b1k2026", "device": "local"}) == REQUEST
    for substitute in (
        {"frame_interval": [781, 1210]}, {"max_actions": 430}, {"capture_job": "new"},
        {"positive_job": "old"}, {"source_path": "/fixture/other"}, {"notes": "   "},
        {"episode": 8191}, {"seed": 41}, {"gpu": 1}, {"gpu": 2}, {"gpu": True}, {"device": "a100"},
    ):
        with pytest.raises(WorkbenchError):
            _request_config("benchmark", {**REQUEST, **substitute})


def test_registration_reuses_existing_durable_submission(tmp_path):
    manager = RegisteredBenchmarkManager(tmp_path)
    prepare = Mock(return_value={"ready": True, "config": REQUEST})
    dispatch = Mock(return_value={"job": {"id": "20261220-011111-a1a2b3b4"}})
    with patch.dict(sys.modules, {MODULE: SimpleNamespace(prepare=prepare)}), \
            patch.object(BenchmarkManager, "start", dispatch):
        registered = manager.start(REQUEST, submission_key="exact-expert-01")
        repeated = manager.start(REQUEST, submission_key="exact-expert-01")
    assert registered["job"]["id"] == repeated["job"]["id"] == "20261220-011111-a1a2b3b4"
    assert dispatch.call_count == 1 and prepare.call_count == 1


def test_preview_binds_reference_and_source_not_live_free_memory(tmp_path):
    plan = {"plan": {"stages": [{"name": "fixed reference", "spec": fake_spec(tmp_path)}]}}
    first = _preview_digest("benchmark", REQUEST, plan)
    for identity, new in (("frame_interval", [781, 1210]), ("reference_sha256", "a" * 64),
                          ("max_actions", 428), ("protocol", "old"), ("certificate", None), ("expert_certificate_sha256", None), ("expert_action_sha256", None)):
        changed = deepcopy(plan)
        changed["plan"]["stages"][0]["spec"][identity] = new
        with pytest.raises(WorkbenchError):
            _preview_digest("benchmark", REQUEST, changed)
    for identity, new in (("snapshot_sha256", "8" * 64), ("simulation_gpu_uuid", "GPU-other"),
                          ("source_sha256", {RUNNER: "b" * 64}),
                          ("expert_certificate_sha256", "1" * 64), ("expert_action_sha256", "2" * 64)):
        changed = deepcopy(plan)
        changed["plan"]["stages"][0]["spec"][identity] = new
        assert _preview_digest("benchmark", REQUEST, changed) != first
    changed = deepcopy(plan)
    changed["plan"]["stages"][0]["spec"]["expert_runtime_identity"]["scene_sha256"] = "0" * 64
    assert _preview_digest("benchmark", REQUEST, changed) != first
    changed["plan"]["stages"][0]["spec"]["expert_runtime_identity"]["controller_sha256"] = "/private/path"
    with pytest.raises(WorkbenchError):
        _preview_digest("benchmark", REQUEST, changed)
    changed = deepcopy(plan)
    changed["plan"]["stages"].append(changed["plan"]["stages"][0])
    with pytest.raises(WorkbenchError):
        _preview_digest("benchmark", REQUEST, changed)
    plan["plan"]["free_mb"] = 25000
    assert _preview_digest("benchmark", REQUEST, plan) == first


@pytest.mark.parametrize("change, reference_match, timeout, completed", [
    ({}, True, False, True),
    ({}, False, False, True),
    ({"control_steps": 428}, False, False, False),
    ({"state_count": 429}, False, False, False),
    ({"actual_physics": False}, False, False, False),
    ({"reference_sha256": "0" * 64}, False, False, False),
    ({"snapshot_sha256": "0" * 64}, False, False, False),
    ({"frame_interval": [781, 1210]}, False, False, False),
    ({"reference": {"old_tcp_sha256": REFERENCE, "new_tcp_sha256": "3" * 64,
                    "byte_equal_to_old_430_tcp": True, "same_registered_sources": True}}, False, False, False),
    ({"source_identity": {"raw_sha256": "0" * 64}}, True, False, False),
    ({"coordinate_comparison": {}}, True, False, False),
    ({"phase": "expert_replay"}, True, False, False),
    ({"raw_trace_retained": True}, True, False, False),
    ({"coordinate_both_hands_gate": True}, True, False, False),
    ({"source_identity": {"original_native_expert_sha256": "7"*64}}, True, False, False),
    ({"readback_stream_sha256": None}, True, False, False),
    ({}, True, True, False),
])
def test_worker_aggregation_requires_exact_terminal_and_keeps_bounded_summary(
        tmp_path, change, reference_match, timeout, completed):
    spec = fake_spec(tmp_path)
    spec_path, output = tmp_path / "spec.json", tmp_path / "restore.json"
    spec_path.write_text(json.dumps(spec))
    child = dict(passed=True, actual_physics=True, engineering_complete=True, phase="complete",
                 control_steps=429, state_count=430, frame_interval=[780, 1209], reference_sha256=REFERENCE,
                 snapshot_sha256=spec["snapshot_sha256"], coordinate_both_hands_gate=False,
                 readback_stream_sha256="f" * 64, raw_trace_retained=False, raw_error="SECRET /path from native",
                 coordinate_comparison={"raw": ["SECRET"], **{mode: {
                     "both_hands_pass": False,
                     "left": {"full_peak_position_m": .016, "full_peak_orientation_rad": .02,
                              "passes_unchanged_gate": False, "raw": ["SECRET"]},
                     "right": {"full_peak_position_m": .01, "full_peak_orientation_rad": .03,
                               "passes_unchanged_gate": True}}
                 for mode in ("se2_legacy_axes","se2_fixed_eef_axes","se3_fixed_eef_axes")}},
                 trace_rows=[{"ignored": True}], execution_verified=True, certified_stage_ids=["never-publish"],
                 restore={"roundtrip": True, "stability": True, "raw": ["SECRET"]},
                 source_identity={"episode": 8180, "split": "validation", "seed": 42, "control_hz": 30,
                     "physics_hz": 120, "capture_job": REQUEST["capture_job"],
                     "digest_bound_to_official_certification": True, "raw_sha256": "f" * 64,
                     "runtime_identity_matches_certification": True,
                     "historical_certificate_provenance_only": True,
                     "original_native_expert_job": "20261219-232653-c8aee1a3",
                     "original_native_expert_sha256": "6" * 64,
                     "scene_sha256": spec["expert_runtime_identity"]["scene_sha256"],
                     "controller_sha256": spec["expert_runtime_identity"]["controller_sha256"],
                     "expert_certificate_sha256": spec["expert_certificate_sha256"],
                     "original_full_action_sha256": spec["expert_action_sha256"],
                     "registry_sha256": spec["registry_sha256"], "behavior_revision": spec["behavior_revision"],
                     "raw": ["SECRET"]},
                 reference={"old_tcp_sha256": REFERENCE, "new_tcp_sha256": REFERENCE if reference_match else "3" * 64,
                            "byte_equal_to_old_430_tcp": reference_match, "same_registered_sources": True,
                            "raw": ["SECRET"]})
    child.update(change)
    child_name = f"restore.{EXPERT_DOOR_SE3}.json"
    (tmp_path / child_name).write_text(json.dumps(child))
    process = Mock()
    process.wait.return_value = 0
    argv = ["restore_probe", "--spec", str(spec_path), "--output", str(output)]
    waiter = Mock(side_effect=subprocess.TimeoutExpired("fixture", 1800) if timeout else None, return_value=0)
    with patch.object(sys, "argv", argv), \
            patch("benchmarks.b1k2026.data.manifest.digest",
                      side_effect=lambda p: "a" * 64 if str(p).endswith(RUNNER) else "f" * 64), \
            patch("benchmarks.b1k2026.simulation.environment.prepare_isolated_isaac_apps"), \
            patch.object(restore_probe.signal, "signal"), \
            patch.object(restore_probe, "_wait_expert", waiter), \
            patch.object(restore_probe.subprocess, "Popen", return_value=process) as spawn:
        assert restore_probe.main() == (0 if completed else 1)
    waiter.assert_called_once_with(process, tmp_path / child_name, 1800)
    if timeout:
        process.terminate.assert_called_once()
    assert spawn.call_args.kwargs["stdout"] == spawn.call_args.kwargs["stderr"] == subprocess.DEVNULL
    spawn.assert_called_once()
    assert spawn.call_args.args[0][-2:] == ["--native-mode", EXPERT_DOOR_SE3]
    report = json.loads(output.read_text())
    assert report["passed"] is completed and report["execution_verified"] is False
    assert "certified_stage_ids" not in report
    assert report["attempts"][0]["child_report"] == child_name
    result = report["expert_door_se3_diagnostic"]
    assert result["engineering_complete"] is completed
    assert result["coordinate_both_hands_gate"] is (False if completed else None)
    assert result["control_steps"] == child["control_steps"]
    assert "/" not in str(result.get("error_code")) and "SECRET" not in json.dumps(result)
    if completed:
        assert result["reference"]["byte_equal_to_old_430_tcp"] is reference_match


def test_expert_log_emits_only_verified_step(tmp_path, capsys):
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps({"control_steps": 1, "phase": "SECRET", "error": "/private/path"}))
    process = Mock()
    process.wait.side_effect = [subprocess.TimeoutExpired("fixture", 3), 0]
    assert restore_probe._wait_expert(process, path, 1800) == 0
    assert json.loads(capsys.readouterr().out) == {"step": 1, "phase": "expert_replay"}



def test_child_dispatch_only_uses_expert_runner(tmp_path):
    from benchmarks.b1k2026.evaluation import evaluator
    spec = fake_spec(tmp_path)
    output = tmp_path / "restore.expert.json"
    fake_sim = ModuleType("omnigibson")
    fake_sim.shutdown = Mock()
    fake_macros = ModuleType("omnigibson.macros")
    fake_macros.gm = SimpleNamespace()

    def partial(spec_input, out, write):
        assert spec_input is spec and out == output
        write(out, {"passed": False, "control_steps": 7, "phase": "expert"})
        raise ValueError("fixture geometry")

    runner = Mock(side_effect=partial)
    with patch.dict(sys.modules, {MODULE: SimpleNamespace(run=runner), "omnigibson": fake_sim,
                                   "omnigibson.macros": fake_macros, "torch": ModuleType("torch"),
                                   "h5py": ModuleType("h5py")}), \
            patch.object(evaluator, "preload_cffi"), patch.object(evaluator, "preload_numba"), \
            patch.object(evaluator, "preload_transport"), patch.object(evaluator, "configure_simulation_app"):
        assert restore_probe.worker(spec, output, EXPERT_DOOR_SE3) == 1
    runner.assert_called_once()
    fake_sim.shutdown.assert_called_once_with(due_to_signal=True)
    saved = json.loads(output.read_text())
    assert saved["control_steps"] == 7 and saved["error_code"] == "expert_native_failure"
    assert "error" not in saved and "traceback" not in saved
