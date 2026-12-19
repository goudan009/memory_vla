"""Fixed native door diagnostic routing; no physical runner or GPU needed."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from benchmarks.b1k2026.simulation import restore_probe
from workbench.jobs.benchmarks import BenchmarkManager
from workbench.mcp.job_control import PAIRED_DOOR_SPEED, _preview_digest, _request_config
from workbench.mcp.workbench_client import WorkbenchError


REQUEST = {
    "kind": "b1k2026_stage_restore", "mode": PAIRED_DOOR_SPEED,
    "episode": 8180, "capture_job": "20261201-001920-c8eb0e81",
    "seed": 42, "gpu": 1, "notes": "request fixture",
}


def fake_spec(folder):
    return {
        "protocol": "paired-door-test",
        "source_sha256": {"benchmarks/b1k2026/simulation/paired_door_speed.py": "a" * 64},
        "registry_sha256": "b" * 64, "behavior_revision": "c" * 40,
        "behavior_root": str(folder), "python": "/usr/bin/python3",
        "max_actions": 1455, "seed": 42, "gpu": REQUEST["gpu"],
        "simulation_gpu_uuid": "GPU-fixed-fixture",
        "snapshot_sha256": "c" * 64,
        "certificate": {"job": REQUEST["capture_job"], "sha256": "d" * 64},
        "modes": [PAIRED_DOOR_SPEED],
        "requests": {"requests": [{"source_episode_id": 8180, "raw_path": "/fixture/heldout",
                                  "raw_sha256": "a" * 64}]},
    }


def test_mode_routes_through_existing_manager_and_mcp_only_for_fixed_request(tmp_path):
    module = "benchmarks.b1k2026.simulation.paired_door_speed"
    manager = BenchmarkManager(tmp_path)
    prepare = Mock(return_value={"config": REQUEST, "ready": False})
    with patch.dict(sys.modules, {module: SimpleNamespace(prepare=prepare)}):
        plan = manager.prepare(dict(REQUEST))
    prepare.assert_called_once_with(manager, REQUEST)
    assert plan == {"config": REQUEST, "ready": False}
    assert _request_config("benchmark", {**REQUEST, "benchmark": "b1k2026", "device": "local"}) == REQUEST
    for delta in (
        {"source_path": "/fixture/wrong"}, {"max_actions": 10000}, {"capture_job": "wrong"},
        {"episode": 8000}, {"seed": 43}, {"gpu": 2}, {"notes": " "}, {"device": "a100"},
    ):
        with pytest.raises(WorkbenchError):
            _request_config("benchmark", {**REQUEST, **delta})


def test_preview_binds_state_asset_budget_and_card_not_free_memory(tmp_path):
    plan = {"plan": {"stages": [{"name": "fixed", "spec": fake_spec(tmp_path)}]}}
    digest = _preview_digest("benchmark", REQUEST, plan)
    for key, value in (
        ("snapshot_sha256", "f" * 64), ("max_actions", 1454),
        ("simulation_gpu_uuid", "GPU-another-card"),
    ):
        changed = deepcopy(plan)
        changed["plan"]["stages"][0]["spec"][key] = value
        assert _preview_digest("benchmark", REQUEST, changed) != digest
    changed = deepcopy(plan)
    changed["plan"]["stages"][0]["spec"]["requests"]["requests"][0]["raw_sha256"] = "f" * 64
    assert _preview_digest("benchmark", REQUEST, changed) != digest
    changed = deepcopy(plan)
    changed["plan"]["free_mb"] = 22000
    assert _preview_digest("benchmark", REQUEST, changed) == digest
    missing = deepcopy(plan)
    del missing["plan"]["stages"][0]["spec"]["certificate"]
    with pytest.raises(WorkbenchError):
        _preview_digest("benchmark", REQUEST, missing)


@pytest.mark.parametrize("child_passed, timeout, returncode", [(True, False, 0), (False, True, 1)])
def test_existing_parent_worker_keeps_partial_evidence_and_never_certifies(
    tmp_path, child_passed, timeout, returncode,
):
    spec_path = tmp_path / "spec.json"
    output = tmp_path / "restore.json"
    spec = fake_spec(tmp_path)
    spec_path.write_text(json.dumps(spec))
    child_name = f"restore.{PAIRED_DOOR_SPEED}.json"
    child = dict(phase="pair", control_steps=310, pair={"complete": child_passed},
                 contact_scope="fixture", passed=child_passed)
    (tmp_path / child_name).write_text(json.dumps(child))
    process = Mock()
    if timeout:
        process.wait.side_effect = [subprocess.TimeoutExpired("fixture", 3600), -15]
    else:
        process.wait.return_value = 0
    argv = ["restore_probe", "--spec", str(spec_path), "--output", str(output)]
    with patch.object(sys, "argv", argv), \
            patch("benchmarks.b1k2026.data.manifest.digest", return_value="a" * 64), \
            patch("benchmarks.b1k2026.simulation.environment.prepare_isolated_isaac_apps"), \
            patch.object(restore_probe.signal, "signal"), \
            patch.object(restore_probe.subprocess, "Popen", return_value=process) as spawn:
        assert restore_probe.main() == returncode
    process.wait.assert_any_call(timeout=3600)
    assert spawn.call_args.args[0][-2:] == ["--native-mode", PAIRED_DOOR_SPEED]
    report = json.loads(output.read_text())
    assert report["passed"] is child_passed
    assert report["execution_verified"] is False
    assert report["attempts"][0]["child_report"] == child_name
    assert report["paired_door_diagnostic"]["control_steps"] == 310
    assert report["paired_door_diagnostic"]["pair"]["complete"] is child_passed
    if timeout:
        assert report["timeouts"] == [PAIRED_DOOR_SPEED]
        process.terminate.assert_called_once()


def test_native_child_dispatches_once_without_loading_another_runner(tmp_path):
    from benchmarks.b1k2026.evaluation import evaluator
    module = "benchmarks.b1k2026.simulation.paired_door_speed"
    output = tmp_path / "restore.child.json"
    spec = fake_spec(tmp_path)

    def fake_run(spec_received, path, write):
        assert spec_received is spec and path == output
        write(path, {"passed": True, "phase": "final_probe", "control_steps": 409})
        return 0

    run = Mock(side_effect=fake_run)
    framework = ModuleType("omnigibson")
    framework.shutdown = Mock()
    macros = ModuleType("omnigibson.macros")
    macros.gm = SimpleNamespace()
    with patch.dict(sys.modules, {module: SimpleNamespace(run=run), "omnigibson": framework,
                                   "omnigibson.macros": macros, "torch": ModuleType("torch"),
                                   "h5py": ModuleType("h5py")}), \
            patch.object(evaluator, "preload_cffi"), patch.object(evaluator, "preload_numba"), \
            patch.object(evaluator, "preload_transport"), patch.object(evaluator, "configure_simulation_app"):
        assert restore_probe.worker(spec, output, PAIRED_DOOR_SPEED) == 0
    run.assert_called_once()
    framework.shutdown.assert_called_once_with(due_to_signal=True)
    assert json.loads(output.read_text())["control_steps"] == 409
