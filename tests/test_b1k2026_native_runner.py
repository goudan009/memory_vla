import hashlib
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from benchmarks.b1k2026.simulation import native_runner as runner
from benchmarks.b1k2026.simulation import tactile_replay
from workbench.jobs.benchmarks import BenchmarkManager


@pytest.mark.parametrize("name,timeout,flag,receipt,fixed_gpu", [
    ("behavior_earlier", 1200, "passed", None, None),
    ("behavior_earlier_policy", 1200, "valid", None, 0),
    ("behavior_takeover", 1200, "valid", None, 0),
    ("control_scope_replay", 1800, "passed", None, None),
    ("single_arm_pilot", 1200, "valid", "single-arm-process.json", None),
    ("grasp_follow_v007", 2400, "valid", "grasp-follow-process.json", None),
    ("parameterized_stage", 7200, "valid", "frame-start-process.json", None),
    ("tactile_replay", 1800, "passed", None, None),
    ("target_shift_v004", 1200, "valid", "target-shift-process.json", None),
])
def test_shared_native_execution_contract(tmp_path, name, timeout, flag, receipt, fixed_gpu):
    spec_path, output = tmp_path / "spec.json", tmp_path / "result.json"
    spec = dict(behavior_root="/frozen-behavior", python="/native/bin/python", gpu=1,
                simulation_gpu_uuid="GPU-frozen")
    expected = ["-m", runner.PACKAGE + ".native_runner", name, "--spec", str(spec_path),
                "--output", str(output), "--worker"]
    child = SimpleNamespace(pid=123, wait=lambda timeout: settle(expected, timeout),
                            poll=lambda: 0)

    def settle(argv, elapsed):
        assert argv == expected and elapsed == timeout
        output.write_text(json.dumps({flag: True}))
        return 0

    def launch(argv, env, cwd, timeout=None):
        assert argv[:2] == [spec["python"], "-u"] and argv[2:] == expected
        assert cwd == runner.REPO_ROOT
        assert env["CUDA_VISIBLE_DEVICES"] == str(spec["gpu"] if fixed_gpu is None else fixed_gpu)
        assert env["PYTHONPATH"].endswith(str(cwd))
        if receipt or name == "control_scope_replay":
            assert env["NUMBA_CACHE_DIR"] == str(tmp_path / "numba-cache")
        return child if timeout is None else SimpleNamespace(returncode=settle(argv[2:], timeout))

    with patch.object(runner, "prepare_isolated_isaac_apps"), \
         patch.object(runner.subprocess, "Popen", side_effect=launch), \
         patch.object(runner.subprocess, "run", side_effect=launch), \
         patch("workbench.jobs.benchmarks.process_start", return_value=456):
        assert runner.launch(name, spec, spec_path, output) == 0
    if receipt:
        observed = json.loads((tmp_path / receipt).read_text())
        assert (observed["pid"], observed["start_ticks"], observed["gpu_uuid"]) == (123, 456, "GPU-frozen")
    assert runner.registered_argv(name, str(spec_path), str(output))[1:] == expected[:-1]
    assert callable(importlib.import_module(runner.PACKAGE + "." + name).worker)


def test_workbench_tactile_plan_runs_shared_entry_and_binds_code(tmp_path):
    from benchmarks.b1k2026.evaluation import benchmark_source, workbench
    from benchmarks.b1k2026.simulation import behavior_capture
    from workbench.jobs import benchmarks
    fake_model = {"behavior_root": "/frozen-behavior", "behavior_python": Path("/native/bin/python")}
    request = dict(kind="b1k2026_stage_restore", mode="motion_tactile_replay",
                   gpu=1, seed=42, max_steps=295)
    with patch.object(tactile_replay, "certificate", return_value={"frozen": "positive"}), \
         patch.object(tactile_replay, "negative_source", return_value={"frozen": "negative"}), \
         patch.object(behavior_capture, "asset_identity", return_value={"frozen": "assets"}), \
         patch.object(benchmark_source, "pin_source", return_value=({"pinned": True}, None)), \
         patch.object(benchmarks, "local_gpus", return_value=[dict(index=1, free_mb=20000)]), \
         patch.object(workbench.B1K2026EvaluationMixin, "_v12_config", return_value=fake_model):
        plan = BenchmarkManager(runner.REPO_ROOT).prepare(request)
        stage, = plan["stages"]
        assert stage["spec"]["source_sha256"][runner.SOURCE] == hashlib.sha256(
            (runner.REPO_ROOT / runner.SOURCE).read_bytes()).hexdigest()
        assert runner.SOURCE in plan["source_files"]
        (tmp_path / stage["spec_file"]).write_text(json.dumps(stage["spec"]))
        argv = [x.replace("{run}", str(tmp_path)) for x in stage["argv"]]
        assert argv[:4] == ["python3", "-m", runner.PACKAGE + ".native_runner", "tactile_replay"]

        def child(spec, report):
            assert report.name == stage["report"]
            assert spec == stage["spec"]
            report.write_text('{"passed":true}')
            return 0

        def run(argv, **kw):
            assert kw["timeout"] == 1800
            return SimpleNamespace(returncode=runner.main(argv[4:]))

        with patch.object(tactile_replay, "worker", side_effect=child) as worker, \
             patch.object(runner, "prepare_isolated_isaac_apps"), \
             patch.object(runner.subprocess, "run", side_effect=run):
            assert runner.main(argv[3:]) == 0
            worker.assert_called_once()


def test_only_approved_adapters_and_true_durable_report(tmp_path):
    with patch.object(runner.importlib, "import_module") as loader, \
         pytest.raises(ValueError, match="unknown registered"):
        runner.main(["task40_load_gateway", "--worker"])
    loader.assert_not_called()
    spec, result = tmp_path / "spec.json", tmp_path / "result.json"
    with patch.object(runner, "native_environment", return_value={}), \
         patch.object(runner.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
        assert runner.launch("tactile_replay", {"python": "/native/bin/python"}, spec, result) == 1
        result.write_text('{"valid":true,"passed":1}')
        assert runner.launch("tactile_replay", {"python": "/native/bin/python"}, spec, result) == 1


@pytest.mark.parametrize("first_code,readback_ok,replay_code,recheck_uuid,expected",
                         [(10, False, 0, "GPU-1", 10), (0, False, 0, "GPU-1", 1),
                          (0, True, 3, "GPU-1", 3), (0, True, 0, "GPU-1", 0),
                          (0, True, 0, "GPU-drift", None)])
def test_two_stage_readback_retains_native_proofs(tmp_path, first_code, readback_ok,
                                                  replay_code, recheck_uuid, expected):
    from benchmarks.b1k2026.simulation import behavior_acceptance
    request = dict(gpu=1, simulation_gpu_uuid="GPU-1", shared_tactile_gpu=True,
                   python="/native/bin/python", source_mode="control_scope_source",
                   train=dict(episode=8006, split="train"), assets={}, source_sha256={})
    spec_path, output = tmp_path / "control-source-spec.json", tmp_path / "source-readback.json"
    spec_path.write_text(json.dumps(request))
    args = ["--spec", str(spec_path), "--output", str(output)]

    def first(_, file):
        assert file == output
        file.write_text('{"passed":true}')
        return first_code

    def second(_, file):
        assert file == tmp_path / "native-8006.json"
        proof = json.dumps({"passed": readback_ok})
        file.write_text(proof)
        (tmp_path / "source-trace.json").write_text(proof)
        return replay_code

    def child(argv, **kw):
        assert kw["timeout"] == 1800 and argv[4] == "behavior_acceptance"
        assert Path(argv[6]) == spec_path
        return SimpleNamespace(returncode=runner.main(argv[4:]))

    for execute in (lambda: runner.main(["behavior_acceptance", *args]),
                    lambda: behavior_acceptance.main(args)):  # exact legacy registered argv
        with patch.object(behavior_acceptance, "native_environment", return_value={"frozen": "same"}), \
             patch("benchmarks.b1k2026.data.control_scope_sources.source_row", return_value=request["train"]), \
             patch("benchmarks.b1k2026.simulation.behavior_capture.asset_identity", return_value={}), \
             patch.object(behavior_acceptance, "shared_tactile_gpu", side_effect=[
                 ({}, "GPU-1"), ({}, recheck_uuid)]) as gpu, \
             patch.object(runner.subprocess, "run", side_effect=child), \
             patch.object(behavior_acceptance, "worker", side_effect=first) as capture, \
             patch.object(behavior_acceptance, "native_worker", side_effect=second) as replay:
            if expected is None:
                with pytest.raises(ValueError, match="before native replay"):
                    execute()
            else:
                assert execute() == expected
            capture.assert_called_once_with(request, output)
            assert replay.call_count == (first_code == 0 and expected is not None)
            assert gpu.call_count == (1 if first_code else 2)


def test_obsolete_manually_starting_wrapper_has_no_dispatch():
    from benchmarks.b1k2026.simulation import behavior_acceptance
    with pytest.raises(SystemExit, match="2"):  # Only the registered path can supply a spec.
        behavior_acceptance.main(["--start"])

def test_shared_environment_preserves_diagnostic_and_formal_order(tmp_path):
    from benchmarks.b1k2026.simulation.environment import (
        ASSET_DATA, compatibility_paths, evaluator_environment,
    )
    behavior, site = tmp_path / "behavior", tmp_path / "site"
    prefix = [str(site), str(behavior/"OmniGibson"), str(behavior),
              str(behavior/"bddl3"), str(behavior/"joylo")]
    inherited = {"CUDA_VISIBLE_DEVICES": "3", "PYTHONPATH": "legacy",
                 "OMNIGIBSON_DATA_PATH": "stale", "NUMBA_CACHE_DIR": "pinned"}
    # Registered diagnostic resolves the existing project paths, not inherited Python modules.
    diagnostic = evaluator_environment(inherited, behavior, site, compatibility_paths(tmp_path), suffix=tmp_path)
    assert diagnostic["PYTHONPATH"].split(os.pathsep) == [
        *prefix, *compatibility_paths(tmp_path), str(tmp_path)]
    assert diagnostic["OMNIGIBSON_DATA_PATH"] == ASSET_DATA
    # Official evaluation keeps the explicit overrides and original transport tail.
    formal = evaluator_environment(inherited, behavior, site, ["compat-a", "", "compat-b"],
                                   suffix=inherited["PYTHONPATH"], assets="official-assets")
    assert formal["PYTHONPATH"].split(os.pathsep) == [*prefix, "compat-a", "compat-b", "legacy"]
    assert formal["OMNIGIBSON_DATA_PATH"] == "official-assets"
    for env in (diagnostic, formal):
        assert env["OMNIGIBSON_NO_OMNI_LOGS"] == "True"
        assert env["CUDA_VISIBLE_DEVICES"] == "3" and env["NUMBA_CACHE_DIR"] == "pinned"
    assert inherited["PYTHONPATH"] == "legacy"
