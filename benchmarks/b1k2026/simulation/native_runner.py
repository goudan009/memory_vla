"""One native outer/child launcher for registered B1K diagnostics.

Protocol adapters still own provenance checks, stage logic and evidence.
Frozen Restore/A3 plans continue through their original launchers.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .environment import REPO_ROOT, prepare_isolated_isaac_apps

PACKAGE = "benchmarks.b1k2026.simulation"
SOURCE = "benchmarks/b1k2026/simulation/native_runner.py"

# Adapter: (timeout seconds, durable success flag, child receipt file, fixed GPU).
_ADAPTERS = {
    "behavior_acceptance": (1800, "passed", None, None),
    "behavior_earlier": (1200, "passed", None, None),
    "behavior_earlier_policy": (1200, "valid", None, 0),
    "behavior_takeover": (1200, "valid", None, 0),
    "control_scope_replay": (1800, "passed", None, None),
    "grasp_follow_v007": (2400, "valid", "grasp-follow-process.json", None),
    "parameterized_stage": (7200, "valid", "frame-start-process.json", None),
    "single_arm_pilot": (1200, "valid", "single-arm-process.json", None),
    "tactile_replay": (1800, "passed", None, None),
    "target_shift_v004": (1200, "valid", "target-shift-process.json", None),
}


def _adapter(name):
    if name not in _ADAPTERS:
        raise ValueError("unknown registered simulator adapter")
    return _ADAPTERS[name]


def registered_argv(name, spec, output):
    _adapter(name)
    return ["python3", "-m", PACKAGE + ".native_runner", name, "--spec", spec,
            "--output", output]


def parse_worker_args(argv, *, native=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    if native:
        modes = parser.add_mutually_exclusive_group()
        modes.add_argument("--worker", action="store_true")
        modes.add_argument("--native", action="store_true")
    else:
        parser.add_argument("--worker", action="store_true")
    return parser.parse_args(argv)


def native_environment(spec, directory, *, local_cache, fixed_gpu):
    behavior = Path(spec["behavior_root"])
    env = dict(os.environ, OMNIGIBSON_DATA_PATH="/nvme3/datasets/b1k2026-assets/data",
               OMNIGIBSON_NO_OMNI_LOGS="True",
               CUDA_VISIBLE_DEVICES=str(spec["gpu"] if fixed_gpu is None else fixed_gpu))
    if local_cache:
        env.update(NUMBA_CACHE_DIR=str(directory / "numba-cache"),
                   MPLCONFIGDIR=str(directory / "matplotlib-cache"))
    env["PYTHONPATH"] = os.pathsep.join([
        str(Path(spec["python"]).parent.parent / "lib/python3.11/site-packages"),
        str(behavior / "OmniGibson"), str(behavior), str(behavior / "bddl3"), str(behavior / "joylo"),
        str(REPO_ROOT / "evaluation/V_1_2/runtime_compat"),
        "/nvme3/projects/GR00T/lerobot-b1k-py311/src",
        "/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages",
        "/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages",
        str(REPO_ROOT),
    ])
    prepare_isolated_isaac_apps(behavior, env)
    return env


def worker_argv(name, spec, spec_path, output, mode="--worker"):
    return [spec["python"], "-u", *registered_argv(name, str(spec_path), str(output))[1:], mode]


def run_native(name, spec, spec_path, output, env, *, mode="--worker"):
    timeout, _, receipt, _ = _adapter(name)
    if receipt:
        raise ValueError("registered process receipt required; run through launch")
    return subprocess.run(worker_argv(name, spec, spec_path, output, mode), env=env,
                          cwd=REPO_ROOT, timeout=timeout).returncode


def launch(name, spec, spec_path, output, *, read_report=None):
    timeout, success_flag, receipt, fixed_gpu = _adapter(name)
    directory = spec_path.resolve().parent
    env = native_environment(spec, directory, local_cache=bool(receipt) or name == "control_scope_replay",
                             fixed_gpu=fixed_gpu)
    if receipt:
        from workbench.jobs.benchmarks import atomic_json, process_start
        child = subprocess.Popen(worker_argv(name, spec, spec_path, output), env=env, cwd=REPO_ROOT)
        try:
            atomic_json(directory / receipt, dict(pid=child.pid, start_ticks=process_start(child.pid),
                        gpu=spec["gpu"], gpu_uuid=spec["simulation_gpu_uuid"], started_unix=time.time()))
            code = child.wait(timeout=timeout)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    else:
        code = run_native(name, spec, spec_path, output, env)
    if code != 0 or not output.is_file():
        return 1
    report = read_report(output) if read_report else json.loads(output.read_text())
    return 0 if report.get(success_flag) is True else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise ValueError("registered simulator adapter required")
    name, *args = argv
    _adapter(name)
    return importlib.import_module(PACKAGE + "." + name).main(args)


if __name__ == "__main__":
    sys.exit(main())
