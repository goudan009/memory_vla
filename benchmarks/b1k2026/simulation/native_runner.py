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

from .environment import (REPO_ROOT, compatibility_paths, evaluator_environment,
                          prepare_isolated_isaac_apps, stop_native_child)
from .runtime_pool import WARM_AA_MODE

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
    # GPU1 is fixed by the #109 native Workbench identity.  The protocol
    # adapter remains fail-closed until exact full policy-state restore exists.
    "issue109_forked_policy_v1": (1800, "valid", None, 1),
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
    base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(spec["gpu"] if fixed_gpu is None else fixed_gpu))
    if local_cache:
        base.update(NUMBA_CACHE_DIR=str(directory / "numba-cache"),
                    MPLCONFIGDIR=str(directory / "matplotlib-cache"))
    site = Path(spec["python"]).parent.parent / "lib/python3.11/site-packages"
    env = evaluator_environment(base, behavior, site, compatibility_paths(REPO_ROOT), suffix=REPO_ROOT)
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
                stop_native_child(child, 30)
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
    if name == WARM_AA_MODE:
        from .task40_load_readback import launch_registered_same_scene
        return launch_registered_same_scene(parse_worker_args(args))
    _adapter(name)
    return importlib.import_module(PACKAGE + "." + name).main(args)


if __name__ == "__main__":
    sys.exit(main())
