"""Prepare the pinned B1K-2026 Isaac Sim/OmniGibson process environment."""

import os
from pathlib import Path
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[3]
ASSET_DATA = "/nvme3/datasets/b1k2026-assets/data"


def compatibility_paths(project):
    return (
        str(project / "evaluation/V_1_2/runtime_compat"),
        "/nvme3/projects/GR00T/lerobot-b1k-py311/src",
        "/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages",
        "/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages",
    )


def evaluator_environment(base, behavior, site, compat, *, suffix=None, assets=ASSET_DATA):
    # The selected evaluator's Warp outranks Isaac's bundled extension.
    path = [str(site), str(behavior / "OmniGibson"), str(behavior),
            str(behavior / "bddl3"), str(behavior / "joylo"), *(x for x in compat if x)]
    if suffix:
        path.append(str(suffix))
    return dict(base, PYTHONPATH=os.pathsep.join(path), OMNIGIBSON_DATA_PATH=assets,
                OMNIGIBSON_NO_OMNI_LOGS="True")


def stop_native_child(process, grace):
    """Signal one owned native child, not its host or other sessions."""
    process.terminate()
    try:
        return process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.wait()


def prepare_isolated_isaac_apps(behavior_root, eval_env):
    """Stage OmniGibson's app files outside the read-only Isaac installation."""
    # Do not inherit the legacy 2025/DeepMap Isaac path from the Workbench
    # process. Local and remote workers bind the same pinned Isaac Sim 5.1
    # package tree, but remote workers may publish it under a configured root.
    isaac_path = Path(os.environ.get("B1K2026_ISAAC_PATH", "/opt/isaac-sim-5.1")).resolve()
    if not (isaac_path / "VERSION").is_file():
        raise FileNotFoundError(f"pinned Isaac Sim installation is unavailable: {isaac_path}")
    eval_env["ISAAC_PATH"] = str(isaac_path)
    app_root = Path(os.environ.get(
        "B1K2026_ISAAC_APP_ROOT",
        REPO_ROOT / "evaluation" / "V_1_2" / "runtime" / "isaac",
    ))
    if not app_root.is_absolute():
        raise ValueError(f"isolated Isaac app root must be absolute: {app_root}")
    app_root = app_root.resolve()
    apps_path = app_root / "apps"
    app_root.mkdir(parents=True, exist_ok=True)
    apps_path.mkdir(parents=True, exist_ok=True)
    for name in ("exts", "extscache", "extsPhysics", "extsUser", "extsDeprecated"):
        target = app_root / name
        source = isaac_path / name
        if target.is_symlink():
            if target.resolve() != source.resolve():
                raise RuntimeError(f"unexpected isolated Isaac extension link: {target}")
        elif target.exists():
            if source.exists() or not target.is_dir() or any(target.iterdir()):
                raise RuntimeError(f"isolated Isaac extension path is not a symlink: {target}")
        elif source.exists():
            try:
                target.symlink_to(source, target_is_directory=True)
            except FileExistsError:
                # Parallel workers may create the same link concurrently.
                if not target.is_symlink() or target.resolve() != source.resolve():
                    raise RuntimeError(f"unexpected isolated Isaac extension link: {target}")

    source_kit = Path(behavior_root) / "OmniGibson" / "omnigibson" / "omnigibson_5_1_0.kit"
    source_icon = Path(behavior_root) / "docs" / "assets" / "OmniGibson_logo.png"
    if not source_kit.is_file() or not source_icon.is_file():
        raise FileNotFoundError("pinned OmniGibson app kit or icon is missing")
    from shutil import copy2
    from tempfile import NamedTemporaryFile
    for source in (source_kit, source_icon):
        # Publish whole files atomically; simultaneous evaluators must not
        # read a partially copied Kit config or icon.
        with NamedTemporaryFile(dir=apps_path, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            copy2(source, temporary)
            os.replace(temporary, apps_path / source.name)
        finally:
            temporary.unlink(missing_ok=True)
    eval_env["EXP_PATH"] = str(apps_path)

    # Reuse Isaac's official environment setup while retaining the evaluator
    # interpreter and Python packages.
    setup = isaac_path / "setup_python_env.sh"
    if not setup.is_file():
        raise FileNotFoundError(f"Isaac Sim Python setup is unavailable: {setup}")
    command = ["/bin/bash", "-c", 'source "$1"; env -0', "b1k2026-isaac-env", str(setup)]
    result = subprocess.run(command, env=eval_env, stdout=subprocess.PIPE, check=True)
    for item in result.stdout.split(b"\0"):
        if item and b"=" in item:
            key, value = item.split(b"=", 1)
            eval_env[key.decode()] = value.decode()
    eval_env["CARB_APP_PATH"] = str(isaac_path / "kit")
    eval_env["ISAAC_PATH"] = str(isaac_path)
    eval_env["EXP_PATH"] = str(apps_path)
    eval_env["LD_PRELOAD"] = str(isaac_path / "kit" / "libcarb.so")
