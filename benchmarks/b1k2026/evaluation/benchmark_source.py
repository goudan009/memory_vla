"""Pin and isolate the opt-in B1K2026 tactile benchmark worker.

Only the explicitly registered research branch is accepted. Never checkout or
switch the live project; a detached Git worktree supplies code while the
registered main-project asset/data directories stay unchanged.
"""
import atexit
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

BRANCH = "feature/tactile"
SENSOR = "benchmarks/b1k2026/evaluation/flexoelectric.py"
SCHEMA = "b1k_flexoelectric_patch_v1"
REMOTE_REF = "refs/remotes/origin/" + BRANCH


def _git(root, *args, timeout=30):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")
    try:
        result = subprocess.run(["git", "-C", str(root), *args],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
            timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("benchmark source git operation unavailable: " + args[0]) from exc
    if result.returncode:
        # Do not include remote URLs or credentials in API error responses.
        raise ValueError(f"benchmark source git {args[0]} failed (exit {result.returncode})")
    return result.stdout


def validate_source(branch, commit):
    if branch != BRANCH or not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("benchmark source requires feature/tactile and exact full commit SHA")


def pin_source(root, branch, commit, paths):
    validate_source(branch, commit)
    try:
        cached = _git(root, "rev-parse", "--verify", REMOTE_REF).decode().strip()
    except ValueError:
        cached = None
    if cached != commit:
        _git(root, "fetch", "--no-tags", "--no-recurse-submodules", "origin",
             "+refs/heads/" + BRANCH + ":" + REMOTE_REF, timeout=90)
    if _git(root, "rev-parse", "--verify", REMOTE_REF).decode().strip() != commit:
        raise ValueError("benchmark branch head changed; preview exact new commit")
    def sha(path):
        return hashlib.sha256(_git(root, "show", commit + ":" + path)).hexdigest()
    hashes = {path: sha(path) for path in paths}
    return dict(branch=branch, commit=commit, sensor_schema=SCHEMA,
                sensor_sha256=sha(SENSOR), scope="stage_worker"), hashes


def checkout_worker(root, source, hashes):
    """Materialize exactly the pinned source, without modifying main HEAD."""
    root = Path(root).resolve(strict=True)
    validate_source(source.get("branch"), source.get("commit"))
    commit = source["commit"]
    if source.get("sensor_schema") != SCHEMA or source.get("scope") != "stage_worker":
        raise ValueError("invalid benchmark worker identity")
    directory = Path(tempfile.mkdtemp(prefix="b1k-tactile-"))
    def cleanup():
        try:
            _git(root, "worktree", "remove", "--force", str(directory), timeout=45)
        except ValueError:
            # Never recursively delete an unverified worktree path.
            try:
                directory.rmdir()
            except OSError:
                pass
    atexit.register(cleanup)
    try:
        _git(root, "worktree", "add", "--detach", str(directory), commit, timeout=120)
        if _git(directory, "rev-parse", "HEAD").decode().strip() != commit:
            raise ValueError("detached benchmark HEAD mismatch")
        for path, expected in {**hashes, SENSOR:source["sensor_sha256"]}.items():
            candidate = (directory / path).resolve(strict=True)
            if not candidate.is_relative_to(directory) or not candidate.is_file():
                raise ValueError("benchmark worker file outside detached source")
            if hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
                raise ValueError("detached benchmark source hash mismatch: " + path)
        return directory
    except Exception:
        cleanup()
        atexit.unregister(cleanup)
        raise
