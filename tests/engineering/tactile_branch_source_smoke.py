"""Offline test of the actual detached benchmark source helper."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.b1k2026.evaluation.benchmark_source import (
    BRANCH, SENSOR, REMOTE_REF, pin_source, checkout_worker, validate_source,
)

def git(root, *args):
    return subprocess.check_output(["git","-C",str(root),*args],stderr=subprocess.STDOUT).decode().strip()

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)/"repo"
    root.mkdir()
    git(root,"init","-b","main")
    git(root,"config","user.name","isolated-test")
    git(root,"config","user.email","isolated-test@example.invalid")
    target=root/SENSOR
    target.parent.mkdir(parents=True)
    target.write_text("main")
    git(root,"add",".")
    git(root,"commit","-m","base")
    original=git(root,"rev-parse","HEAD")
    git(root,"checkout","-b",BRANCH)
    target.write_text("branch")
    git(root,"commit","-am","sensor")
    commit=git(root,"rev-parse","HEAD")
    git(root,"checkout","main")
    git(root,"update-ref",REMOTE_REF,commit)
    source, hashes=pin_source(root,BRANCH,commit,[SENSOR])
    assert source["commit"]==commit
    assert hashes[SENSOR]==hashlib.sha256(b"branch").hexdigest()
    worker=checkout_worker(root,source,hashes)
    try:
        assert (worker/SENSOR).read_text()=="branch"
        assert git(root,"rev-parse","HEAD")==original
        assert target.read_text()=="main"
        assert git(worker,"rev-parse","HEAD")==commit
        bad=dict(source,sensor_sha256="0"*64)
        try:
            checkout_worker(root,bad,hashes)
        except ValueError:
            pass
        else:
            raise AssertionError("bad sensor hash accepted")
        try:
            validate_source("main",commit)
        except ValueError:
            pass
        else:
            raise AssertionError("unregistered branch accepted")
    finally:
        git(root,"worktree","remove","--force",str(worker))
print("PASS: pinned branch, source hash, detached checkout, main HEAD unchanged")
