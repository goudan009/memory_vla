"""Publish B1K-2026 source as immutable verified snapshots over existing SSH.

The old live directory is never written by this publisher. Scientific plans
are a separate metadata snapshot; changing them does not change code identity.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import re
import tempfile
from contextlib import contextmanager

# Dependency closure for native remote benchmark startup and terminal reports.
# Both packages eagerly import their public helpers; keep this list shared by
# committed and legacy snapshot paths.
FIXED_SOURCE_FILES = (
    "benchmarks/__init__.py", "workbench/__init__.py",
    "workbench/jobs/__init__.py", "train/run_identity.py",
    "workbench/jobs/training_queue.py", "workbench/jobs/benchmarks.py",
    "workbench/jobs/benchmark_worker.py",
    "workbench/experiments/__init__.py", "workbench/experiments/catalog.py",
    "workbench/experiments/submissions.py",
    "workbench/artifacts/__init__.py", "workbench/artifacts/annotations.py",
    "workbench/artifacts/checkpoint_notes.py", "workbench/artifacts/evidence_store.py",
    "workbench/artifacts/grouped_offline_screen.py", "workbench/artifacts/failure_timeline.py",
)

REMOTE = r'''
import fcntl, hashlib, json, os, shutil, tempfile
from pathlib import Path
root=Path(ROOT)
if not root.is_absolute() or root.resolve()!=root:
    raise ValueError("invalid snapshot root")
root.mkdir(parents=True,exist_ok=True)
target=root/MANIFEST["digest"]
def verify(path):
    if path.resolve()!=path or not path.is_dir():
        raise ValueError("invalid immutable snapshot directory")
    for name,sha in MANIFEST["files"].items():
        p=path/name
        if p.resolve()!=p or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
            raise ValueError("snapshot file mismatch: "+name)
    marker=path/"web_source_manifest.json"
    if marker.is_symlink() or not marker.is_file():
        raise ValueError("snapshot manifest missing")
    old=json.loads(marker.read_text())
    if old["digest"]!=MANIFEST["digest"] or old["files"]!=MANIFEST["files"]:
        raise ValueError("snapshot manifest mismatch")
with (root/".publish.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if ACTION=="prepare":
        if target.exists() or target.is_symlink():
            verify(target)
            print(json.dumps(dict(path=str(target),existing=True)))
        else:
            stage=Path(tempfile.mkdtemp(prefix=".incoming-",dir=root))
            print(json.dumps(dict(path=str(stage),existing=False)))
    elif ACTION=="publish":
        stage=Path(STAGE)
        if stage.parent!=root or not stage.name.startswith(".incoming-") or stage.resolve()!=stage:
            raise ValueError("invalid staging directory")
        marker=stage/"web_source_manifest.json"
        if marker.exists() or marker.is_symlink():
            raise ValueError("unexpected staging marker")
        marker.write_text(json.dumps(MANIFEST,sort_keys=True))
        verify(stage)
        if target.exists() or target.is_symlink():
            verify(target)
            shutil.rmtree(stage)
        else:
            os.rename(stage,target)
        print(json.dumps(dict(path=str(target),existing=True)))
    elif ACTION=="discard":
        stage=Path(STAGE)
        if stage.parent!=root or not stage.name.startswith(".incoming-") or stage.resolve()!=stage:
            raise ValueError("invalid staging directory")
        if stage.is_dir():
            shutil.rmtree(stage)
        print("{}")
    else:
        raise ValueError("invalid snapshot action")
'''


def file_manifest(root,paths):
    root=Path(root).resolve()
    hashes={}
    for path in sorted(set(paths)):
        p=Path(path)
        if p.is_symlink() or p.resolve()!=p or not p.is_file() or not p.is_relative_to(root):
            raise ValueError("invalid source file: "+str(p))
        name=p.relative_to(root).as_posix()
        hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    if not hashes:
        raise ValueError("empty snapshot manifest")
    return dict(digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
                files=hashes,local_source=str(root))


@contextmanager
def committed_source(root, expected_commit=None):
    """Materialize only registered regular tracked source blobs from a pinned commit.

    No checkout, stash, index mutation, or working-tree file reads. Metadata is
    deliberately separate. The temporary source survives until publish completes.
    """
    root = Path(root).resolve(strict=True)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], timeout=60)
    commit = (expected_commit if expected_commit is not None
              else git("rev-parse", "HEAD").decode().strip())
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("full commit SHA required for source deployment")
    if git("rev-parse", commit+"^{commit}").decode().strip() != commit:
        raise ValueError("deployment SHA is not a commit")
    fixed = set(FIXED_SOURCE_FILES)
    prefixes = ("src/v1_2_groot_baseline/", "benchmarks/b1k2026/")
    records = git("ls-tree", "-r", "-z", commit, "--", *prefixes, *sorted(fixed))
    selected = {}
    for row in records.split(b"\0"):
        if not row:
            continue
        meta, raw_name = row.split(b"\t", 1)
        mode, kind, oid = meta.decode("ascii").split()
        name = raw_name.decode("utf-8")
        if name not in fixed and not (name.startswith(prefixes) and name.endswith(".py")):
            continue
        if any(part in (".", "..", ".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache")
               for part in Path(name).parts):
            continue
        if mode not in ("100644", "100755") or kind != "blob":
            raise ValueError("non-regular committed source: " + name)
        selected[name] = oid
    if not fixed.issubset(selected):
        raise ValueError("committed deployment source missing required files")
    with tempfile.TemporaryDirectory(prefix="b1k2026-committed-") as directory:
        stage = Path(directory)
        # Batch read Git objects. Neither Git attributes nor dirty filters can
        # change the bytes; do not use checkout/archive export-subst.
        ordered = sorted(selected)
        proc = subprocess.run(["git", "-C", str(root), "cat-file", "--batch"],
            input=("".join(selected[name]+"\n" for name in ordered)).encode(),
            capture_output=True, timeout=120, check=True)
        import io
        stream = io.BytesIO(proc.stdout)
        for name in ordered:
            header = stream.readline().decode("ascii").split()
            if len(header) != 3 or header[:2] != [selected[name], "blob"]:
                raise ValueError("Git blob identity mismatch: " + name)
            size = int(header[2])
            data = stream.read(size)
            if len(data) != size or stream.read(1) != b"\n":
                raise ValueError("truncated Git blob: " + name)
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if stream.read(1):
            raise ValueError("unexpected Git blob data")
        manifest = file_manifest(stage, [stage / name for name in ordered])
        manifest["source_commit"] = commit
        yield manifest


def publish(manager, manifest, root):
    """Prepare, copy listed files, verify and atomically publish; never overwrite."""
    def rpc(action, stage=None):
        code="\n".join(k+"="+repr(v) for k,v in dict(
            ROOT=str(root),MANIFEST=manifest,ACTION=action,STAGE=stage).items())+"\n"+REMOTE
        return json.loads(manager._ssh("python3 -",code,timeout=180))
    prepared=rpc("prepare")
    if prepared["existing"]:
        return prepared["path"]
    stage=prepared["path"]
    try:
        result=subprocess.run(["rsync","-a","--timeout=30","--from0","--files-from=-",
            "-e","ssh -o BatchMode=yes -o ConnectTimeout=5","--",
            str(manifest["local_source"])+"/",manager.host+":"+stage+"/"],
            input=("\0".join(manifest["files"])+"\0").encode(),
            capture_output=True,timeout=180)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace")[-2000:])
        # Remote verification catches a local file changing during copy. The
        # immutable published snapshot still identifies the exact old bytes.
        return rpc("publish",stage)["path"]
    except Exception:
        try:
            rpc("discard",stage)
        except Exception:
            pass
        raise
