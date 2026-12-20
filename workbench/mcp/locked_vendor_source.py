"""Offline materialization of the original 206-file Isaac-GR00T N1.6 subset.

Provide Git objects for the pinned public commit using --upstream-checkout.
Do this once before deploying a source bundle that uses the vendored path.
The Workbench reader only reads an already materialized and verified cache.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tempfile

VENDOR = "third_party/Isaac-GR00T"
LOCK = "third_party/isaac_groot_n16.lock.json"
PATCH = "third_party/isaac_groot_n16.patch"
LOCK_SHA256 = "e5b07753acb25b6e3ef6c263026e58364295f620b0df66350051e2ce0f0c3871"
REVISION = "9b37aa1ce69c73c6d165233fa88128283bba4508"
HISTORICAL_TREE = "60013750d8d80dd27b87cbea5d62de22dda56f63"
PROJECT = Path(__file__).resolve().parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def regular(path):
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        raise ValueError("missing or redirected locked dependency member: " + str(path.name))
    return path


def read_lock(project):
    data = regular(project / LOCK).read_bytes()
    if sha(data) != LOCK_SHA256:
        raise ValueError("Isaac-GR00T lock does not match the reviewed snapshot")
    lock = json.loads(data)
    if (lock["schema"] != 1 or lock["revision"] != REVISION or
            lock["original_tree"] != HISTORICAL_TREE or len(lock["files"]) != 206):
        raise ValueError("unexpected Isaac-GR00T revision or manifest")
    for name, (mode, digest, size) in lock["files"].items():
        parts = PurePosixPath(name).parts
        if (not re.fullmatch(r"[a-zA-Z0-9_. /-]+", name) or not parts
                or any(p in ("..", ".", "/") for p in parts)
                or "/".join(parts) != name
                or mode not in ("100644", "100755")
                or re.fullmatch(r"[0-9a-f]{64}",digest) is None
                or type(size) is not int or not 0<=size<=32*1024*1024):
            raise ValueError("unsafe locked dependency member")
    return lock


def verified_payloads(target, lock, *, python_only=False):
    """Validate every approved member; only return exact selected bytes."""
    if target.is_symlink() or not target.is_dir() or target.resolve() != target:
        raise ValueError("pinned Isaac-GR00T is not prepared; use the offline locked dependency installer")
    payloads = {}
    for name, (mode, digest, size) in lock["files"].items():
        f = regular(target / name)
        info = f.stat()
        if (info.st_size != size or bool(info.st_mode & stat.S_IXUSR) != (mode == "100755")):
            raise ValueError("locked Isaac-GR00T member size or executable bit changed: " + name)
        data = f.read_bytes()
        if sha(data) != digest:
            raise ValueError("locked Isaac-GR00T member digest changed: " + name)
        if not python_only or name.endswith(".py"):
            payloads[name] = data
    return payloads


def git_env():
    env = {k:v for k,v in os.environ.items() if k not in {
        "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"}}
    return dict(env,GIT_NO_LAZY_FETCH="1",GIT_NO_REPLACE_OBJECTS="1",
                GIT_TERMINAL_PROMPT="0",GIT_OPTIONAL_LOCKS="0")


def upstream_blobs(checkout, names, *, revision=REVISION):
    if revision not in (REVISION,HISTORICAL_TREE):
        raise ValueError("invalid fixed dependency revision")
    inputs = "".join(f"{revision}:{name}\n" for name in names).encode("ascii")
    raw = subprocess.check_output(
        ["git","-c","core.hooksPath=/dev/null","-c","protocol.allow=never",
         "-c","protocol.file.allow=never","-c","protocol.http.allow=never","-c","protocol.https.allow=never",
         "-c","protocol.ssh.allow=never","-C",str(checkout),"cat-file","--batch"],
        env=git_env(),input=inputs,timeout=45,stderr=subprocess.DEVNULL)
    if len(raw) > 64*1024*1024:
        raise ValueError("locked external source unexpectedly large")
    offset = 0
    for name in names:
        end = raw.find(b"\n", offset)
        header = raw[offset:end].split(b" ")
        if (end<offset or len(header)!=3 or header[1]!=b"blob"
                or not header[2].isdigit()):
            raise ValueError("pinned upstream file unavailable: " + name)
        size = int(header[2])
        start = end+1
        offset = start+size+1
        if raw[start+size:offset] != b"\n":
            raise ValueError("incomplete pinned upstream object")
        yield name, raw[start:start+size]
    if offset != len(raw):
        raise ValueError("unexpected pinned upstream object stream")


def historical_python_payloads(work, lock):
    """Read the exact old vendored tree from Git objects already available."""
    try:
        output={}
        for name,data in upstream_blobs(work,lock["files"],revision=HISTORICAL_TREE):
            _,digest,size=lock["files"][name]
            if len(data)!=size or sha(data)!=digest:
                raise ValueError("locked historical Git object changed: "+name)
            if name.endswith(".py"):
                output[name]=data
        return output
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        raise ValueError("pinned Isaac-GR00T is not prepared and the exact historical tree is not "
                         "available offline; use the offline locked dependency installer") from exc


def restore(project, upstream_checkout=None, *, verify_only=False):
    project = Path(project).resolve(strict=True)
    lock = read_lock(project)
    target = project / VENDOR
    if target.exists() or target.is_symlink() or verify_only:
        return len(verified_payloads(target,lock))
    if upstream_checkout is None:
        raise ValueError("offline pinned upstream Git checkout is required")
    patch = regular(project / PATCH).read_bytes()
    if sha(patch) != lock["patch_sha256"]:
        raise ValueError("reviewed Isaac-GR00T compatibility patch changed")
    checkout = Path(upstream_checkout).resolve(strict=True)
    guard = target.parent / ".isaac-groot-restore-lock"
    with guard.open("x"):
        try:
            # Atomically publish the fixed historical path; no partial source
            # can be accepted by a Workbench process or concurrent installer.
            if target.exists() or target.is_symlink():
                return len(verified_payloads(target,lock))
            with tempfile.TemporaryDirectory(dir=target.parent, prefix=".isaac-groot-restore-") as tmp:
                stage = Path(tmp) / "source"
                stage.mkdir()
                for name,data in upstream_blobs(checkout, lock["files"]):
                    f = stage / name
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(data)
                    f.chmod(int(lock["files"][name][0][-3:],8))
                subprocess.run(["git","-c","core.hooksPath=/dev/null","apply","--unidiff-zero","--whitespace=nowarn","-"],
                               input=patch, cwd=stage, env=dict(git_env(), GIT_CEILING_DIRECTORIES=tmp),
                               check=True,timeout=20)
                count = len(verified_payloads(stage,lock))
                if target.exists() or target.is_symlink():
                    raise ValueError("dependency destination changed during verification")
                stage.rename(target)
                return count
        finally:
            guard.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-checkout",type=Path)
    parser.add_argument("--verify-only",action="store_true")
    args = parser.parse_args()
    print(f"{restore(PROJECT,args.upstream_checkout,verify_only=args.verify_only)} exact Isaac-GR00T files verified")


if __name__ == "__main__":
    main()
