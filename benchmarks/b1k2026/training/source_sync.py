"""Publish B1K-2026 source as immutable verified snapshots over existing SSH.

The old live directory is never written by this publisher. Scientific plans
are a separate metadata snapshot; changing them does not change code identity.
"""
import hashlib
import json
from pathlib import Path
import subprocess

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
        result=subprocess.run(["rsync","-rt","--timeout=30","--from0","--files-from=-",
            "-e","ssh -o BatchMode=yes -o ConnectTimeout=5","--",
            str(manager.root)+"/",manager.host+":"+stage+"/"],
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
