"""Prepare a single pinned official raw-data resource; no direct downloads.

The existing Workbench download manager performs all network file transfers.
This CLI only resolves HF file metadata and writes a manifest/recipe template.
"""
import argparse
import json
from pathlib import Path
import re

REPO="behavior-1k/2026-challenge-rawdata"
FILE="task-0040/episode_00402800.hdf5"
RESOURCE="task040-official-raw-8180"
MANIFEST="outputs/b1k2026-stage-audit-task040/official-raw-manifest.json"
TARGET=Path("/nvme3/datasets/b1k2026-stage-raw-probe")


def make_manifest(revision, path, size, sha):
    if path!=FILE or not re.fullmatch(r"[a-f0-9]{40}",revision or ""):
        raise ValueError("exact official single-file revision required")
    if type(size) is not int or size<=0 or not re.fullmatch(r"[a-f0-9]{64}",sha or ""):
        raise ValueError("official LFS SHA256 and file size required")
    return {"resources":[dict(name=RESOURCE,repo=REPO,repo_type="dataset",
        revision=revision,files=[dict(path=path,bytes=size,sha256=sha)])]}


def resolve_manifest():
    from huggingface_hub import HfApi
    api=HfApi()
    rev=api.repo_info(REPO,repo_type="dataset").sha
    matches=api.get_paths_info(REPO,[FILE],repo_type="dataset",revision=rev)
    if len(matches)!=1 or matches[0].path!=FILE:
        raise ValueError("official path not found; verify actual 2026 raw episode mapping, do not guess")
    row=matches[0]
    lfs=row.lfs
    if lfs is None:
        raise ValueError("official LFS metadata unavailable; stop, no unpinned download")
    return make_manifest(rev,row.path,row.size,lfs.sha256)


def source(project, row):
    from workbench.resources.downloads import verify
    from benchmarks.b1k2026.data.manifest import digest
    m=Path(project)/MANIFEST
    data=json.loads(m.read_text())
    resources=data["resources"]
    if len(resources)!=1:
        raise ValueError("single official resource required")
    res=resources[0]
    if len(res["files"])!=1:
        raise ValueError("single official HDF5 required")
    f=res["files"][0]
    if data!=make_manifest(res["revision"],f["path"],f["bytes"],f["sha256"]):
        raise ValueError("unexpected official resource manifest")
    if row["source_episode_id"]!=8180 or row["raw_episode_id"]!=402800:
        raise ValueError("official raw file is pinned to held-out 8180")
    old=Path(row["raw_path"])
    if digest(old)!=row["raw_sha256"]:
        raise ValueError("original audit raw source changed")
    reuse=(row["raw_sha256"]==f["sha256"])
    candidate=old if reuse else TARGET/FILE
    verify(candidate,f)
    return dict(repo=REPO,revision=res["revision"],path=str(candidate),sha256=f["sha256"],
        bytes=f["bytes"],manifest_sha256=digest(m),same_as_audited_raw=reuse)


def verify_source(spec, project):
    if source(project,spec["requests"]["requests"][0])!=spec["official_source"]:
        raise ValueError("official raw source changed after preview")


def matching_group(candidate, original, original_group):
    """Match exact actions, not just file name or episode length."""
    import h5py
    import numpy as np
    with h5py.File(original,"r") as old, h5py.File(candidate,"r") as new:
        reference=old["data"][original_group]["action"][:]
        found=[]
        for name,g in new["data"].items():
            if not name.startswith("demo_") or "action" not in g:
                continue
            if (g["action"].shape==reference.shape and g["action"].dtype==reference.dtype
                    and np.array_equal(g["action"][:],reference)):
                if len(g["state"])!=len(reference)+1 or len(g["state_size"])!=len(g["state"]):
                    raise ValueError("official matched demo state/action convention changed")
                found.append(name)
        if len(found)!=1:
            raise ValueError("expected exactly one official demo matching audited actions")
        return found[0]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument("--download-python",required=True,type=Path)
    p.add_argument("--write",action="store_true",help="write metadata manifest only; does not download")
    a=p.parse_args()
    value=resolve_manifest()
    path=a.project/MANIFEST
    if not a.download_python.is_absolute() or not a.download_python.is_file():
        raise ValueError("existing registered download Python required")
    if a.write:
        if path.is_symlink() or (path.exists() and json.loads(path.read_text())!=value):
            raise ValueError("manifest already exists with different metadata; explicit resource revision required")
        if not path.exists():
            with path.open("x",encoding="utf-8") as f:
                json.dump(value,f,indent=2)
    registry=json.loads((a.project/"outputs/b1k2026_stage_registry/task040.json").read_text())
    from benchmarks.b1k2026.evaluation.snapshot_requests import requests
    row=requests(registry,[8180])["requests"][0]
    resource=value["resources"][0]
    print(json.dumps(dict(manifest=str(path),metadata=value,
        existing_raw_sha256=row["raw_sha256"],
        reuse_existing=resource["files"][0]["sha256"]==row["raw_sha256"],
        recipe=dict(id=RESOURCE,host="4090",kind="dataset",manifest=MANIFEST,
            resource=RESOURCE,root=str(TARGET.parent),target=str(TARGET),python=str(a.download_python))),
        ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
