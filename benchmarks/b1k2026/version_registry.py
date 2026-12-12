"""Shared B1K-2026 version routing. Registration is not scientific authorization.

Each version declares its artifact namespace and model-specific runtime.
Do not discover executable versions by scanning arbitrary directories.
"""
from pathlib import Path

from train.run_identity import MODEL_VERSIONS

VERSION_SPECS={
    version:{"folder":spec["artifact_folder"],"training_validator":spec["training_validator"],"runtime":spec["runtime"]}
    for version,spec in MODEL_VERSIONS.items() if spec["backend"]=="b1k2026"
}
if len({s["folder"] for s in VERSION_SPECS.values()})!=len(VERSION_SPECS):
    raise ValueError("duplicate model artifact namespace")
FOLDER_VERSIONS={spec["folder"]:version for version,spec in VERSION_SPECS.items()}
VERSION_FOLDERS=tuple(FOLDER_VERSIONS)
REGISTERED_VERSIONS=tuple(VERSION_SPECS)

def version_folder(version):
    try:
        return VERSION_SPECS[version]["folder"]
    except KeyError:
        raise ValueError("unregistered B1K-2026 model version: "+str(version)) from None

def version_roots(project):
    root=Path(project)/"Output/B1k2026/v0"
    return tuple(root/folder for folder in VERSION_FOLDERS)

def runtime_profile(version):
    try:
        return VERSION_SPECS[version]["runtime"]
    except KeyError:
        raise ValueError("unregistered B1K-2026 runtime") from None

def catalog_status(version):
    profile=runtime_profile(version)
    return {"version":version,"runtime_profile":profile,
            "launch_ready":profile!="visual_pending",
            "launch_reason":"V0.3 strict real-observation inference acceptance pending" if profile=="visual_pending" else "subject to exact checkpoint and native preview"}
