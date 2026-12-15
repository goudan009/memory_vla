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
VERSION_FOLDERS=tuple(sorted(FOLDER_VERSIONS))
REGISTERED_VERSIONS=tuple(FOLDER_VERSIONS[folder] for folder in VERSION_FOLDERS)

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
    available=profile in ("native","geometry")
    return {"version":version,"runtime_profile":profile,
            "launch_ready":available,
            "launch_reason":"subject to exact checkpoint and native preview" if available else "strict model-specific inference runtime acceptance pending"}


def validate_registered_training(version,request,device):
    """Dispatch the registered scientific recipe through one explicit hook table.

    Native base configuration still has its existing per-request validator.
    Unknown adapter profiles are rejected instead of falling back to V0.0.
    """
    hook=VERSION_SPECS[version]["training_validator"]
    if hook is None:
        if version!="V_0_0":
            raise ValueError("registered version requires an explicit training implementation")
        return False
    if hook=="geometry_submission":
        from benchmarks.b1k2026.training.geometry_submission import validate_recipe
        validate_recipe(request)
    elif hook=="v02_fk_submission":
        from benchmarks.b1k2026.training.v02_fk_submission import validate_recipe
        validate_recipe(dict(request,version=version),device=device)
    elif hook=="v03_visual_submission":
        from benchmarks.b1k2026.training.v03_visual_submission import validate_recipe
        validate_recipe(request,device=device)
    elif hook=="v04_lookahead_submission":
        from benchmarks.b1k2026.training.v04_lookahead_submission import validate_recipe
        validate_recipe(request,device=device)
    else:
        raise ValueError("registered training validator is not implemented: "+str(hook))
    return True
