"""Fail-closed policy for the fixed Task40 Train002 gradient diagnostic.

No mount or executable path comes from an MCP request. The operator pins
the reviewed source commit and the A100 mount manifest out of band.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat

DATA_ID = "task40_train002_gradient"
ENTRY = "tests/engineering/task40_train002_gradient_audit.py"
ARTIFACT = "train002_gradient_audit.json"
CONFIG = "/etc/memory-vla/train002-gradient-v1.json"
POLICY = "/etc/memory-vla/train002-gradient-policy-v1.json"
CHECKPOINT_SHA256 = "82d2ddc23d8da2e085100fc58dbd6c69b1726f73e6db66cd913da98153c20684"
DATA_SHA256 = "535e06e685a67ce333e70eeacc9590d1ff70fae9842fa41c78eaa1654cc4cf13"
RUN = "/nvme3/projects/memory_vla/Output/B1k2026/v0/v04/train002"
QNEXT = "/nvme3/datasets/b1k2026-task40-realized-qnext-v001"
NATIVE = "/nvme3/datasets/b1k2026-v0_0-task40-a100"
CHECKPOINT_FILES = (
    "b1k2026_training.json", "checkpoint_manifest.json", "config.json",
    "model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors", "model.safetensors.index.json",
    "processor_config.json", "statistics.json", "embodiment_id.json",
)


def plan_identity(branch, commit, tests, profile, script, args, artifacts,
                  timeout, background, split, gpu_index):
    try:
        policy_path=Path(POLICY)
        st=policy_path.lstat()
        if (policy_path.resolve(strict=True)!=policy_path or not stat.S_ISREG(st.st_mode)
                or st.st_uid!=0 or st.st_mode & 0o022 or st.st_size>4096):
            raise ValueError("Train002 policy must be operator-owned")
        policy=json.loads(policy_path.read_bytes())
        if not isinstance(policy,dict) or set(policy)!={"branch","commit","bindings_sha256"}:
            raise ValueError("invalid Train002 operator policy")
        authorized,bindings=policy["commit"],policy["bindings_sha256"]
    except FileNotFoundError as exc:
        raise ValueError("Train002 read-only diagnostic is not provisioned") from exc
    if (not isinstance(authorized,str) or not isinstance(bindings,str)
            or not re.fullmatch(r"[0-9a-f]{40}",authorized) or not re.fullmatch(r"[0-9a-f]{64}",bindings)):
        raise ValueError("Train002 read-only diagnostic is not provisioned")
    if (branch != policy["branch"] or commit != authorized or tests is not None
            or profile != "a100_repo_cpu" or script != ENTRY
            or args not in (["--windows","1"],["--windows","24"])
            or artifacts != [ARTIFACT] or type(timeout) is not int
            or not 1 <= timeout <= 300 or background is not True
            or split != "validation" or gpu_index is not None):
        raise ValueError("Train002 mount requires the fixed reviewed CPU recipe")
    return {"data_id":DATA_ID, "split":"validation", "manifest_sha256":DATA_SHA256,
            "checkpoint_sha256":CHECKPOINT_SHA256, "bindings_sha256":bindings}


def a100_read_only_mounts(identity):
    # Runs in the trusted remote launcher. Bind the fixed tree below /inputs
    # only; never mount a checkpoint directory with optimizer/pickle files.
    cfg_path=Path(CONFIG)
    st=cfg_path.lstat()
    if (cfg_path.resolve(strict=True) != cfg_path or not stat.S_ISREG(st.st_mode)
            or st.st_uid != 0 or st.st_mode & 0o022 or st.st_size > 8192):
        raise ValueError("Train002 A100 binding manifest not operator-owned")
    raw=cfg_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != identity["bindings_sha256"]:
        raise ValueError("Train002 A100 binding manifest changed")
    cfg=json.loads(raw)
    extra={
        "upstream":("/inputs/gr00t/upstream","/nvme3/projects/GR00T",True),
        "overlay":("/inputs/gr00t/overlay","/nvme3/projects",True),
        "geometry":("/inputs/train002/geometry-manifest.json","/nvme3/projects/memory_vla/outputs",False),
        "urdf":("/inputs/train002/r1pro.urdf","/nvme3",False),
        "usd":("/inputs/train002/r1pro.usd","/nvme3",False),
        "camera_intrinsics":("/inputs/train002/camera-intrinsics.json","/nvme3/projects/memory_vla/outputs",False),
        "cosmos_cache":("/inputs/hf/models--nvidia--Cosmos-Reason2-2B","/nvme3",True),
    }
    if not isinstance(cfg,dict) or set(cfg) != set(extra):
        raise ValueError("invalid Train002 A100 binding keys")
    bindings = []
    for name,(target,scope,is_dir) in extra.items():
        val = cfg[name]
        if not isinstance(val,str):
            raise ValueError("invalid Train002 A100 binding")
        p=Path(val)
        root=Path(scope)
        if not p.is_absolute() or p == root or not p.is_relative_to(root):
            raise ValueError("Train002 A100 binding outside its registered scope")
        if name == "cosmos_cache" and p.name != "models--nvidia--Cosmos-Reason2-2B":
            raise ValueError("Train002 offline cache must be a single registered model")
        bindings.append((p,target,is_dir))
    for f in CHECKPOINT_FILES:
        bindings.append((Path(RUN)/"step020000/checkpoint"/f,"/inputs/train002/checkpoint/"+f,False))
    for f,target in (("job.json","job.json"),("v04_lookahead_spec.json","spec.json"),
                     ("v04_lookahead_calibration.json","v04_lookahead_calibration.json")):
        bindings.append((Path(RUN)/f,"/inputs/train002/"+target,False))
    manifest=Path(QNEXT)/"data_manifest.json"
    if (manifest.resolve(strict=True)!=manifest or not manifest.is_file()
            or manifest.stat().st_size>16*1024*1024
            or hashlib.sha256(manifest.read_bytes()).hexdigest()!=DATA_SHA256):
        raise ValueError("Train002 dataset manifest is not the pinned version")
    bindings += [(manifest,"/inputs/train002/manifest.json",False),
                 (Path(QNEXT)/"validation","/inputs/task40/qnext",True),
                 (Path(NATIVE)/"validation","/inputs/task40/native",True)]
    # The pinned original FK code reads only these audited statistic receipts
    # from the canonical paths; never mount the training view itself.
    for name in ("data_manifest.json","a100-acceptance.json",
                 "train/meta/stats.json","train/meta/relative_stats.json"):
        p=Path(QNEXT)/name
        bindings.append((p,str(p),False))
    p=Path(NATIVE)/"data_manifest.json"
    bindings.append((p,str(p),False))
    argv=["--dir","/inputs","--setenv","HF_HUB_CACHE","/inputs/hf",
          "--setenv","HF_HUB_OFFLINE","1","--setenv","TRANSFORMERS_OFFLINE","1"]
    for p,target,is_dir in bindings:
        if p.resolve(strict=True)!=p or not (p.is_dir() if is_dir else p.is_file()):
            raise ValueError("Train002 registered input unavailable or redirected: "+target)
        argv += ["--ro-bind",str(p),target]
    return argv
