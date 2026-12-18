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
COSMOS_CACHE = "/nvme3/models/.hf-cache/hub/models--nvidia--Cosmos-Reason2-2B"
COSMOS_MODEL = "/nvme3/models/Cosmos-Reason2-2B"
COSMOS_REVISION = "9ce19a195e423419c349abfc86fd07178b230561"
VALIDATION_VIDEO_SOURCE = "/nvme3/datasets/b1k2026-task0-task40"
VALIDATION_VIDEOS = (
    "videos/observation.rgb.left_realsense_link_camera_0/chunk-040/file-002.mp4",
    "videos/observation.rgb.right_realsense_link_camera_0/chunk-040/file-003.mp4",
    "videos/observation.rgb.right_realsense_link_camera_0/chunk-040/file-004.mp4",
    "videos/observation.rgb.zed_link_camera_0/chunk-040/file-005.mp4",
)
COSMOS_FILES = ("chat_template.json", "config.json", "generation_config.json",
                "merges.txt", "model.safetensors", "preprocessor_config.json",
                "tokenizer.json", "tokenizer_config.json",
                "video_preprocessor_config.json", "vocab.json")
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
        raise ValueError("Train002 read-only diagnostic is not provisioned on 4090: missing administrator policy") from exc
    if (not isinstance(authorized,str) or not isinstance(bindings,str)
            or not re.fullmatch(r"[0-9a-f]{40}",authorized) or not re.fullmatch(r"[0-9a-f]{64}",bindings)):
        raise ValueError("Train002 4090 administrator policy has invalid commit or binding digest")
    if (branch != policy["branch"] or commit != authorized or tests is not None
            or profile != "a100_repo_cpu" or script != ENTRY
            or args not in (["--windows","1"],["--windows","24"])
            or artifacts != [ARTIFACT] or type(timeout) is not int
            or not 1 <= timeout <= 300 or background is not True
            or split != "validation" or gpu_index is not None):
        raise ValueError("Train002 mount requires the fixed reviewed CPU recipe")
    return {"data_id":DATA_ID, "split":"validation", "manifest_sha256":DATA_SHA256,
            "checkpoint_sha256":CHECKPOINT_SHA256, "bindings_sha256":bindings}


def cosmos_bindings(cache):
    # Only the deployed pinned snapshot and exact offline dependency. Its
    # absolute link target must exist at the same path inside the namespace.
    cache=Path(cache)
    model=Path(COSMOS_MODEL)
    wanted_cache=Path(COSMOS_CACHE)
    if (cache != wanted_cache or cache.resolve(strict=True) != cache
            or model.resolve(strict=True) != model or not model.is_dir()):
        raise ValueError("Train002 A100 offline Cosmos model/cache missing or redirected")
    ref=cache/"refs/main"
    snapshot=cache/"snapshots"/COSMOS_REVISION
    if (ref.resolve(strict=True)!=ref or not ref.is_file() or ref.stat().st_size>64
            or ref.read_text().strip()!=COSMOS_REVISION
            or not snapshot.is_symlink() or snapshot.readlink()!=model
            or snapshot.resolve(strict=True)!=model):
        raise ValueError("Train002 A100 offline Cosmos snapshot changed")
    target="/inputs/hf/"+cache.name
    mounts=[(ref,target+"/refs/main",False)]
    for name in COSMOS_FILES:
        source=model/name
        if source.resolve(strict=True)!=source or not source.is_file():
            raise ValueError("Train002 A100 offline Cosmos asset missing or redirected: "+name)
        # Present the same file by revision and canonical local name.
        mounts.extend(((source,target+"/snapshots/"+COSMOS_REVISION+"/"+name,False),
                       (source,str(source),False)))
    return mounts


def validation_video_bindings(qnext, manifest):
    # The certified qnext validation view uses absolute links to four MP4s.
    # Bind those exact regular files at canonical names, never the parent tree.
    validation=Path(qnext)/"validation"
    source_root=Path(VALIDATION_VIDEO_SOURCE)
    expected={rel:str(source_root/rel) for rel in VALIDATION_VIDEOS}
    if manifest.get("views",{}).get("validation",{}).get("videos")!=expected:
        raise ValueError("Train002 certified validation video manifest changed")
    directories={}
    for rel in VALIDATION_VIDEOS:
        item=Path(rel)
        for parent in item.parents:
            if parent!=Path("."):
                dirs=directories.setdefault(parent,set())
                dirs.add(item.relative_to(parent).parts[0])
    for rel,names in directories.items():
        path=validation/rel
        if (path.resolve(strict=True)!=path or not path.is_dir()
                or {p.name for p in path.iterdir()}!=names):
            raise ValueError("Train002 validation video inventory changed: "+str(rel))
    binds=[]
    for rel,target in expected.items():
        link=validation/rel
        source=Path(target)
        if (not link.is_symlink() or link.readlink()!=source
                or not source.is_file() or source.resolve(strict=True)!=source):
            raise ValueError("Train002 validation video missing or redirected: "+rel)
        binds.append((source,target,False))
    return binds


def train002_decode_env():
    # Verified in the A100 CPU sandbox: system FFmpeg 4 uses these already
    # mounted, fixed BLAS/LAPACK directories. Do not bind /etc/alternatives.
    return ["--setenv","LD_LIBRARY_PATH",
            "/usr/lib/x86_64-linux-gnu/blas:/usr/lib/x86_64-linux-gnu/lapack"]


def a100_read_only_mounts(identity):
    # Runs in the trusted remote launcher. Bind the fixed tree below /inputs
    # only; never mount a checkpoint directory with optimizer/pickle files.
    cfg_path=Path(CONFIG)
    try:
        st=cfg_path.lstat()
    except FileNotFoundError as exc:
        raise ValueError("Train002 A100 administrator binding manifest is missing") from exc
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
        if name == "cosmos_cache":
            bindings.extend(cosmos_bindings(p))
        else:
            bindings.append((p,target,is_dir))
    for f in CHECKPOINT_FILES:
        bindings.append((Path(RUN)/"step020000/checkpoint"/f,"/inputs/train002/checkpoint/"+f,False))
    for f,target in (("job.json","job.json"),("v04_lookahead_spec.json","spec.json"),
                     ("v04_lookahead_calibration.json","v04_lookahead_calibration.json")):
        bindings.append((Path(RUN)/f,"/inputs/train002/"+target,False))
    manifest=Path(QNEXT)/"data_manifest.json"
    if (manifest.resolve(strict=True)!=manifest or not manifest.is_file()
            or manifest.stat().st_size>16*1024*1024):
        raise ValueError("Train002 dataset manifest is unavailable")
    raw_manifest=manifest.read_bytes()
    if hashlib.sha256(raw_manifest).hexdigest()!=DATA_SHA256:
        raise ValueError("Train002 dataset manifest is not the pinned version")
    bindings.extend(validation_video_bindings(Path(QNEXT),json.loads(raw_manifest)))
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
    return argv + train002_decode_env()
