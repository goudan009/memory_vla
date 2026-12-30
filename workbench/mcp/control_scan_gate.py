"""Fixed, read-only Task40 QNEXT demonstrator scan using the existing CPU runner."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import tempfile

RECIPE = "task40_gripper_timing_v002"
DATA_ID = "task40_qnext_gripper_scan_v002"
BRANCH = "fix/task40-demonstration-gripper-timing-20261230"
COMMIT = "edeb4dfe6bf26678c0383a6048426bb9e0d0f2ed"
ENTRY = "benchmarks/b1k2026/data/control_scan.py"
MODULE = "benchmarks.b1k2026.data.control_scan"
ARTIFACT = "task040-scan-v002.json"
QNEXT = "/nvme3/datasets/b1k2026-task40-realized-qnext-v001"
MANIFEST = QNEXT + "/data_manifest.json"
VIDEO_ROOT = "/nvme3/datasets"
REGISTRY = "outputs/b1k2026_stage_registry/task040.json"
DATA_SHA256 = "535e06e685a67ce333e70eeacc9590d1ff70fae9842fa41c78eaa1654cc4cf13"
REGISTRY_SHA256 = "ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0"
CHECKPOINT_SHA256 = "7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6"
SCANNER_SHA256 = "21250c7beabb5c5f5195c4bdd933dc6616a853fc5352660c00b1b3a1c612df86"
DETECTOR_SHA256 = "c5f8327036a4267adb195957fc08d730099ce2e2e27aaaec5704d9799c2758c4"
SCOPE_SHA256 = "452d1f1a798471e5f3df42283a3e47838f593cc452d7e3fa69c19a2a63905a07"
SPLITS = {"train": (180, 583195), "validation": (20, 64360)}
ARGS = ["--manifest", MANIFEST, "--registry", "/inputs/stage_registry.json",
        "--output", "/result/" + ARTIFACT]
ROOT = Path(__file__).resolve().parents[2]
# Closure of the approved CLI: no model, simulator or third party code.
SOURCE_FILES = (
    "benchmarks/__init__.py", "benchmarks/b1k2026/__init__.py",
    "benchmarks/b1k2026/contracts.py", "benchmarks/b1k2026/version_registry.py",
    "benchmarks/b1k2026/data/__init__.py", ENTRY,
    "benchmarks/b1k2026/data/control_scope.py", "benchmarks/b1k2026/data/manifest.py",
    "benchmarks/b1k2026/data/audit.py", "benchmarks/b1k2026/stages/__init__.py",
    "benchmarks/b1k2026/stages/registry.py", "benchmarks/b1k2026/stages/planning.py",
    "train/run_identity.py", "workbench/__init__.py", "workbench/artifacts/__init__.py",
    "workbench/artifacts/annotations.py", "workbench/artifacts/checkpoint_notes.py",
    "workbench/artifacts/episode_query_index.py",
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def regular_bytes(path, limit):
    p = Path(path)
    st = p.lstat()
    if p.resolve(strict=True) != p or not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= limit:
        raise ValueError("fixed scan input unavailable or redirected")
    raw = p.read_bytes()
    if len(raw) != st.st_size:
        raise ValueError("fixed scan input changed")
    return raw


def canonical_registry(raw):
    return digest(json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode())


def registry_bytes():
    raw = regular_bytes(ROOT / REGISTRY, 2*1024*1024)
    if canonical_registry(raw) != REGISTRY_SHA256:
        raise ValueError("fixed Task40 registry identity changed")
    return raw


def remote_manifest_identity():
    # Read only the exact registered manifest at preview; no job or devices.
    from workbench.mcp.runtime_inventory import configured_remote
    host, _ = configured_remote(ROOT)
    code = "import hashlib,sys;from pathlib import Path;p=Path(sys.argv[1]);\nif p.resolve(strict=True)!=p or not p.is_file() or not 0<p.stat().st_size<=16777216: raise ValueError('invalid fixed manifest');\nprint(hashlib.sha256(p.read_bytes()).hexdigest())"
    proc = subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=5",host,
                           shlex.join(["python3","-c",code,MANIFEST])],
                          capture_output=True,text=True,timeout=20,check=True)
    return proc.stdout.strip()


def plan_identity(branch, commit, tests, profile, script, args, artifacts,
                  timeout, background, split, gpu_index):
    if (branch != BRANCH or commit != COMMIT or tests is not None or profile != "a100_repo_cpu"
            or script != ENTRY or args != ARGS or artifacts != [ARTIFACT]
            or type(timeout) is not int or timeout != 300 or background is not True
            or split is not None or gpu_index is not None):
        raise ValueError("requires the fixed Task40 CPU gripper scan recipe")
    require_unpublished(ROOT)
    raw=registry_bytes()
    if remote_manifest_identity() != DATA_SHA256:
        raise ValueError("A100 manifest does not match Task40 Train001")
    return dict(data_id=DATA_ID,split=None,manifest_sha256=DATA_SHA256,
                registry_sha256=REGISTRY_SHA256,registry_file_sha256=digest(raw),
                source_checkpoint_sha256=CHECKPOINT_SHA256,report_id=ARTIFACT[:-5])


def registry_payload(identity):
    raw=registry_bytes()
    if digest(raw) != identity["registry_file_sha256"]:
        raise ValueError("registry bytes changed after preview")
    return base64.b64encode(raw).decode("ascii")


def source_bundle(work):
    from workbench.mcp.isolated_tests import git
    root=Path(work).resolve(strict=True)
    if git(root,"rev-parse","HEAD") != COMMIT:
        raise ValueError("fixed scanner source checkout mismatch")
    bundle={}
    for name in SOURCE_FILES:
        raw=regular_bytes(root/name,1024*1024)
        # Explicit source is from the already verified detached Git checkout.
        if git(root,"hash-object","--no-filters","--",name) != git(root,"rev-parse",COMMIT+":"+name):
            raise ValueError("fixed scanner source member changed")
        bundle[name]={"sha256":digest(raw),"content":base64.b64encode(raw).decode("ascii")}
    if bundle[ENTRY]["sha256"] != SCANNER_SHA256 or bundle["workbench/artifacts/episode_query_index.py"]["sha256"] != DETECTOR_SHA256:
        raise ValueError("scanner or detector code changed")
    return bundle


def a100_scan_mounts(identity, registry_file):
    """Trusted remote gate: original canonical dataset paths, never writable."""
    raw=regular_bytes(Path(MANIFEST),16*1024*1024)
    if digest(raw)!=DATA_SHA256 or identity.get("manifest_sha256")!=DATA_SHA256:
        raise ValueError("fixed scan A100 manifest changed")
    registry=regular_bytes(registry_file,2*1024*1024)
    if (digest(registry)!=identity.get("registry_file_sha256")
            or canonical_registry(registry)!=REGISTRY_SHA256):
        raise ValueError("fixed scan registry changed in transport")
    m=json.loads(raw)
    if m.get("benchmark")!="b1k2026" or m.get("schema")!="native-v3-split-v1":
        raise ValueError("wrong fixed scan manifest schema")
    bindings=[(Path(MANIFEST),MANIFEST),(Path(registry_file),"/inputs/stage_registry.json")]
    root=Path(QNEXT); video_root=Path(VIDEO_ROOT)
    seen=set()
    for split,(episodes,rows) in SPLITS.items():
        view=m["views"][split]
        p=root/split
        if (view["path"]!=str(p) or len(view["episodes"])!=episodes or view["rows"]!=rows
                or view["tasks"]!=[40] or seen.intersection(view["episodes"])):
            raise ValueError("registered Task40 split changed")
        seen.update(view["episodes"])
        for folder in ("data","meta","videos"):
            d=p/folder
            if d.resolve(strict=True)!=d or not d.is_dir():
                raise ValueError("fixed scan view directory unavailable")
            bindings.append((d,str(d)))
        for relative,target in view["videos"].items():
            rel=Path(relative)
            if (rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0]!="videos"
                    or not relative.endswith(".mp4")):
                raise ValueError("fixed video name outside registered view")
            source=Path(target)
            link=p/rel
            if (not source.is_absolute() or not source.is_relative_to(video_root)
                    or len(source.parts)<len(video_root.parts)+len(rel.parts)
                    or source.parts[-len(rel.parts):]!=rel.parts
                    or source.resolve(strict=True)!=source or not source.is_file()
                    or not link.is_symlink() or link.readlink()!=source):
                raise ValueError("fixed scan video target changed")
            bindings.append((source,str(source)))
    if len(seen)!=200:
        raise ValueError("incomplete fixed Task40 split")
    argv=["--dir","/inputs"]
    for p,target in sorted(set(bindings),key=lambda x:x[1]):
        argv+=["--ro-bind",str(p),target]
    return argv


def validate_report(raw):
    if not 0<len(raw)<=4*1024*1024:
        raise ValueError("full scan report exceeds the existing artifact limit")
    r=json.loads(raw)
    json.dumps(r,allow_nan=False)  # reject nonfinite values, not just top-level counters
    if (r.get("schema")!="physical23-candidate-scan-v1" or r.get("task_id")!=40
            or r.get("source_episodes")!=200 or r.get("manifest_sha256")!=DATA_SHA256
            or r.get("registry_sha256")!=REGISTRY_SHA256 or r.get("scanner_sha256")!=SCANNER_SHA256
            or r.get("scope_sha256")!=SCOPE_SHA256 or r.get("training_ready") is not False
            or r.get("execution_verified") is not False):
        raise ValueError("full scan report identity mismatch")
    timing=r.get("gripper_timing",{})
    if (timing.get("schema")!="demonstration-gripper-timing-v1"
            or timing.get("threshold_detector_sha256")!=DETECTOR_SHA256):
        raise ValueError("missing fixed gripper detector report")
    for split,(episodes,rows) in SPLITS.items():
        c=timing.get("coverage",{}).get(split,{})
        if (c.get("episodes")!=episodes or c.get("total_frames")!=rows
                or type(c.get("annotated_frames")) is not int or type(c.get("unannotated_frames")) is not int
                or c["annotated_frames"]+c["unannotated_frames"]!=rows):
            raise ValueError("full scan coverage mismatch")
    registry=json.loads(registry_bytes())
    expected={(ep["split"],ep["source_episode_id"],o["stage_id"],o["occurrence_id"],o["start"],o["end"])
              for ep in registry["episodes"] for o in ep["occurrences"]}
    found=set()
    if not isinstance(r.get("records"),list) or not r["records"]:
        raise ValueError("incomplete per-occurrence scan")
    for x in r["records"]:
        if not isinstance(x,dict):
            raise ValueError("invalid scan occurrence record")
        key=tuple(x[k] for k in ("split","source_episode_id","stage_id","occurrence_id","start","end_exclusive"))
        if key in found or key not in expected:
            raise ValueError("unknown or duplicate fixed scan occurrence")
        found.add(key)
        arms=x.get("gripper_timing",{})
        if any(not isinstance(arms.get(side),dict)
               or arms[side].get("observed_frames")!=key[-1]-key[-2]
               or arms[side].get("adjacent_pairs")!=key[-1]-key[-2]-1
               or not isinstance(arms[side].get("command"),dict)
               or "polarity_switches" not in arms[side]["command"]
               or not isinstance(arms[side].get("physical"),dict)
               or "physical_oscillation_events" not in arms[side]["physical"]
               for side in ("left","right")):
            raise ValueError("incomplete gripper occurrence timing")
    if found != expected:
        raise ValueError("incomplete fixed scan occurrence coverage")
    for split,(episodes,rows) in SPLITS.items():
        c=timing["coverage"][split]
        annotated=sum(e[-1]-e[-2] for e in expected if e[0]==split)
        if c["annotated_frames"]!=annotated or c["unannotated_frames"]!=rows-annotated:
            raise ValueError("fixed scan annotated frame coverage mismatch")
    return dict(report_id=ARTIFACT[:-5],report_sha256=digest(raw),
                manifest_sha256=DATA_SHA256,registry_sha256=REGISTRY_SHA256,
                source_episodes=200,source_checkpoint_sha256=CHECKPOINT_SHA256)


def require_unpublished(root):
    root=Path(root).resolve(strict=True)
    directory=root/"outputs/b1k2026_control_scope"
    if directory.resolve(strict=True)!=directory or not directory.is_dir():
        raise ValueError("registered report directory unavailable or redirected")
    target=directory/ARTIFACT
    if target.exists() or target.is_symlink():
        raise ValueError("fixed v002 report already exists; read the registered report")


def assert_new_request(root, request_id):
    """Call only inside existing isolated submit/runner lock; one fixed scan."""
    require_unpublished(root)
    from workbench.mcp.isolated_tests import receipt_path
    folder=receipt_path(root,request_id).parent
    for path in folder.glob("*.json"):
        if path==receipt_path(root,request_id):
            continue
        try:
            raw=regular_bytes(path,262144)
            row=json.loads(raw)
        except (ValueError,OSError):
            # A corrupted unrelated general engineering receipt is not a
            # license to replay a possibly accepted fixed scan.
            raise ValueError("unreadable engineering receipt; reconcile before fixed scan")
        if receipt_path(root,row["request_id"])!=path:
            raise ValueError("engineering receipt identity mismatch")
        if (row.get("plan",{}).get("data_input") or {}).get("data_id")==DATA_ID:
            raise ValueError("previous fixed scan receipt exists; reconcile "+row["request_id"])


def publish(root, result, expected_artifact):
    """Publish only verified terminal report, same-dir atomic no overwrite."""
    raw=regular_bytes(Path(result)/ARTIFACT,4*1024*1024)
    if (expected_artifact.get("status")!="ok" or expected_artifact.get("size")!=len(raw)
            or expected_artifact.get("sha256")!=digest(raw)):
        raise ValueError("collected fixed scan artifact changed before publication")
    value=validate_report(raw)
    root=Path(root).resolve(strict=True)
    directory=root/"outputs/b1k2026_control_scope"
    if directory.resolve(strict=True)!=directory or not directory.is_dir():
        raise ValueError("registered report directory unavailable or redirected")
    target=directory/ARTIFACT
    fd,name=tempfile.mkstemp(prefix=".scan-v002-",dir=directory)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
        os.link(name,target)
    finally:
        os.unlink(name)
    if digest(regular_bytes(target,4*1024*1024))!=value["report_sha256"]:
        raise ValueError("published scan readback changed")
    return value
