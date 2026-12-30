"""Bounded CPU tests from an exact remote commit, independent of the live tree.

No caller shell, environment, executable, network access or host data mounts.
Requires bubblewrap with user namespaces; fail closed if unavailable.
A detached worktree is not itself a security sandbox.
"""
from __future__ import annotations

import base64
import struct
import fcntl
import hashlib
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time
import xml.etree.ElementTree as ET

BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}")
SHA = re.compile(r"[0-9a-f]{40}")
TEST = re.compile(r"tests/(?:[A-Za-z0-9_]+/)*test_[A-Za-z0-9_]+\.py")
REQUEST = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{7,127}")
ORIGINS = {
    "https://github.com/goudan009/memory_vla.git",
    "https://github.com/goudan009/memory_vla",
    "git@github.com:goudan009/memory_vla.git",
    "ssh://git@github.com/goudan009/memory_vla.git",
}
TIMEOUT = 60
FETCH_TIMEOUT = 180
CHECKOUT_TIMEOUT = 120
GIT_TIMEOUT = 45
MAX_LOG = 12000
# Only installed, operator-registered B1K environments; never a caller path.
B1K_CPU_PREFIXES = (Path("/nvme3/envs/b1k2026-sim"), Path("/nvme3/envs/b1k2025-policy"))
B1K_CPU_TESTS = {"tests/test_b1k2026_action_chunk.py"}


def select_runtime(tests, profile="auto"):
    if profile not in ("auto", "service", "b1k_cpu", "gr00t_cpu", "gr00t_gpu", "a100_cpu", "a100_gpu", "a100_repo_cpu", "a100_repo_gpu"):
        raise ValueError("unknown isolated CPU runtime profile")
    if profile != "auto":
        return profile
    return "b1k_cpu" if tests and set(tests) <= B1K_CPU_TESTS else "service"


GR00T_CPU_PREFIX = Path("/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv")


def registered_b1k_runtime():
    """Mount only interpreter and library tree of a registered installed environment.

    No environment activation, home, model/data, conda metadata or GPU devices.
    The process remains in the same offline bubblewrap sandbox.
    """
    for prefix in B1K_CPU_PREFIXES:
        try:
            root = prefix.resolve(strict=True)
            if root not in B1K_CPU_PREFIXES:
                continue
            exe = (prefix / "bin/python").resolve(strict=True)
            lib = (prefix / "lib").resolve(strict=True)
            if not exe.is_file() or not lib.is_dir() or not lib.is_relative_to(root):
                continue
            if not (exe.is_relative_to(root) or exe.is_relative_to("/usr/bin")):
                continue
            argv = ["--ro-bind", str(exe), str(prefix / "bin/python"),
                    "--ro-bind", str(lib), str(prefix / "lib")]
            cfg = prefix / "pyvenv.cfg"
            if cfg.is_file() and not cfg.is_symlink():
                argv += ["--ro-bind", str(cfg), str(cfg)]
            return str(prefix / "bin/python"), argv
        except OSError:
            continue
    raise RuntimeError("registered B1K CPU Python environment unavailable")


def registered_gr00t_runtime():
    """Mount only the already registered native GR00T interpreter and libraries.

    Fail closed on an unregistered interpreter base or redirect. Do not mount
    the upstream repo, home, caches, credentials, checkpoints or GPU devices.
    """
    prefix=GR00T_CPU_PREFIX
    root=prefix.resolve(strict=True)
    if root != prefix:
        raise ValueError("registered GR00T runtime redirected")
    exe=(prefix/"bin/python").resolve(strict=True)
    lib=(prefix/"lib").resolve(strict=True)
    if not exe.is_file() or not lib.is_dir() or not lib.is_relative_to(root):
        raise ValueError("registered GR00T runtime incomplete")
    if not (exe.is_relative_to(root) or exe.is_relative_to("/usr/bin")):
        raise ValueError("GR00T interpreter base not registered")
    mounts=["--ro-bind",str(exe),str(prefix/"bin/python"),
            "--ro-bind",str(lib),str(prefix/"lib")]
    cfg=prefix/"pyvenv.cfg"
    if cfg.is_file() and not cfg.is_symlink():
        mounts += ["--ro-bind",str(cfg),str(cfg)]
    return str(prefix/"bin/python"),mounts


def validate(branch, commit, tests, runtime_profile="auto"):
    if not isinstance(branch,str) or not BRANCH.fullmatch(branch) or any(
            not p or p in (".","..") or p.endswith(".lock") or p.startswith(".")
            for p in branch.split("/")) or ".." in branch or branch.endswith("."):
        raise ValueError("explicit valid remote branch required")
    if not isinstance(commit,str) or not SHA.fullmatch(commit):
        raise ValueError("full expected commit SHA required")
    if not isinstance(tests,list) or not 1<=len(tests)<=12 or any(
            not isinstance(p,str) or not TEST.fullmatch(p) for p in tests):
        raise ValueError("choose 1..12 explicit tests/test_*.py paths")
    if len(set(tests))!=len(tests):
        raise ValueError("duplicate test path")
    return dict(branch=branch,expected_commit=commit,test_files=tests,timeout_seconds=TIMEOUT,
                fetch_timeout_seconds=FETCH_TIMEOUT,checkout_timeout_seconds=CHECKOUT_TIMEOUT,
                runtime_profile=select_runtime(tests, runtime_profile))


SCRIPT = re.compile(r"tests/engineering/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py")
ARTIFACT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\.(?:json|csv|txt|log|png)")
MAX_ARTIFACT = 16384
MAX_IMAGE_ARTIFACT = 32768
MAX_STORED_ARTIFACT = 4 * 1024 * 1024
MAX_ARTIFACT_PAGE = 32768

# Only existing operator-registered native data roots are exposed. A split is
# read-only, in the offline sandbox, and bound to the exact manifest bytes.
DATA_INPUTS = {key: Path("/nvme3/datasets/b1k2026-v0_0-task40-test04-exp01-run001") for key in ("task40_native", "task40_stage_native")}
STAGE_INPUTS = {
    "stage_registry.json": Path("/nvme3/projects/memory_vla/outputs/b1k2026_stage_registry/task040.json"),
    "r1pro.urdf": Path("/nvme3/datasets/b1k2026-assets/data/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf"),
}


def stage_input_identity():
    result = {}
    for name, path in STAGE_INPUTS.items():
        if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > 64*1024*1024:
            raise ValueError("registered stage input unavailable: " + name)
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def dataset_identity(data_id, data_split):
    if data_id is None:
        if data_split is not None:
            raise ValueError("data_split requires a registered data_id")
        return None
    if not isinstance(data_id, str) or data_id not in DATA_INPUTS or data_split not in ("train","validation"):
        raise ValueError("registered data_id and train/validation split required")
    root = DATA_INPUTS[data_id]
    manifest = root / "data_manifest.json"
    view = root / data_split
    if root.resolve(strict=True) != root or view.resolve(strict=True) != view or not view.is_dir():
        raise ValueError("registered dataset root or view is missing or redirected")
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 16*1024*1024:
        raise ValueError("registered manifest unavailable")
    raw = manifest.read_bytes()
    meta = json.loads(raw)
    if meta.get("benchmark") != "b1k2026" or meta.get("schema") != "native-v3-split-v1":
        raise ValueError("registered manifest schema mismatch")
    info = meta["views"][data_split]
    if Path(info["path"]).resolve(strict=True) != view:
        raise ValueError("registered manifest split path mismatch")
    identity = dict(data_id=data_id, split=data_split, manifest_sha256=hashlib.sha256(raw).hexdigest())
    if data_id == "task40_stage_native":
        identity["stage_inputs"] = stage_input_identity()
    return identity


def dataset_mounts(identity):
    if not identity:
        return []
    if dataset_identity(identity["data_id"],identity["split"]) != identity:
        raise ValueError("registered data manifest changed since preview")
    root = DATA_INPUTS[identity["data_id"]]
    mounts = ["--dir","/inputs",
            "--ro-bind",str(root/"data_manifest.json"),"/inputs/data_manifest.json",
            "--ro-bind",str(root/identity["split"]),"/inputs/"+identity["split"],
            "--setenv","MEMORY_VLA_INPUT_DIR","/inputs"]
    if identity["data_id"] == "task40_stage_native":
        for name, path in STAGE_INPUTS.items():
            mounts += ["--ro-bind",str(path),"/inputs/"+name]
    return mounts


def gpu_identity(index):
    if type(index) is not int or not 0 <= index <= 63:
        raise ValueError("explicit local GPU index required")
    result=subprocess.run(["nvidia-smi","--query-gpu=index,uuid",
        "--format=csv,noheader,nounits"], capture_output=True,text=True,timeout=5,check=True)
    import csv
    matches=[]
    for row in csv.reader(result.stdout.splitlines(),skipinitialspace=True):
        if len(row)!=2:
            raise ValueError("GPU identity unavailable")
        if row[0].strip()==str(index):
            uuid=row[1].strip()
            if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}",uuid):
                raise ValueError("invalid GPU UUID")
            matches.append(uuid)
    if len(matches)!=1:
        raise ValueError("requested GPU unavailable")
    uuid=matches[0]
    # Older nvidia-smi versions reject minor_number. Use the driver's
    # read-only UUID -> device minor record instead, never assume index=minor.
    minors=[]
    for file in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        fields=dict((k.strip(),v.strip()) for line in file.read_text().splitlines()
                    if ":" in line for k,v in [line.split(":",1)])
        if fields.get("GPU UUID")==uuid and fields.get("Device Minor","").isdigit():
            minors.append(int(fields["Device Minor"]))
    if len(minors)!=1:
        raise ValueError("NVIDIA driver GPU UUID/minor mapping unavailable")
    return dict(index=index,uuid=uuid,minor=minors[0])

def gpu_mounts(identity):
    if not identity:
        return []
    if gpu_identity(identity["index"])!=identity:
        raise ValueError("GPU identity changed since preview")
    # Mount the chosen character device and common CUDA control/uvm nodes.
    # This is for trusted committed engineering scripts, not multi-tenant
    # security isolation of GPU driver interfaces.
    devices=[f'/dev/nvidia{identity["minor"]}',"/dev/nvidiactl","/dev/nvidia-uvm"]
    out=[]
    for name in devices:
        p=Path(name)
        if p.is_symlink() or not stat.S_ISCHR(p.stat().st_mode):
            raise ValueError("required NVIDIA character device unavailable")
        out += ["--dev-bind",name,name]
    return out+["--setenv","CUDA_VISIBLE_DEVICES",identity["uuid"]]


def execution_plan(branch, commit, tests, runtime_profile="auto", script=None, args=None, artifacts=None,
                   timeout_seconds=TIMEOUT, background=False, data_id=None, data_split=None, gpu_index=None):
    from workbench.mcp import paired_door_archive_gate, train002_gradient_gate, control_scan_gate
    fixed_scan = data_id == control_scan_gate.DATA_ID
    fixed_archive = data_id == paired_door_archive_gate.DATA_ID
    fixed_gradient = data_id == train002_gradient_gate.DATA_ID
    identity = (control_scan_gate.plan_identity(branch,commit,tests,runtime_profile,script,args,
                artifacts,timeout_seconds,background,data_split,gpu_index)
                if fixed_scan else train002_gradient_gate.plan_identity(branch,commit,tests,runtime_profile,script,args,
                artifacts,timeout_seconds,background,data_split,gpu_index)
                if fixed_gradient else paired_door_archive_gate.identity(branch,commit,tests,runtime_profile,
                    script,args,artifacts,timeout_seconds,background,data_split,gpu_index)
                if fixed_archive else dataset_identity(data_id,data_split))
    if runtime_profile in ("a100_cpu","a100_gpu","a100_repo_cpu","a100_repo_gpu") and (script is None or (identity is not None and not (fixed_gradient or fixed_scan)) or not background):
        raise ValueError("A100 requires a standalone script, background=true, no local data")
    if runtime_profile in ("a100_gpu","a100_repo_gpu"):
        from workbench.mcp.remote_execution import remote_gpu_identity
        gpu=remote_gpu_identity(gpu_index)
    elif runtime_profile=="gr00t_gpu":
        if script is None or gpu_index is None:
            raise ValueError("GPU profile requires explicit script and local GPU index")
        gpu=gpu_identity(gpu_index)
    else:
        if gpu_index is not None:
            raise ValueError("GPU index requires explicit GPU profile")
        gpu=None
    if type(background) is not bool:
        raise ValueError("background must be boolean")
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 300:
        raise ValueError("execution timeout must be 1..300 seconds")
    if script is None:
        if args is not None or artifacts is not None or identity is not None:
            raise ValueError("script arguments, artifacts and data inputs require script mode")
        plan = dict(validate(branch, commit, tests, runtime_profile), timeout_seconds=timeout_seconds)
        if background:
            plan["background"] = True
        return plan
    if tests is not None:
        raise ValueError("script and test_files are mutually exclusive")
    if not isinstance(script, str) or (not SCRIPT.fullmatch(script) and not fixed_scan):
        raise ValueError("script must be a committed tests/engineering/*.py path")
    args = [] if args is None else args
    artifacts = [] if artifacts is None else artifacts
    if not isinstance(args, list) or len(args) > 32 or any(
            not isinstance(arg, str) or len(arg) > 512 or "\x00" in arg or
            any(ord(ch) < 32 for ch in arg) for arg in args):
        raise ValueError("at most 32 bounded printable script arguments")
    if not isinstance(artifacts, list) or len(artifacts) > 4 or any(
            not isinstance(name, str) or not ARTIFACT.fullmatch(name)
            for name in artifacts) or len(set(artifacts)) != len(artifacts):
        raise ValueError("at most four distinct flat JSON/CSV/text/PNG artifact names")
    plan = validate(branch, commit, ["tests/test_engineering_placeholder.py"], runtime_profile)
    plan.update(test_files=[script], mode="script", args=args, artifacts=artifacts, timeout_seconds=timeout_seconds)
    if runtime_profile in ("a100_cpu","a100_gpu","a100_repo_cpu","a100_repo_gpu"):
        from workbench.mcp.remote_execution import identity as remote_identity
        plan["remote_identity"]=remote_identity()
    if identity is not None:
        plan["data_input"]=identity
    if gpu is not None:
        plan["gpu_input"]=gpu
    if background:
        plan["background"] = True
    return plan


def preview(branch, commit, tests, runtime_profile="auto", script=None, args=None, artifacts=None, timeout_seconds=TIMEOUT, background=False, data_id=None, data_split=None, gpu_index=None):
    plan=execution_plan(branch,commit,tests,runtime_profile,script,args,artifacts,timeout_seconds,background,data_id,data_split,gpu_index)
    sha=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if plan["runtime_profile"] in ("a100_cpu","a100_gpu","a100_repo_cpu","a100_repo_gpu"):
        return dict(ok=True,status="preview",plan=plan,preview_sha256=sha,sandbox="A100 offline bubblewrap, selected GPU" if gpu_index is not None else "A100 offline bubblewrap, CPU only",prerequisites={"remote_config":True},note="Remote prerequisites checked at execution; tracked Python source bundle." if plan["runtime_profile"].startswith("a100_repo_") else "Remote prerequisites checked at execution; standalone script only.")
    try:
        profile=plan["runtime_profile"]
        interpreter = (registered_b1k_runtime()[0] if profile == "b1k_cpu"
                       else registered_gr00t_runtime()[0] if profile in ("gr00t_cpu","gr00t_gpu")
                       else trusted_python_dependencies()[0])
        python_ready = Path(interpreter).is_file()
    except (RuntimeError, OSError, ValueError):
        python_ready = False
    return dict(ok=True,status="preview",plan=plan,preview_sha256=sha,
                sandbox="bubblewrap, offline, selected local CUDA device" if gpu_index is not None else "bubblewrap, offline, CPU only",
                prerequisites={"bubblewrap":bool(shutil.which("bwrap")),
                               "python":python_ready})


def receipt_path(root, request_id):
    if not isinstance(request_id,str) or not REQUEST.fullmatch(request_id):
        raise ValueError("invalid test request identity")
    return Path(root)/"outputs/memory_vla_mcp/isolated_tests"/(
        hashlib.sha256(request_id.encode()).hexdigest()+".json")


def read_receipt(root, request_id):
    p=receipt_path(root,request_id)
    if not p.is_file():
        return None
    value=json.loads(p.read_text())
    if value.get("request_id")!=request_id:
        raise ValueError("test receipt identity mismatch")
    return value


def write_receipt(root, value):
    p=receipt_path(root,value["request_id"])
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=p.parent,delete=False,encoding="utf-8") as f:
        tmp=Path(f.name)
        try:
            json.dump(value,f,ensure_ascii=False,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp,p)
        finally:
            tmp.unlink(missing_ok=True)


def history(root, offset=0, limit=20):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("invalid engineering history page")
    folder = receipt_path(root, "history-index").parent
    paths = sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    rows = []
    for p in paths[offset:offset+limit]:
        try:
            if p.is_symlink() or p.stat().st_size > 262144:
                continue
            data = json.loads(p.read_text())
            if receipt_path(root, data["request_id"]) != p:
                continue
            rows.append({k: data[k] for k in ("request_id", "status", "ok", "plan",
                         "phase", "elapsed_seconds", "exit_code", "counts") if k in data})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return dict(ok=True, status="ok", total=len(paths), offset=offset, jobs=rows)


def read_log(root, request_id, offset=0, limit=12000):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 32768:
        raise ValueError("invalid log page")
    row = status_receipt(root, request_id)
    if row is None:
        raise ValueError("unknown engineering request")
    p = receipt_path(root, request_id).with_suffix(".log")
    if p.is_file() and not p.is_symlink():
        with p.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(limit)
            size = os.fstat(stream.fileno()).st_size
        scope = "full"
    else:
        raw = row.get("log_tail", "").encode("utf-8")
        data, size, scope = raw[offset:offset+limit], len(raw), "tail_only"
    return dict(ok=True, status=row["status"], request_id=request_id, scope=scope,
                offset=offset, next_offset=offset+len(data), size=size,
                eof=offset+len(data)>=size, text=data.decode("utf-8","replace"))


def request_cancel(root, request_id):
    row = read_receipt(root, request_id)
    if row is None:
        raise ValueError("unknown engineering request")
    if row["status"] not in ("scheduled","running"):
        return dict(ok=False, status=row["status"], request_id=request_id)
    receipt_path(root, request_id).with_suffix(".cancel").touch()
    return dict(ok=True, status="cancel_requested", request_id=request_id)


def wait_process(proc, timeout_seconds, cancel_file):
    deadline = time.monotonic() + timeout_seconds
    while True:
        code = proc.poll()
        if code is not None:
            return code, False, False
        cancelled = cancel_file.exists()
        remaining = deadline - time.monotonic()
        if cancelled or remaining <= 0:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return proc.wait(timeout=5), not cancelled, cancelled
        try:
            return proc.wait(timeout=min(0.25, remaining)), False, False
        except subprocess.TimeoutExpired:
            pass


def git(cwd,*args, missing_ok=False, fetch_proxy=None, fetch_origin=None):
    # The configured origin is read from the trusted main repo. No caller URL,
    # config flags, refspec or executable. Disable hooks and file transport.
    env={k:v for k,v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0",GIT_LFS_SKIP_SMUDGE="1")
    # Only the trusted root repository selects the proxy, never the caller or
    # checked-out branch. Keep proxy values out of argv, receipts and logs.
    if fetch_proxy is not None:
        if args[0] != "fetch" or fetch_origin not in ORIGINS or not fetch_origin.startswith("https://"):
            raise ValueError("proxy configuration is scoped to registered HTTPS fetch")
        env.update(GIT_CONFIG_COUNT="1",
                   GIT_CONFIG_KEY_0=f"http.{fetch_origin}.proxy",
                   GIT_CONFIG_VALUE_0=fetch_proxy)
    timeout = FETCH_TIMEOUT if args[0]=="fetch" else CHECKOUT_TIMEOUT if args[:2]==("worktree","add") else GIT_TIMEOUT
    proc=subprocess.run(["/usr/bin/git","-c","core.hooksPath=/dev/null",
            "-c","protocol.file.allow=never","-C",str(cwd),*args],
            env=env,stdin=subprocess.DEVNULL,capture_output=True,text=True,
            timeout=timeout,check=False)
    if proc.returncode == 1 and missing_ok and args[:2] == ("config","--get-urlmatch"):
        return None
    if proc.returncode:
        # Git output may contain credential helper details. Do not expose it.
        raise RuntimeError("git operation failed: "+args[0])
    return proc.stdout.strip()


def seed_objects(root, bare):
    """Read committed objects from the trusted main repository, never its files.

    The temporary bare owns all new refs and fetched objects. The alternate
    is outside the sandbox; only the materialized checkout is mounted there.
    Negotiate using cached origin/main, not private local branches or edits.
    """
    root=Path(root).resolve(strict=True)
    objects=Path(git(root,"rev-parse","--path-format=absolute","--git-path","objects"))
    expected=root/".git"/"objects"
    if objects!=expected or objects.resolve(strict=True)!=expected or not objects.is_dir():
        raise ValueError("trusted main object directory unavailable")
    if "\n" in str(objects) or "\r" in str(objects):
        raise ValueError("invalid object directory")
    base=git(root,"rev-parse","--verify","refs/remotes/origin/main^{commit}")
    if not SHA.fullmatch(base):
        raise ValueError("cached origin/main commit unavailable")
    info=bare/"objects"/"info"
    info.mkdir(parents=True,exist_ok=True)
    (info/"alternates").write_text(str(objects)+"\n",encoding="utf-8")
    git(bare,"update-ref","refs/heads/seed-main",base)
    return base


def checkout(root, scratch, plan):
    origin=git(root,"remote","get-url","origin")
    if origin not in ORIGINS:
        raise ValueError("configured repository origin is not registered")
    # A fresh bare repository cannot see root/.git/config. Resolve Git\'s
    # effective URL-specific proxy in the trusted root before creating it.
    # An explicitly empty value is meaningful and differs from no setting.
    proxy=(git(root,"config","--get-urlmatch","http.proxy",origin,missing_ok=True)
           if origin.startswith("https://") else None)
    bare=scratch/"repo.git"
    bare.mkdir()
    git(bare,"init","--bare")
    seed_objects(root,bare)
    git(bare,"fetch","--no-tags","--no-auto-maintenance","--no-recurse-submodules",
        "--negotiation-tip=refs/heads/seed-main",origin,"refs/heads/"+plan["branch"],
        fetch_proxy=proxy,fetch_origin=origin)
    actual=git(bare,"rev-parse","FETCH_HEAD")
    if actual!=plan["expected_commit"]:
        raise ValueError("remote branch HEAD differs from expected commit")
    work=scratch/"source"
    git(bare,"worktree","add","--detach",str(work),actual)
    if git(work,"rev-parse","HEAD")!=actual:
        raise ValueError("isolated checkout identity mismatch")
    for name in plan["test_files"]:
        p=work/name
        if not p.is_file() or p.is_symlink() or p.resolve()!=p:
            raise ValueError("test missing or not a regular in-tree file: "+name)
    return work


def counts(path):
    root=ET.parse(path).getroot()
    cases=list(root.iter("testcase"))
    return dict(tests=len(cases),passed=sum(not any(c.find(k) is not None
        for k in ("failure","error","skipped")) for c in cases),
        failed=sum(c.find("failure") is not None for c in cases),
        errors=sum(c.find("error") is not None for c in cases),
        skipped=sum(c.find("skipped") is not None for c in cases))


def trusted_python_dependencies():
    """Use the service interpreter's own installed packages, never caller paths."""
    exe = Path(sys.executable).resolve()
    if not exe.is_relative_to("/usr") or not Path(sys.base_prefix).resolve().is_relative_to("/usr"):
        return "/usr/bin/python3", []
    paths = []
    for name in ("purelib", "platlib"):
        p = Path(sysconfig.get_path(name)).resolve()
        if (p.is_dir() and p.name in ("site-packages", "dist-packages")
                and p.is_relative_to(Path(sys.prefix).resolve()) and p not in paths):
            paths.append(p)
    return str(exe), paths


def runtime_mounts():
    """Read-only loader metadata and narrowly allowlisted system BLAS links."""
    argv = []
    for pattern in ("libblas.so.*", "liblapack.so.*", "libopenblas.so.*"):
        for link in sorted(Path("/etc/alternatives").glob(pattern)):
            try:
                target = link.resolve(strict=True)
            except OSError:
                continue
            if link.is_symlink() and target.is_file() and target.is_relative_to("/usr/lib"):
                argv += ["--ro-bind", str(target), str(link)]
    cache = Path("/etc/ld.so.cache")
    if cache.is_file():
        argv += ["--ro-bind", str(cache), str(cache)]
    return argv


PYTEST_BOOTSTRAP = "/opt/mcp-pytest-bootstrap"
PYTEST_PURE_MODULES = ("pytest", "_pytest", "pluggy", "packaging", "iniconfig",
    "pygments", "typing_extensions", "exceptiongroup", "tomli", "attr", "attrs",
    "py", "more_itertools", "six", "importlib_metadata", "zipp", "wcwidth",
    "colorama", "atomicwrites")


def pytest_bootstrap_mounts():
    """Reuse only allowlisted pure-Python test harness packages, not the service environment."""
    roots = []
    for raw in [sysconfig.get_path("purelib"), sysconfig.get_path("platlib"),
                "/usr/lib/python3/dist-packages",
                "/usr/local/lib/python3.10/dist-packages",
                "/usr/local/lib/python3.10/site-packages", *sys.path]:
        if not raw:
            continue
        p = Path(raw).resolve()
        if (p.is_dir() and p.name in ("site-packages", "dist-packages")
                and (p.is_relative_to(Path(sys.prefix).resolve()) or p.is_relative_to("/usr/lib")
                     or p.is_relative_to("/usr/local/lib")) and p not in roots):
            roots.append(p)
    argv = []
    found = set()
    for name in PYTEST_PURE_MODULES:
        spec = PathFinder.find_spec(name, [str(root) for root in roots])
        if spec is None or not spec.origin:
            continue
        origin = Path(spec.origin).resolve()
        if not origin.is_file() or origin.suffix != ".py":
            continue
        src = origin.parent if origin.name == "__init__.py" else origin
        if not any(src.is_relative_to(root) for root in roots):
            continue
        dest = name if src.is_dir() else name + ".py"
        argv += ["--ro-bind", str(src), PYTEST_BOOTSTRAP + "/" + dest]
        found.add(name)
    if not {"pytest", "_pytest", "pluggy"} <= found:
        raise RuntimeError("registered pure-Python pytest bootstrap unavailable: " +
                           ", ".join(sorted({"pytest", "_pytest", "pluggy"} - found)))
    return argv


def sandbox_command(work, result, files, runtime_profile="service", script_args=None, data_input=None, gpu_input=None, *, archive_inputs=None):
    bwrap=shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bubblewrap unavailable; no unsafe fallback")
    argv=[bwrap,"--unshare-all","--die-with-parent","--new-session",
          "--clearenv","--setenv","PATH","/usr/bin:/bin",
          "--setenv","HOME","/tmp","--setenv","CUDA_VISIBLE_DEVICES","",
          "--setenv","PYTHONDONTWRITEBYTECODE","1",
          "--setenv","PYTEST_DISABLE_PLUGIN_AUTOLOAD","1",
          "--setenv","OMP_NUM_THREADS","2","--setenv","OPENBLAS_NUM_THREADS","2",
          "--setenv","MKL_NUM_THREADS","2","--ro-bind","/usr","/usr"]
    for p in ("/bin","/lib","/lib64","/sbin"):
        if Path(p).is_symlink():
            argv += ["--symlink",os.readlink(p),p]
        elif Path(p).is_dir():
            argv += ["--ro-bind",p,p]
    argv += runtime_mounts()
    if runtime_profile == "b1k_cpu":
        interpreter, mounts = registered_b1k_runtime()
        argv += mounts
        if script_args is None:
            argv += pytest_bootstrap_mounts()
        deps = []
    elif runtime_profile in ("gr00t_cpu","gr00t_gpu"):
        interpreter, mounts = registered_gr00t_runtime()
        argv += mounts
        if script_args is None:
            raise ValueError("GR00T CPU runtime currently supports scripts only; pytest harness not accepted")
        deps=[]
    elif runtime_profile == "service":
        interpreter, deps = trusted_python_dependencies()
    else:
        raise ValueError("invalid resolved runtime profile")
    dependency_paths = []
    for i, path in enumerate(deps):
        destination = "/opt/mcp-test-deps/" + str(i)
        argv += ["--ro-bind", str(path), destination]
        dependency_paths.append(destination)
    if dependency_paths:
        argv += ["--setenv", "PYTHONPATH", ":".join(dependency_paths)]
    if archive_inputs is not None:
        if data_input is not None or gpu_input is not None or runtime_profile!="service":
            raise ValueError("mixed fixed archive mount")
        argv += ["--dir","/inputs"]
        for path, target in archive_inputs:
            argv += ["--ro-bind",str(path),target]
    else:
        argv += dataset_mounts(data_input)
    argv += ["--setenv", "PYTHONNOUSERSITE", "1"]
    argv += ["--proc","/proc","--dev","/dev","--tmpfs","/tmp"]
    if runtime_profile == "gr00t_gpu":
        if not gpu_input:
            raise ValueError("GPU input missing")
        argv += gpu_mounts(gpu_input)
    elif gpu_input is not None:
        raise ValueError("unexpected GPU input")
    argv += ["--bind",str(work),"/source","--bind",str(result),"/result",
             "--setenv","MEMORY_VLA_RESULT_DIR","/result",
             "--chdir","/source",interpreter]
    if script_args is not None:
        # The first argument is a validated relative script path, not an option.
        return argv + [files[0], *script_args]
    if runtime_profile == "b1k_cpu":
        # Append rather than prepend: the registered environment keeps its own
        # dependency versions, and the bootstrap supplies only missing modules.
        argv += ["-c", "import sys; sys.path.append(\'/opt/mcp-pytest-bootstrap\'); import pytest; sys.exit(pytest.main(sys.argv[1:]))"]
    else:
        argv += ["-m", "pytest"]
    argv += ["-p","no:cacheprovider","-q","--tb=short",
             "--junitxml=/result/junit.xml",*files]
    return argv


def collect_artifacts(result, names, store=None):
    """Read only requested flat regular files, without following symlinks."""
    output = {}
    for name in names:
        try:
            fd = os.open(result / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                binary = name.endswith(".png")
                inline_limit = MAX_IMAGE_ARTIFACT if binary else MAX_ARTIFACT
                limit = MAX_STORED_ARTIFACT if store is not None else inline_limit
                if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                    output[name] = {"status": "rejected", "reason": "not a bounded regular file"}
                    continue
                data = stream.read(limit + 1)
                if len(data) > limit:
                    output[name] = {"status": "rejected", "reason": "artifact too large"}
                    continue
                item = {"status": "ok", "size": len(data),
                        "sha256": hashlib.sha256(data).hexdigest()}
                if binary:
                    # Bounded raster only. No SVG, HTML, executable or arbitrary path.
                    if (len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n"
                        or data[8:16] != b"\x00\x00\x00\x0dIHDR"
                        or data[-12:] != b"\x00\x00\x00\x00IEND\xaeB`\x82"):
                        output[name] = {"status":"rejected","reason":"invalid PNG header or trailer"}
                        continue
                    w,h=struct.unpack(">II",data[16:24])
                    max_dimension = 4096 if store is not None else 1024
                    if not (1 <= w <= max_dimension and 1 <= h <= max_dimension):
                        output[name] = {"status":"rejected","reason":"PNG dimensions exceed budget"}
                        continue
                    item.update(media_type="image/png",encoding="base64",width=w,height=h)
                    decoded = base64.b64encode(data).decode("ascii") if len(data)<=inline_limit else None
                else:
                    decoded = data.decode("utf-8")
                    item.update(encoding="utf-8")
                if len(data) <= inline_limit:
                    item["content"] = decoded
                else:
                    # Only the trusted runner creates this per-receipt directory;
                    # it is not mounted in the sandbox.
                    store.mkdir(mode=0o700,exist_ok=True)
                    if store.is_symlink() or not store.is_dir():
                        raise ValueError("invalid artifact store")
                    fd = os.open(store/name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(fd,"wb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                    item.update(storage="paged",page_max_bytes=MAX_ARTIFACT_PAGE)
                output[name] = item
        except FileNotFoundError:
            output[name] = {"status": "missing"}
        except (OSError, UnicodeError):
            output[name] = {"status": "rejected", "reason": "unreadable or not UTF-8"}
    return output


def read_artifact_page(root, request_id, name, offset=0, limit=16384):
    """Exact declared engineering output; raw byte pages encoded as base64."""
    if not isinstance(name,str) or not ARTIFACT.fullmatch(name):
        raise ValueError("invalid artifact name")
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MAX_ARTIFACT_PAGE:
        raise ValueError("invalid artifact page")
    row = status_receipt(root,request_id)
    if not row or name not in (row.get("plan") or {}).get("artifacts",[]):
        raise ValueError("artifact not declared for this request")
    item = (row.get("artifacts") or {}).get(name)
    if not isinstance(item,dict) or item.get("status")!="ok":
        return dict(ok=False,status="artifact_unavailable",request_id=request_id,name=name,
                    job_status=row.get("status"))
    size=item.get("size")
    if type(size) is not int or not 0 <= size <= MAX_STORED_ARTIFACT or offset > size:
        raise ValueError("invalid artifact size or offset")
    if item.get("storage")=="paged":
        store=receipt_path(root,request_id).with_suffix(".artifacts")
        if store.is_symlink() or not store.is_dir():
            raise ValueError("artifact store unavailable")
        fd=os.open(store/name,os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd,"rb") as stream:
            info=os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size!=size:
                raise ValueError("artifact size mismatch")
            data=stream.read(MAX_STORED_ARTIFACT+1)
    elif item.get("encoding")=="base64":
        data=base64.b64decode(item["content"],validate=True)
    elif item.get("encoding")=="utf-8":
        data=item["content"].encode("utf-8")
    else:
        raise ValueError("unsupported artifact encoding")
    if len(data)!=size or hashlib.sha256(data).hexdigest()!=item.get("sha256"):
        raise ValueError("artifact integrity mismatch")
    page=data[offset:offset+limit]
    end=offset+len(page)
    return dict(ok=True,status="ok",request_id=request_id,name=name,size=size,
                sha256=item["sha256"],encoding="base64",content=base64.b64encode(page).decode("ascii"),
                source_encoding=item.get("encoding"),media_type=item.get("media_type"),
                width=item.get("width"),height=item.get("height"),offset=offset,
                read_bytes=len(page),next_offset=end if end<size else None,eof=end==size)


def execute(root, request_id, branch, commit, tests, preview_sha256, runtime_profile="auto",
            script=None, args=None, artifacts=None, timeout_seconds=TIMEOUT, background=False, data_id=None, data_split=None, gpu_index=None):
    from workbench.mcp import paired_door_archive_gate, control_scan_gate
    fixed_scan=data_id==control_scan_gate.DATA_ID
    fixed_archive=data_id==paired_door_archive_gate.DATA_ID
    plan=execution_plan(branch,commit,tests,runtime_profile,script,args,artifacts,timeout_seconds,background,data_id,data_split,gpu_index)
    if preview(branch,commit,tests,runtime_profile,script,args,artifacts,timeout_seconds,background,data_id,data_split,gpu_index)["preview_sha256"]!=preview_sha256:
        raise ValueError("matching isolated test preview required")
    p=receipt_path(root,request_id)
    p.parent.mkdir(parents=True,exist_ok=True)
    with (p.parent/"runner.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(ok=False,status="busy",request_id=request_id)
        previous=read_receipt(root,request_id)
        if fixed_scan:
            control_scan_gate.assert_new_request(root,request_id)
        if previous:
            if previous.get("plan")!=plan:
                raise ValueError("request ID already used with different test plan")
            if not (background and previous["status"]=="scheduled"):
                return previous
        if background and previous is None:
            raise ValueError("background execution requires a scheduled receipt")
        row=dict(previous or {},ok=False,status="running",phase="checkout",request_id=request_id,plan=plan)
        write_receipt(root,row)
        start=time.monotonic()
        if p.with_suffix(".cancel").exists():
            row.update(status="cancelled",phase="finished",elapsed_seconds=0.0)
            write_receipt(root,row)
            return row
        try:
            if not shutil.which("bwrap"):
                raise RuntimeError("bubblewrap unavailable; no unsafe fallback")
            with tempfile.TemporaryDirectory(prefix="memory-vla-cpu-test-") as tmp:
                scratch=Path(tmp).resolve()
                work=checkout(Path(root),scratch,plan)
                result=scratch/"result"
                result.mkdir()
                log=p.with_suffix(".log")
                cancel_file=p.with_suffix(".cancel")
                if cancel_file.exists():
                    row.update(status="cancelled",phase="finished",elapsed_seconds=round(time.monotonic()-start,3))
                    write_receipt(root,row)
                    return row
                row.update(phase="execution")
                write_receipt(root,row)
                if plan["runtime_profile"] in ("a100_cpu","a100_gpu","a100_repo_cpu","a100_repo_gpu"):
                    from workbench.mcp.remote_execution import run
                    code,timed_out,cancelled=run(work,result,log,plan,cancel_file,wait_process)
                else:
                    archive_mounts=None
                    if fixed_archive:
                        work,archive_mounts=paired_door_archive_gate.prepare(root,work,scratch,plan["data_input"])
                        argv=sandbox_command(work,result,plan["test_files"],plan["runtime_profile"],plan.get("args"),
                            archive_inputs=archive_mounts)
                    else:
                        argv=sandbox_command(work,result,plan["test_files"],plan["runtime_profile"],plan.get("args"),plan.get("data_input"),plan.get("gpu_input"))
                    # Fixed resource limit, no arbitrary user arguments.
                    limiter=shutil.which("prlimit")
                    if not limiter:
                        raise RuntimeError("prlimit unavailable; no unsafe fallback")
                    with log.open("xb") as stream:
                        proc=subprocess.Popen([limiter,"--fsize=8388608","--",*argv],
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL if fixed_archive else stream,
                            stderr=subprocess.DEVNULL if fixed_archive else subprocess.STDOUT,
                            start_new_session=True)
                        code,timed_out,cancelled=wait_process(proc,plan["timeout_seconds"],cancel_file)
                with log.open("rb") as stream:
                    stream.seek(max(0,log.stat().st_size-MAX_LOG))
                    tail=stream.read(MAX_LOG).decode("utf-8","replace")
                if plan.get("mode") == "script":
                    if fixed_archive:
                        raw_result=result
                        result=scratch/"archive_public_summary"
                        if code==0 and not timed_out and not cancelled:
                            paired_door_archive_gate.publish(raw_result,result)
                        else:
                            result.mkdir(mode=0o700)
                    returned = collect_artifacts(result, plan["artifacts"], p.with_suffix(".artifacts"))
                    ok = code == 0 and not timed_out and not cancelled and all(
                        value["status"] == "ok" for value in returned.values())
                    if fixed_scan and ok:
                        row["published_scan"]=control_scan_gate.publish(root,result,returned[control_scan_gate.ARTIFACT])
                    row.update(ok=ok,status="passed" if ok else "cancelled" if cancelled else "timeout" if timed_out else "failed",
                               exit_code=code,log_tail=tail,artifacts=returned)
                else:
                    xml=result/"junit.xml"
                    stats=counts(xml) if xml.is_file() and not xml.is_symlink() and xml.stat().st_size<=8388608 else None
                    ok=bool(code==0 and not timed_out and not cancelled and stats and stats["passed"]>0
                            and not stats["failed"] and not stats["errors"])
                    row.update(ok=ok,status="passed" if ok else "cancelled" if cancelled else "timeout" if timed_out else
                        "failed" if stats else "execution_error",exit_code=code,
                        counts=stats,log_tail=tail)
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError,ET.ParseError) as exc:
            row.update(ok=False,status="execution_error",error="fixed_archive_rejected" if fixed_archive else str(exc)[:1000])
        row["phase"]="finished"
        row["elapsed_seconds"]=round(time.monotonic()-start,3)
        write_receipt(root,row)
        return row


def worker_digest():
    digest = hashlib.sha256()
    for p in (Path(__file__), Path(__file__).with_name("engineering_worker.py"),
              Path(__file__).with_name("remote_execution.py"),Path(__file__).with_name("runtime_inventory.py"),
              Path(__file__).with_name("remote_source.py"),Path(__file__).with_name("locked_vendor_source.py"),
              Path(__file__).with_name("train002_gradient_gate.py"),
              Path(__file__).with_name("paired_door_archive_gate.py"),Path(__file__).with_name("control_scan_gate.py")):
        digest.update(p.read_bytes())
    return digest.hexdigest()


def unit_name(root, request_id):
    return "memory-vla-engineering-" + receipt_path(root, request_id).stem[:24]


def status_receipt(root, request_id):
    row = read_receipt(root, request_id)
    if not row or not row.get("plan", {}).get("background") or row["status"] not in ("scheduled","running"):
        return row
    # Do not confuse a transient submission or unavailable user manager with failure.
    if time.time() - row.get("submitted_at", time.time()) < 10:
        return row
    try:
        proc = subprocess.run(["systemctl","--user","show",unit_name(root,request_id),
                               "--property=ActiveState","--value"],capture_output=True,text=True,timeout=3)
        if proc.stdout.strip() in ("inactive","failed"):
            latest=read_receipt(root,request_id)
            if latest and latest["status"] in ("scheduled","running"):
                return dict(latest,ok=False,status="interrupted",phase="finished",
                            error="independent worker exited without terminal receipt")
            return latest
    except (OSError,subprocess.SubprocessError):
        pass
    return row


def submit(root, request_id, branch, commit, tests, preview_sha256, runtime_profile="auto",
           script=None, args=None, artifacts=None, timeout_seconds=TIMEOUT, data_id=None, data_split=None, gpu_index=None):
    p = receipt_path(root,request_id)
    prepared = preview(branch,commit,tests,runtime_profile,script,args,artifacts,timeout_seconds,True,data_id,data_split,gpu_index)
    plan = prepared["plan"]
    if prepared["preview_sha256"] != preview_sha256:
        raise ValueError("matching background preview required")
    p.parent.mkdir(parents=True,exist_ok=True)
    with (p.parent/"submit.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        previous=read_receipt(root,request_id)
        if previous:
            if previous.get("plan")!=plan:
                raise ValueError("request ID already used with different test plan")
            return status_receipt(root,request_id)
        # Single isolated runner: reject rather than silently queue behind a live job.
        with (p.parent/"runner.lock").open("a+b") as runner_lock:
            try:
                fcntl.flock(runner_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return dict(ok=False,status="busy",request_id=request_id)
            from workbench.mcp import control_scan_gate
            if data_id==control_scan_gate.DATA_ID:
                control_scan_gate.assert_new_request(root,request_id)
            # A newly submitted job may not yet have taken runner.lock.
            for prior in history(root,0,100)["jobs"]:
                if prior.get("plan",{}).get("background") and prior["status"] in ("scheduled","running"):
                    live=status_receipt(root,prior["request_id"])
                    if live and live["status"] in ("scheduled","running"):
                        return dict(ok=False,status="busy",request_id=request_id,active_request_id=prior["request_id"])
            row=dict(ok=True,status="scheduled",phase="dispatch",request_id=request_id,plan=plan,
                     submitted_at=time.time(),preview_sha256=preview_sha256,worker_digest=worker_digest(),
                     unit=unit_name(root,request_id))
            write_receipt(root,row)
        try:
            subprocess.run(["systemd-run","--user","--collect","--unit="+row["unit"],
                "--property=Type=exec","--property=KillMode=control-group",
                "--property=RuntimeMaxSec="+str(timeout_seconds+FETCH_TIMEOUT+CHECKOUT_TIMEOUT+60),
                "--working-directory="+str(Path(root).resolve()),sys.executable,"-m",
                "workbench.mcp.engineering_worker","--request-id",request_id],
                capture_output=True,text=True,timeout=10,check=True)
        except (OSError,subprocess.CalledProcessError) as exc:
            latest=read_receipt(root,request_id)
            if latest and latest["status"]=="scheduled":
                row.update(ok=False,status="execution_error",phase="finished",error="worker scheduling failed: "+type(exc).__name__)
                write_receipt(root,row)
                return row
            return latest
        except subprocess.TimeoutExpired:
            # Submission may have reached systemd. Never automatically replay.
            return dict(row,note="dispatch response timed out; inspect receipt, do not replay")
        return read_receipt(root,request_id)
