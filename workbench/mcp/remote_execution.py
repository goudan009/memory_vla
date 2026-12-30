"""Bounded A100 standalone script execution, using the registered SSH host.

The existing engineering worker owns the request, timeout and output receipt.
The remote wrapper accepts only a single exact committed script and literal args.
"""
import base64
import hashlib
import inspect
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import time
from workbench.mcp.runtime_inventory import configured_remote

MAX_SCRIPT=262144
MAX_RESPONSE=36*1024*1024
MAX_REQUEST=18*1024*1024
ROOT=Path(__file__).resolve().parents[2]

def identity():
    host,profiles=configured_remote(ROOT)
    if "native" not in profiles:
        raise ValueError("A100 native Python not registered")
    return hashlib.sha256(json.dumps([host,profiles["native"]]).encode()).hexdigest()

def gpu_helpers():
    # Share the exact local UUID/minor validation and device mount policy.
    from workbench.mcp.isolated_tests import gpu_identity,gpu_mounts
    return "import re,stat,subprocess\nfrom pathlib import Path\n"+inspect.getsource(gpu_identity)+"\n"+inspect.getsource(gpu_mounts)+r"""
def assert_idle(identity):
    p=subprocess.run(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],
                     capture_output=True,text=True,timeout=5,check=True)
    for line in p.stdout.splitlines():
        if not line.strip(): continue
        fields=[x.strip() for x in line.split(",")]
        if len(fields)!=2 or not fields[0].startswith("GPU-") or not fields[1].isdigit():
            raise ValueError("A100 process telemetry unavailable")
        if fields[0]==identity["uuid"]:
            raise ValueError("selected A100 GPU has a live compute process")
"""

def remote_gpu_identity(index):
    if type(index) is not int or not 0<=index<=63:
        raise ValueError("explicit A100 GPU index required")
    host,_=configured_remote(ROOT)
    code=gpu_helpers()+"\nimport json,sys\nidentity=gpu_identity(int(sys.argv[1]))\nassert_idle(identity)\nprint(json.dumps(identity))"
    p=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=5",host,
                      "python3 -c "+shlex.quote(code)+" "+str(index)],capture_output=True,text=True,timeout=20)
    if p.returncode:
        raise ValueError("A100 GPU not available or busy")
    value=json.loads(p.stdout)
    if value.get("index")!=index:
        raise ValueError("remote GPU identity mismatch")
    return value

# This fixed host-side probe is compiled into the trusted runner. Never run
# the caller's committed script outside bubblewrap.
CUDA_ENVIRONMENT_PROBE = "\"\"\"Fixed CUDA driver initialization diagnostic; no model or tensor allocation.\"\"\"\nimport ctypes\nimport json\nimport os\nfrom pathlib import Path\nimport tempfile\nimport threading\n\ndef collect():\n    out={}\n    def check(name,fn):\n        try: out[name]={\"ok\":True,\"value\":fn()}\n        except (OSError,ValueError,RuntimeError) as exc:\n            out[name]={\"ok\":False,\"error\":type(exc).__name__,\"errno\":getattr(exc,\"errno\",None)}\n    def read_comm():\n        tid=threading.get_native_id()\n        path=Path(\"/proc/self/task\")/str(tid)/\"comm\"\n        current=path.read_text()\n        path.write_text(current)\n        return True\n    def memfd():\n        fd=os.memfd_create(\"mcp-cuda-probe\")\n        try: os.write(fd,b\"x\");return True\n        finally: os.close(fd)\n    def shm():\n        with tempfile.TemporaryFile(dir=\"/dev/shm\") as f:\n            f.write(b\"x\")\n            return True\n    def cuda():\n        lib=ctypes.CDLL(\"libcuda.so.1\")\n        lib.cuInit.argtypes=[ctypes.c_uint]\n        lib.cuInit.restype=ctypes.c_int\n        code=lib.cuInit(0)\n        count=ctypes.c_int()\n        count_code=lib.cuDeviceGetCount(ctypes.byref(count)) if code==0 else None\n        return {\"cuInit\":code,\"cuDeviceGetCount\":count_code,\"device_count\":count.value if count_code==0 else None}\n    check(\"apparmor\",lambda:Path(\"/proc/self/attr/current\").read_text().strip()[:200])\n    check(\"process_security\",lambda:{k:v.strip() for k,v in (line.split(\":\",1) for line in Path(\"/proc/self/status\").read_text().splitlines() if \":\" in line) if k in (\"Seccomp\",\"Seccomp_filters\",\"NoNewPrivs\")})\n    check(\"self_thread_comm_write\",read_comm)\n    check(\"memfd_create\",memfd)\n    check(\"private_shm_write\",shm)\n    check(\"cuda_driver\",cuda)\n    out[\"device_nodes\"]={p.name:os.access(p,os.R_OK|os.W_OK) for p in Path(\"/dev\").glob(\"nvidia*\") if p.is_char_device()}\n    out[\"cuda_visible_devices\"]=os.environ.get(\"CUDA_VISIBLE_DEVICES\")\n    return out\n\nif __name__==\"__main__\":\n    print(json.dumps(collect(),sort_keys=True))\n"

REMOTE = r'''
import base64,hashlib,json,os,select,shutil,signal,stat,subprocess,sys,tempfile,time
from pathlib import Path
def main():
    raw=sys.stdin.buffer.readline(18*1024*1024+1)
    if len(raw)>18*1024*1024 or not raw.endswith(b"\n"):
        raise ValueError("remote source payload exceeds budget")
    p=json.loads(raw)
    script=base64.b64decode(p["script"],validate=True)
    if len(script)>262144 or hashlib.sha256(script).hexdigest()!=p["script_sha256"]:
        raise ValueError("script identity mismatch")
    python=Path(p["python"])
    prefix=python.parent.parent
    root=prefix.resolve(strict=True)
    exe=python.resolve(strict=True)
    lib=(prefix/"lib").resolve(strict=True)
    if (root!=prefix or not exe.is_file() or not lib.is_dir() or not lib.is_relative_to(root)
            or not (exe.is_relative_to(root) or exe.is_relative_to("/usr/bin"))):
        raise ValueError("registered A100 environment not safe to mount")
    bwrap=shutil.which("bwrap")
    limiter=shutil.which("prlimit")
    if not bwrap or not limiter:
        raise ValueError("remote sandbox prerequisites unavailable")
    with tempfile.TemporaryDirectory(prefix="memory-vla-remote-engineering-") as tmp:
        work=Path(tmp)
        source=work/"source"
        result=work/"result"
        source.mkdir()
        result.mkdir()
        entry="probe.py"
        bundle=p.get("source_bundle")
        if bundle is None:
            (source/entry).write_bytes(script)
        else:
            entry=p["entry"]
            if not isinstance(bundle,dict) or len(bundle)>1800 or entry not in bundle:
                raise ValueError("invalid source bundle")
            size=0
            for name,item in bundle.items():
                if not valid_source_name(name):
                    raise ValueError("invalid source member")
                data=base64.b64decode(item["content"],validate=True)
                size+=len(data)
                if len(data)>1024*1024 or size>12*1024*1024 or hashlib.sha256(data).hexdigest()!=item["sha256"]:
                    raise ValueError("source bundle integrity or size mismatch")
                target=source/name
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(data)
            if (source/entry).read_bytes()!=script:
                raise ValueError("entry identity mismatch")
        argv=[bwrap,"--unshare-all","--die-with-parent","--new-session","--clearenv",
              "--setenv","PATH","/usr/bin:/bin","--setenv","HOME","/tmp",
              "--setenv","CUDA_VISIBLE_DEVICES","","--setenv","PYTHONNOUSERSITE","1",
              "--setenv","PYTHONDONTWRITEBYTECODE","1","--setenv","PYTHONUNBUFFERED","1","--setenv","OMP_NUM_THREADS","2",
              "--setenv","OPENBLAS_NUM_THREADS","2","--setenv","MKL_NUM_THREADS","2",
              "--ro-bind","/usr","/usr"]
        for name in ("/bin","/lib","/lib64","/sbin"):
            if Path(name).is_symlink():
                argv+=["--symlink",os.readlink(name),name]
            elif Path(name).is_dir():
                argv+=["--ro-bind",name,name]
        if Path("/etc/ld.so.cache").is_file():
            argv+=["--ro-bind","/etc/ld.so.cache","/etc/ld.so.cache"]
        argv+=["--ro-bind",str(exe),str(python),"--ro-bind",str(lib),str(prefix/"lib")]
        cfg=prefix/"pyvenv.cfg"
        if cfg.is_file() and not cfg.is_symlink():
            argv+=["--ro-bind",str(cfg),str(cfg)]
        argv+=["--proc","/proc","--dev","/dev","--tmpfs","/tmp"]
        if p.get("gpu"):
            assert_idle(p["gpu"])
            argv+=gpu_mounts(p["gpu"])
            # CUDA on A100 can need hardware topology and driver metadata
            # even when just one GPU character device is exposed.
            for name in ("/sys/devices","/sys/bus/pci","/proc/driver/nvidia/gpus","/proc/driver/nvidia/version"):
                if Path(name).exists():
                    argv+=["--ro-bind",name,name]
            # CUDA probes loaded module state before opening device nodes.
            # Expose only the read-only state files, never the module tree
            # or writable module parameters.
            for module in ("nvidia","nvidia_uvm"):
                state="/sys/module/"+module+"/initstate"
                if Path(state).is_file():
                    argv+=["--ro-bind",state,state]
            uvm=Path("/dev/nvidia-uvm-tools")
            if uvm.exists() and not uvm.is_symlink() and stat.S_ISCHR(uvm.stat().st_mode):
                argv+=["--dev-bind",str(uvm),str(uvm)]
        if p.get("train002") is not None:
            argv += a100_read_only_mounts(p["train002"])
        scan=p.get("control_scan")
        if scan is not None:
            if p.get("gpu") or p.get("train002") is not None or entry!=SCAN_ENTRY or p["args"]!=SCAN_ARGS:
                raise ValueError("fixed scan execution identity mismatch")
            registry_file=work/"stage_registry.json"
            registry_file.write_bytes(base64.b64decode(p["scan_registry"],validate=True))
            argv += a100_scan_mounts(scan,registry_file)
        argv+=["--ro-bind",str(source),"/source","--bind",str(result),"/result",
               "--setenv","MEMORY_VLA_RESULT_DIR","/result","--chdir","/source",str(python),
               *(["-m",SCAN_MODULE] if scan is not None else ["/source/"+entry]),*p["args"]]
        if bundle is not None:
            at=argv.index("--chdir")
            argv[at:at]=["--setenv","PYTHONPATH","/source:/source/src"]
        log=work/"log"
        native_probe=None
        if p.get("cuda_environment_diagnostic"):
            if not p.get("gpu"):
                raise ValueError("CUDA environment diagnostic requires a selected GPU")
            assert_idle(p["gpu"])
            # The only host-side code is the fixed driver/prerequisite probe.
            # The submitted script remains isolated and cannot change this code.
            env={"PATH":"/usr/bin:/bin","LANG":"C","CUDA_VISIBLE_DEVICES":p["gpu"]["uuid"]}
            tracer=shutil.which("strace",path="/usr/bin:/bin")
            trace_args=["-f","-qq","-s","128","-e","trace=%file,ioctl,connect,prctl"]
            native_argv=[str(python),"-c",CUDA_ENVIRONMENT_PROBE]
            if tracer and Path(tracer).is_relative_to("/usr"):
                native_argv=[tracer,*trace_args,"-o",str(result/"native-trace.log"),*native_argv]
                # Trace inside the existing namespace, not outside it.
                at=argv.index("--chdir")+2
                argv[at:at]=[tracer,*trace_args,"-o","/result/isolated-trace.log"]
            try:
                native=subprocess.run(native_argv,
                    stdin=subprocess.DEVNULL,capture_output=True,text=True,env=env,timeout=12)
                native_probe={"exit_code":native.returncode,"stdout":native.stdout[:8192],"stderr":native.stderr[:2000],"strace_available":bool(tracer)}
            except (OSError,subprocess.SubprocessError) as exc:
                native_probe={"error":type(exc).__name__}
            assert_idle(p["gpu"])
        timeout=False
        disconnected=False
        # Keep the structured final response on stdout. Only trusted wrapper
        # copies bounded sandbox output to stderr, which SSH streams live.
        if native_probe is not None:
            sys.stderr.buffer.write(("NATIVE CUDA PROBE: "+json.dumps(native_probe)+"\nISOLATED CUDA PROBE:\n").encode())
            sys.stderr.buffer.flush()
        log.touch()
        with log.open("wb") as stream, log.open("rb") as reader:
            def drain_log():
                while True:
                    block=reader.read(65536)
                    if not block:
                        break
                    sys.stderr.buffer.write(block)
                sys.stderr.buffer.flush()
            proc=subprocess.Popen([limiter,"--fsize=8388608","--",*argv],stdin=subprocess.DEVNULL,
                                  stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+p["timeout"]
            try:
                while proc.poll() is None:
                    drain_log()
                    if time.monotonic()>=deadline:
                        timeout=True
                        break
                    if select.select([sys.stdin],[],[],0.2)[0]:
                        # Input protocol is one line; EOF or further bytes cancel.
                        disconnected=True
                        break
            finally:
                if proc.poll() is None:
                    try: os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                proc.wait(timeout=5)
                drain_log()
        # An input EOF is the cancellation request, not proof of cancellation.
        # Reply only after the owned process group has been killed and reaped.
        artifacts={}
        if disconnected:
            print(json.dumps({"exit_code":proc.returncode,"timed_out":False,
                "cancelled":True,"log":"","artifacts":{}}),flush=True)
            return
        for name in p["artifacts"]:
            try:
                fd=os.open(result/name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
                with os.fdopen(fd,"rb") as stream:
                    info=os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_size>4*1024*1024:
                        continue
                    data=stream.read(4*1024*1024+1)
                    if len(data)<=4*1024*1024:
                        artifacts[name]=base64.b64encode(data).decode("ascii")
            except OSError:
                pass
        rawlog=log.read_bytes()
        if native_probe is not None:
            rawlog=(("NATIVE CUDA PROBE: "+json.dumps(native_probe)+"\nISOLATED CUDA PROBE:\n").encode()+rawlog)[:8388608]
        print(json.dumps({"exit_code":proc.returncode,"timed_out":timeout,
            "cancelled":False,"log":base64.b64encode(rawlog).decode("ascii"),"artifacts":artifacts}),flush=True)
if __name__=="__main__":
    try: main()
    except Exception as exc:
        print(json.dumps({"error":type(exc).__name__+": "+str(exc)[:300]}))
'''

def wait_remote(proc, timeout_seconds, cancel_file):
    """Close only this SSH input channel, then await remote exit acknowledgement."""
    deadline=time.monotonic()+timeout_seconds
    while True:
        code=proc.poll()
        if code is not None:
            return code, None
        reason="cancel" if cancel_file.exists() else "timeout" if time.monotonic()>=deadline else None
        if reason:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                return proc.wait(timeout=10), reason
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("A100 "+reason+" requested; remote exit not confirmed") from exc
        try:
            return proc.wait(timeout=0.25), None
        except subprocess.TimeoutExpired:
            pass


def confirmed_result(value, reason):
    if not isinstance(value,dict) or type(value.get("exit_code")) is not int or type(value.get("timed_out")) is not bool or type(value.get("cancelled")) is not bool:
        raise RuntimeError("A100 terminal response invalid; remote exit not confirmed")
    if value["cancelled"]:
        if reason not in ("cancel","timeout"):
            raise RuntimeError("A100 remote input disconnected unexpectedly")
        return value["exit_code"],reason=="timeout",reason=="cancel"
    return value["exit_code"],value["timed_out"],False


def run(work,result,log,plan,cancel_file,wait_process):
    host,profiles=configured_remote(ROOT)
    if identity()!=plan["remote_identity"]:
        raise ValueError("registered A100 configuration changed since preview")
    script=(work/plan["test_files"][0]).resolve(strict=True)
    if not script.is_relative_to(work) or not script.is_file() or script.stat().st_size>MAX_SCRIPT:
        raise ValueError("invalid standalone remote script")
    raw=script.read_bytes()
    payload=dict(script=base64.b64encode(raw).decode("ascii"),script_sha256=hashlib.sha256(raw).hexdigest(),
        python=profiles["native"],args=plan["args"],artifacts=plan["artifacts"],timeout=plan["timeout_seconds"],gpu=plan.get("gpu_input"))
    bundle_note=b""
    from workbench.mcp import control_scan_gate as scan_gate
    data_input=plan.get("data_input")
    fixed_scan=isinstance(data_input,dict) and data_input.get("data_id")==scan_gate.DATA_ID
    if fixed_scan:
        bundle=scan_gate.source_bundle(work)
        payload["source_bundle"]=bundle
        payload["entry"]=plan["test_files"][0]
        bundle_note=b"Fixed approved Task40 scanner source bundle\n"
    elif plan["runtime_profile"] in ("a100_repo_cpu","a100_repo_gpu"):
        from workbench.mcp.remote_source import build
        bundle,omitted=build(work,plan["test_files"][0])
        payload["source_bundle"]=bundle
        bundle_note=("Committed source bundle: "+json.dumps({"files":len(bundle),"excluded_tracked_symlinks":omitted})+"\n").encode()
        payload["entry"]=plan["test_files"][0]
    if plan["runtime_profile"]=="a100_gpu" and plan["test_files"]==["tests/engineering/cuda_environment_probe.py"]:
        payload["cuda_environment_diagnostic"]=True
    from workbench.mcp.remote_source import valid_source_name,SOURCE_ROOTS,SOURCE_PATH
    source_policy="SOURCE_ROOTS="+repr(SOURCE_ROOTS)+"\nSOURCE_PATH=re.compile("+repr(SOURCE_PATH.pattern)+")\n"+inspect.getsource(valid_source_name)+"\n"
    gradient_policy=""
    scan_policy=""
    if fixed_scan:
        verified=scan_gate.plan_identity(plan["branch"],plan["expected_commit"],None,
            plan["runtime_profile"],plan["test_files"][0],plan["args"],plan["artifacts"],
            plan["timeout_seconds"],plan.get("background"),data_input.get("split"),None)
        if verified!=data_input or plan.get("gpu_input") or "source_bundle" not in payload:
            raise ValueError("fixed scan approved input identity mismatch")
        payload["control_scan"]=verified
        payload["scan_registry"]=scan_gate.registry_payload(verified)
        scan_policy="".join(f"{name}={getattr(scan_gate,name)!r}\n" for name in
            ("MANIFEST","DATA_SHA256","REGISTRY_SHA256","QNEXT","VIDEO_ROOT","SPLITS"))
        scan_policy+=f"SCAN_ENTRY={scan_gate.ENTRY!r}\nSCAN_MODULE={scan_gate.MODULE!r}\nSCAN_ARGS={scan_gate.ARGS!r}\n"
        scan_policy+="\n".join(inspect.getsource(getattr(scan_gate,name)) for name in
            ("digest","regular_bytes","canonical_registry","a100_scan_mounts"))+"\n"
    elif data_input is not None:
        from workbench.mcp import train002_gradient_gate as gradient
        verified=gradient.plan_identity(plan["branch"],plan["expected_commit"],None,
            plan["runtime_profile"],plan["test_files"][0],plan["args"],plan["artifacts"],
            plan["timeout_seconds"],plan.get("background"),data_input.get("split"),None)
        if verified!=data_input or plan.get("gpu_input") or "source_bundle" not in payload:
            raise ValueError("Train002 approved input identity mismatch")
        # Override only these three archived, byte-for-byte original modules
        # within this disposable bundle, never in the live project or main.
        for name, digest in {"benchmarks/b1k2026/v04_lookahead.py":"0133537234b1c2f734fd41ad28fb74329fa3e0c392eec08a1733924b409ede64","benchmarks/b1k2026/training/v04_lookahead_submission.py":"3f201ca902c35e4339335b39e33fa32b84f08a21c318ae9d86d77eb04bac4cc1","benchmarks/b1k2026/v04_lookahead_runtime.py":"84e54efb63664b2d19061aa707d748fab14f259fa5fc67a952981bb7e2ec24a6"}.items():
            archived=payload["source_bundle"].get("tests/engineering/train002_exact_source/"+name)
            if not archived or archived.get("sha256")!=digest or name not in payload["source_bundle"]:
                raise ValueError("Train002 archived production adapter mismatch: "+name)
            payload["source_bundle"][name]=archived
        payload["train002"]=verified
        gradient_policy="".join(f"{name}={getattr(gradient,name)!r}\n" for name in
            ("CONFIG","RUN","QNEXT","NATIVE","CHECKPOINT_FILES","DATA_SHA256",
             "COSMOS_CACHE","COSMOS_MODEL","COSMOS_REVISION","COSMOS_FILES",
             "VALIDATION_VIDEO_SOURCE","VALIDATION_VIDEOS"))
        gradient_policy=("import hashlib,json,stat\n"+gradient_policy
            +inspect.getsource(gradient.cosmos_bindings)+"\n"
            +inspect.getsource(gradient.validation_video_bindings)+"\n"
            +inspect.getsource(gradient.train002_decode_env)+"\n"
            +inspect.getsource(gradient.a100_read_only_mounts)+"\n")
    remote_code="CUDA_ENVIRONMENT_PROBE = "+repr(CUDA_ENVIRONMENT_PROBE)+"\n"+gpu_helpers()+source_policy+gradient_policy+scan_policy+REMOTE
    encoded=(json.dumps(payload)+"\n").encode()
    if len(encoded)>MAX_REQUEST:
        raise ValueError("remote source request exceeds budget")
    argv=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=5","-o","ServerAliveInterval=5",
          "-o","ServerAliveCountMax=2",host,"python3 -c "+shlex.quote(remote_code)]
    # stderr is the durable live log, append-only so existing byte offsets
    # remain valid even if the SSH transport fails or cancellation is requested.
    with tempfile.TemporaryFile() as out, log.open("xb",buffering=0) as live:
        live.write(bundle_note)
        proc=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=out,stderr=live,start_new_session=True)
        try:
            proc.stdin.write(encoded)
            proc.stdin.flush()
            code,reason=wait_remote(proc,plan["timeout_seconds"]+45,cancel_file)
        finally:
            if not proc.stdin.closed:
                try: proc.stdin.close()
                except OSError: pass
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        if code!=0 or out.tell()>MAX_RESPONSE:
            raise RuntimeError("A100 execution transport failed; remote exit not confirmed")
        out.seek(0)
        value=json.loads(out.read(MAX_RESPONSE+1))
    if value.get("error"):
        raise RuntimeError(value["error"])
    rawlog=base64.b64decode(value["log"],validate=True)
    if len(rawlog)>8388608:
        raise ValueError("remote log exceeds budget")
    outcome=confirmed_result(value,reason)
    # Do not replace the streamed log: doing so would invalidate reader cursors.
    for name,data in value["artifacts"].items():
        if name not in plan["artifacts"]:
            raise ValueError("unexpected remote output")
        raw=base64.b64decode(data,validate=True)
        if len(raw)>4*1024*1024:
            raise ValueError("remote artifact exceeds budget")
        (result/name).write_bytes(raw)
    return outcome
