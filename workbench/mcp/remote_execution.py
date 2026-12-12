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
from workbench.mcp.runtime_inventory import configured_remote

MAX_SCRIPT=262144
MAX_RESPONSE=36*1024*1024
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

REMOTE = r'''
import base64,hashlib,json,os,select,shutil,signal,stat,subprocess,sys,tempfile,time
from pathlib import Path
def main():
    raw=sys.stdin.buffer.readline(1024*1024)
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
        (source/"probe.py").write_bytes(script)
        argv=[bwrap,"--unshare-all","--die-with-parent","--new-session","--clearenv",
              "--setenv","PATH","/usr/bin:/bin","--setenv","HOME","/tmp",
              "--setenv","CUDA_VISIBLE_DEVICES","","--setenv","PYTHONNOUSERSITE","1",
              "--setenv","PYTHONDONTWRITEBYTECODE","1","--setenv","OMP_NUM_THREADS","2",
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
            uvm=Path("/dev/nvidia-uvm-tools")
            if uvm.exists() and not uvm.is_symlink() and stat.S_ISCHR(uvm.stat().st_mode):
                argv+=["--dev-bind",str(uvm),str(uvm)]
        argv+=["--ro-bind",str(source),"/source","--bind",str(result),"/result",
               "--setenv","MEMORY_VLA_RESULT_DIR","/result","--chdir","/source",str(python),
               "/source/probe.py",*p["args"]]
        log=work/"log"
        timeout=False
        disconnected=False
        with log.open("wb") as stream:
            proc=subprocess.Popen([limiter,"--fsize=8388608","--",*argv],stdin=subprocess.DEVNULL,
                                  stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+p["timeout"]
            try:
                while proc.poll() is None:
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
        if disconnected:
            return
        artifacts={}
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
        print(json.dumps({"exit_code":proc.returncode,"timed_out":timeout,
            "log":base64.b64encode(log.read_bytes()).decode("ascii"),"artifacts":artifacts}))
if __name__=="__main__":
    try: main()
    except Exception as exc:
        print(json.dumps({"error":type(exc).__name__+": "+str(exc)[:300]}))
'''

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
    argv=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=5","-o","ServerAliveInterval=5",
          "-o","ServerAliveCountMax=2",host,"python3 -c "+shlex.quote(gpu_helpers()+REMOTE)]
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=out,stderr=err,start_new_session=True)
        try:
            proc.stdin.write((json.dumps(payload)+"\n").encode())
            proc.stdin.flush()
            code,timed_out,cancelled=wait_process(proc,plan["timeout_seconds"]+30,cancel_file)
        finally:
            proc.stdin.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        if cancelled or timed_out:
            log.write_text("Remote SSH cancelled or timed out; remote watchdog closes on input disconnect.\n")
            return code,timed_out,cancelled
        if code!=0 or out.tell()>MAX_RESPONSE:
            raise RuntimeError("A100 execution transport failed")
        out.seek(0)
        value=json.loads(out.read(MAX_RESPONSE+1))
    if value.get("error"):
        raise RuntimeError(value["error"])
    rawlog=base64.b64decode(value["log"],validate=True)
    if len(rawlog)>8388608:
        raise ValueError("remote log exceeds budget")
    log.write_bytes(rawlog)
    for name,data in value["artifacts"].items():
        if name not in plan["artifacts"]:
            raise ValueError("unexpected remote output")
        raw=base64.b64decode(data,validate=True)
        if len(raw)>4*1024*1024:
            raise ValueError("remote artifact exceeds budget")
        (result/name).write_bytes(raw)
    return value["exit_code"],bool(value["timed_out"]),False
