"""Fixed CUDA driver initialization diagnostic; no model or tensor allocation."""
import ctypes
import json
import os
from pathlib import Path
import tempfile
import threading

def collect():
    out={}
    def check(name,fn):
        try: out[name]={"ok":True,"value":fn()}
        except (OSError,ValueError,RuntimeError) as exc:
            out[name]={"ok":False,"error":type(exc).__name__,"errno":getattr(exc,"errno",None)}
    def read_comm():
        tid=threading.get_native_id()
        path=Path("/proc/self/task")/str(tid)/"comm"
        current=path.read_text()
        path.write_text(current)
        return True
    def memfd():
        fd=os.memfd_create("mcp-cuda-probe")
        try: os.write(fd,b"x");return True
        finally: os.close(fd)
    def shm():
        with tempfile.TemporaryFile(dir="/dev/shm") as f:
            f.write(b"x")
            return True
    def cuda():
        lib=ctypes.CDLL("libcuda.so.1")
        lib.cuInit.argtypes=[ctypes.c_uint]
        lib.cuInit.restype=ctypes.c_int
        code=lib.cuInit(0)
        count=ctypes.c_int()
        count_code=lib.cuDeviceGetCount(ctypes.byref(count)) if code==0 else None
        return {"cuInit":code,"cuDeviceGetCount":count_code,"device_count":count.value if count_code==0 else None}
    check("apparmor",lambda:Path("/proc/self/attr/current").read_text().strip()[:200])
    check("process_security",lambda:{k:v.strip() for k,v in (line.split(":",1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line) if k in ("Seccomp","Seccomp_filters","NoNewPrivs")})
    check("self_thread_comm_write",read_comm)
    check("memfd_create",memfd)
    check("private_shm_write",shm)
    check("cuda_driver",cuda)
    out["device_nodes"]={p.name:os.access(p,os.R_OK|os.W_OK) for p in Path("/dev").glob("nvidia*") if p.is_char_device()}
    out["cuda_visible_devices"]=os.environ.get("CUDA_VISIBLE_DEVICES")
    return out

if __name__=="__main__":
    print(json.dumps(collect(),sort_keys=True))
