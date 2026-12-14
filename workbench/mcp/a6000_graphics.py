"""Fixed A6000 graphics diagnostics; no caller-controlled remote command or path."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from workbench.mcp.runtime_inventory import configured_remote

# Executed only on the registered optional simulator. The installation fallback
# is the observed A6000 Isaac 5.1 deployment, not a new install.
REMOTE = r'''
import glob,json,os,re,shutil,signal,subprocess,sys,tempfile
from pathlib import Path

def run(argv, seconds, env=None):
    with tempfile.TemporaryFile() as out:
        try:
            p=subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT,
                env=env, start_new_session=True)
        except OSError:
            return {"returncode":None,"status":"unavailable","output":""}
        try:
            rc=p.wait(timeout=seconds)
            status="ok" if rc==0 else "failed"
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()
            rc=None
            status="timeout"
        out.seek(0,2)
        size=out.tell()
        out.seek(max(0,size-65536))
        return {"returncode":rc,"status":status,
            "output":out.read().decode("utf-8","replace")}

def relevant(result, pattern, limit=35):
    lines=[line.strip()[:400] for line in result.pop("output","").splitlines()
           if re.search(pattern,line,re.I)]
    return dict(result,details=lines[-limit:])

def main(mode):
    roots=[Path("/data/projects/memory_vla/runtime/isaac-sim-5.1"),
           Path("/opt/isaac-sim-5.1")]
    root=next((p for p in roots if (p/"VERSION").is_file() and
               os.access(p/"python.sh",os.X_OK)),None)
    manifests=sorted(set(glob.glob("/etc/vulkan/icd.d/*nvidia*.json")+
                         glob.glob("/usr/share/vulkan/icd.d/*nvidia*.json")))
    if mode=="graphics":
        driver=relevant(run(["nvidia-smi","--query-gpu=name,driver_version,memory.total,memory.free",
                             "--format=csv,noheader"],6),r"NVIDIA")
        vulkan=relevant(run(["vulkaninfo","--summary"],12),
            r"deviceName|driverName|driverInfo|driverVersion|apiVersion|GPU[0-9]|error|failed|warning")
        libs=None
        if root:
            libs=relevant(run(["ldd",str(root/"kit"/"libcarb.so")],5),r"not found|libcarb|libcuda|libvulkan|libnvidia")
        return {"ok":driver["status"]=="ok","status":"diagnostic",
            "isaac_root":str(root) if root else None,"nvidia_icd":manifests,
            "driver":driver,"vulkan":vulkan,"libraries":libs,
            "display_present":bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))}
    if mode!="smoke":
        raise ValueError("unknown fixed mode")
    if root is None:
        return {"ok":False,"status":"isaac_installation_unavailable"}
    # A fresh process, isolated cache and no display inheritance. No package,
    # driver, global settings or other GPU process changes.
    with tempfile.TemporaryDirectory(prefix="memoryvla-a6000-smoke-") as td:
        env=dict(os.environ)
        for key in ("DISPLAY","WAYLAND_DISPLAY","VK_ICD_FILENAMES","VK_DRIVER_FILES"):
            env.pop(key,None)
        for key in ("XDG_CACHE_HOME","XDG_CONFIG_HOME","XDG_DATA_HOME"):
            target=Path(td)/key
            target.mkdir()
            env[key]=str(target)
        if len(manifests)==1:
            env["VK_ICD_FILENAMES"]=manifests[0]
        code=("from isaacsim import SimulationApp\n"
              "app=SimulationApp({'headless':True})\n"
              "try:\n app.update()\n app.update()\n print('MEMORYVLA_ISAAC_SMOKE_OK',flush=True)\n"
              "finally:\n app.close()\n")
        result=run([str(root/"python.sh"),"-c",code],75,env)
        marker="MEMORYVLA_ISAAC_SMOKE_OK" in result["output"]
        clean=result["returncode"]==0 and marker
        result=relevant(result,r"MEMORYVLA_ISAAC_SMOKE_OK|segmentation|fatal|error|failed|RTX|Vulkan|app ready",20)
        return {"ok":clean,"status":"complete" if clean else "smoke_failed",
                "isaac_root":str(root),"nvidia_icd_selected":len(manifests)==1,
                "update_marker":marker,"process":result}

if __name__=="__main__":
    print(json.dumps(main(sys.argv[1])))
'''

def preview(root, mode):
    if mode not in ("graphics","smoke"):
        raise ValueError("unknown A6000 diagnostic")
    host,_=configured_remote(root,"a6000")
    plan={"device":"a6000","mode":mode,"host":host,
          "recipe_sha256":hashlib.sha256(REMOTE.encode()).hexdigest()}
    digest=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    # Do not return the configured SSH login.
    return {"ok":True,"status":"preview","plan":{"device":"a6000","mode":mode,
            "recipe_sha256":plan["recipe_sha256"]},"preview_sha256":digest}

def execute(root, mode):
    if mode not in ("graphics","smoke"):
        raise ValueError("unknown A6000 diagnostic")
    host,_=configured_remote(root,"a6000")
    command="timeout -k 5s 100s python3 -c "+shlex.quote(REMOTE)+" "+shlex.quote(mode)
    try:
        p=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=5",
                          "-o","ConnectionAttempts=1",host,command],
                         capture_output=True,text=True,timeout=110)
        if p.returncode or len(p.stdout)>32768:
            return {"ok":False,"status":"a6000_probe_failed","returncode":p.returncode}
        data=json.loads(p.stdout)
        if not isinstance(data,dict):
            raise ValueError("unexpected probe output")
        return dict(data,device="a6000",mode=mode)
    except subprocess.TimeoutExpired:
        return {"ok":False,"status":"a6000_probe_timeout"}
    except (OSError,ValueError):
        return {"ok":False,"status":"a6000_probe_unavailable"}
