"""Read-only engineering runtime inventory using registered host configuration.
No package installation, arbitrary remote commands or credential output.
"""
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

PROBE = r'''
import json,os,shutil,subprocess,sys
from pathlib import Path
def command(argv,timeout=8):
    try:
        p=subprocess.run(argv,capture_output=True,text=True,timeout=timeout,env={"PATH":"/usr/bin:/bin","LANG":"C","CUDA_VISIBLE_DEVICES":""})
        return {"ok":p.returncode==0,"value":p.stdout.strip()[:300] if p.returncode==0 else None}
    except (OSError,subprocess.SubprocessError):
        return {"ok":False,"value":None}
def probe(paths):
    rows=[]
    for label,value in paths.items():
        path=Path(value)
        valid=path.is_absolute() and path.is_file() and os.access(path,os.X_OK)
        version=command([str(path),"--version"]) if valid else {"ok":False,"value":None}
        rows.append({"id":label,"available":bool(valid and version["ok"]),"python_version":version["value"]})
    tools={name:bool(shutil.which(name)) for name in ("bwrap","prlimit","nvidia-smi","ffmpeg","git")}
    sandbox=False
    if tools["bwrap"]:
        sandbox=command(["bwrap","--unshare-all","--ro-bind","/usr","/usr","--ro-bind","/lib","/lib","--ro-bind-try","/lib64","/lib64","--proc","/proc","--dev","/dev","/usr/bin/true"])["ok"]
    return {"runtimes":rows,"tools":tools,"sandbox_smoke":sandbox}
if __name__=="__main__":
    print(json.dumps(probe(json.load(sys.stdin))))
'''

def configured_remote(root, device_id="a100"):
    config=Path(root)/"configs/workbench_devices.json"
    data=json.loads(config.read_text())
    device=data.get(device_id) or {}
    host=device.get("host")
    if not isinstance(host,str) or not re.fullmatch(r"(?:[A-Za-z0-9_.-]+@)?[A-Za-z0-9][A-Za-z0-9_.-]*",host):
        raise ValueError("registered remote host unavailable")
    profiles={"system":"/usr/bin/python3"}
    for key,section in (("native",device.get("b1k2026") or {}),("legacy",device.get("paths") or {})):
        value=section.get("python")
        if isinstance(value,str) and Path(value).is_absolute():
            profiles[key]=value
    if device_id == "a6000":
        value=(device.get("evaluation") or {}).get("environment", {}).get("B1K_PYTHON")
        if isinstance(value,str) and Path(value).is_absolute():
            profiles["configured_sim"]=value
        value=(device.get("b1k2026") or {}).get("behavior_python")
        if isinstance(value,str) and Path(value).is_absolute():
            profiles["native_sim"]=value
    return host,profiles

def invoke(argv,profiles,timeout=30):
    p=subprocess.run(argv,input=json.dumps(profiles),capture_output=True,text=True,timeout=timeout)
    if p.returncode or len(p.stdout)>16384:
        return dict(ok=False,error="runtime probe failed")
    value=json.loads(p.stdout)
    return dict(ok=True,**value)

def inventory(root):
    from workbench.mcp.isolated_tests import B1K_CPU_PREFIXES,GR00T_CPU_PREFIX
    local={"service":sys.executable,"gr00t":str(GR00T_CPU_PREFIX/"bin/python")}
    local.update({"b1k_"+str(i+1):str(p/"bin/python") for i,p in enumerate(B1K_CPU_PREFIXES)})
    rows=[]
    try:
        rows.append(dict(host="4090",**invoke([sys.executable,"-c",PROBE],local)))
    except (OSError,ValueError,subprocess.SubprocessError):
        rows.append(dict(host="4090",ok=False,error="local runtime probe unavailable"))
    try:
        host,profiles=configured_remote(root)
        argv=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=5",host,"python3 -c "+shlex.quote(PROBE)]
        rows.append(dict(host="A100",**invoke(argv,profiles)))
    except (OSError,ValueError,subprocess.SubprocessError):
        rows.append(dict(host="A100",ok=False,error="registered remote runtime probe unavailable"))
    required_ok=all(r["ok"] for r in rows)
    # An optional simulator may be powered off. Never change required-host health.
    try:
        devices=json.loads((Path(root)/"configs/workbench_devices.json").read_text())
    except (OSError,ValueError):
        devices={}
    if devices.get("a6000"):
        try:
            host,profiles=configured_remote(root,"a6000")
            argv=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=3","-o","ConnectionAttempts=1",host,"python3 -c "+shlex.quote(PROBE)]
            rows.append(dict(host="A6000",optional=True,**invoke(argv,profiles,timeout=20)))
        except (OSError,ValueError,subprocess.SubprocessError):
            rows.append(dict(host="A6000",optional=True,ok=False,error="optional simulator runtime probe unavailable"))
    return dict(ok=required_ok,status="ok" if required_ok else "partial",hosts=rows,
                note="Read-only prerequisite probe; no packages installed or GPU workload launched.")
