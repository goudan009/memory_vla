"""Read-only TorchCodec import diagnostics in the same A100 CPU sandbox."""
import ctypes
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

result={"python":list(sys.version_info[:3]),"packages":{},"libs":{},"ldd":{}}
for package in ("torch","torchcodec"):
    try: result["packages"][package]=metadata.version(package)
    except metadata.PackageNotFoundError: result["packages"][package]=None
for major in (55,56,57,58,59,60,61):
    for family in ("avutil","avcodec","avformat"):
        lib=f"lib{family}.so.{major}"
        try:
            ctypes.CDLL(lib)
            result["libs"][lib]="present"
        except OSError: pass
try:
    import torchcodec
    from torchcodec.decoders import VideoDecoder
    result["torchcodec_import"]="ok"
except Exception:
    result["torchcodec_import"]=traceback.format_exc()[-10000:]
spec=importlib.util.find_spec("torchcodec")
if spec is not None and spec.submodule_search_locations:
    package=Path(spec.submodule_search_locations[0])
    for p in sorted(package.glob("libtorchcodec*.so"))[:12]:
        x=subprocess.run(["/usr/bin/ldd",str(p)],capture_output=True,text=True,timeout=5,check=False)
        result["ldd"][p.name]=[l.strip() for l in x.stdout.splitlines() if "not found" in l or "libav" in l or "libswscale" in l]
(Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"torchcodec_env.json").write_text(json.dumps(result,indent=2))
