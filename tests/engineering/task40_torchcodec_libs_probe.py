"""Test fixed system BLAS/LAPACK search directories, without mounting /etc."""
import json,os,subprocess,sys
from pathlib import Path
root=Path("/usr/lib/x86_64-linux-gnu")
out=[]
for flavor in (("blas","lapack"),("openblas-pthread",),("openblas-openmp",),("openblas-serial",)):
    dirs=[str(root/x) for x in flavor]
    row=dict(paths=dirs,exists=[(Path(p)/f).is_file() for p in dirs for f in ("libblas.so.3","liblapack.so.3")])
    if any(row["exists"]):
        q=subprocess.run([sys.executable,"-c","import torch; from torchcodec.decoders import VideoDecoder; print('TORCHCODEC_READY')"],
            capture_output=True,text=True,timeout=20,env=dict(os.environ,LD_LIBRARY_PATH=":".join(dirs),ALBUMENTATIONS_DISABLE_VERSION_CHECK="1"))
        row.update(code=q.returncode,stdout=q.stdout[-750:],stderr=q.stderr[-4500:])
    out.append(row)
(Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"torchcodec_libs.json").write_text(json.dumps(out,indent=2))
