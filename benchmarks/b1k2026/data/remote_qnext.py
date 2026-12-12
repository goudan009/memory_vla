"""Bounded registered qnext dataset build on the existing training server."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from .manifest import digest
HOST='172.28.62.17'
BASE=Path('/nvme3/projects/memory_vla/deployments/b1k2026_snapshots')
PYTHON='/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python'
FILES=('benchmarks/b1k2026/data/realized_a100.py','benchmarks/b1k2026/data/realized_actions.py',
       'benchmarks/b1k2026/data/manifest.py','benchmarks/b1k2026/data/audit.py',
       'benchmarks/b1k2026/relative_quantile.py')

def deployment(root):
    state=json.loads((Path(root)/'outputs/shared/training_dashboard/b1k2026/sync_state.json').read_text())
    sha=state.get('digest','')
    if state.get('host')!=HOST or state.get('state')!='synced' or not re.fullmatch('[a-f0-9]{64}',sha):
        raise ValueError('deploy fixed A100 source before qnext preparation')
    snapshot=BASE/sha
    if state.get('source_snapshot')!=str(snapshot):raise ValueError('invalid A100 snapshot')
    files={p:digest(Path(root)/p) for p in FILES}
    return dict(host=HOST,snapshot=str(snapshot),files=files)

def run(spec,output):
    if spec.get('host')!=HOST:raise ValueError('invalid registered host')
    snapshot=Path(spec['snapshot'])
    if snapshot.parent!=BASE or not re.fullmatch('[a-f0-9]{64}',snapshot.name) or set(spec['files'])!=set(FILES):
        raise ValueError('invalid registered snapshot')
    # Verify the frozen remote source bytes before executing the fixed module.
    code='import hashlib,json,sys;from pathlib import Path;r=Path(sys.argv[1]);m=json.loads(sys.argv[2]);assert all(hashlib.sha256((r/p).read_bytes()).hexdigest()==h for p,h in m.items()), "remote source mismatch"'
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',HOST]
    subprocess.run(ssh+[shlex.join(['python3','-c',code,str(snapshot),json.dumps(spec['files'])])],check=True,timeout=30)
    cmd=shlex.join(['env','CUDA_VISIBLE_DEVICES=','PYTHONPATH='+str(snapshot),PYTHON,'-u','-m','benchmarks.b1k2026.data.realized_a100'])
    result=None
    with subprocess.Popen(ssh+[cmd],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
            if line.startswith('QNEXT_A100_RESULT '):result=json.loads(line[len('QNEXT_A100_RESULT '):])
        if proc.wait()!=0 or not result or result.get('passed') is not True:raise RuntimeError('A100 qnext build or acceptance failed')
    p=Path(output);temp=p.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2));os.replace(temp,p)
