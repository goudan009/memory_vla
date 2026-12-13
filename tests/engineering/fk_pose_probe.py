"""CPU-only, deterministic regression of pose FK math."""
from pathlib import Path
import sys
import runpy
import py_compile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for f in ("whole_body_fk_loss.py","v02_fk_runtime.py","training/v02_fk_submission.py"):
    py_compile.compile(str(ROOT/"benchmarks/b1k2026"/f),cfile="/tmp/fk_pose_"+Path(f).name+".pyc",doraise=True)
scope=runpy.run_path(str(ROOT/"tests/test_whole_body_fk_loss.py"))
count=0
for name, fn in sorted(scope.items()):
    if name.startswith("test_") and callable(fn):
        fn()
        print("PASS",name,flush=True)
        count+=1
assert count==9,count
print("PASS",count,"tests",flush=True)
