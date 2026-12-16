import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from benchmarks.b1k2026.evaluation.flexitac import fit_contact_surface,normalized_sdf
# A broad 24x64mm finger surface at z=5mm plus a tiny protrusion at z=15mm.
v=np.array([[-.012,-.032,.005],[.012,-.032,.005],[.012,.032,.005],[-.012,.032,.005],
            [-.012,-.032,-.005],[.012,-.032,-.005],[.012,.032,-.005],[-.012,.032,-.005],
            [0,0,.015],[.001,0,.015],[0,.001,.015]])
f=np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[8,9,10]])
pad,p,valid=fit_contact_surface(v,f,[0,0,1])
assert abs(pad["face_m"]-.005)<1e-6, pad
assert valid.sum()==384,valid.sum()
assert np.allclose(p[:,2],.0064)
assert np.allclose(normalized_sdf([-.001,-.004,.001]),[.5,1,0])
print("PASS: broad inward surface, 384 supported taxels, analytic response")
