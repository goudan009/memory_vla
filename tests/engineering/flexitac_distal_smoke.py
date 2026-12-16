import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from benchmarks.b1k2026.evaluation.flexitac import fit_fixed_distal_surface, normalized_sdf
# Distal face at measured contact Y, plus larger disjoint proximal face.
for number,sign in [(1,-1),(2,1)]:
    y=sign*.014
    v=np.array([[-.012,y,-.065],[.012,y,-.065],[.012,y,-.005],[-.012,y,-.005],
                [-.02,sign*.03,.02],[.02,sign*.03,.02],[.02,sign*.03,.08],[-.02,sign*.03,.08]])
    f=np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
    if sign==1:f=f[:,::-1]
    pad,p,valid=fit_fixed_distal_surface(v,f,number)
    assert valid.sum()==384,valid.sum()
    assert pad["normal_sign"]==sign,pad
    assert np.allclose(p[:,1],y+sign*.0014)
    assert p[:,2].max()<0
    assert np.allclose(normalized_sdf([-.001,-.004,.001]),[.5,1,0])
print("PASS: fixed distal mount, both mirrored fingers, full surface support, SDF analytic response")
