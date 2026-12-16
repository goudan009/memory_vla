import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from benchmarks.b1k2026.evaluation.flexitac import fit_v2_distal_surface
for number,sign in [(1,-1),(2,1)]:
    y=sign*.014
    # 24 x 48 mm real surface; standard 24 x 64 mm nominal array.
    v=np.array([[-.012,y,-.052],[.012,y,-.052],[.012,y,-.004],[-.012,y,-.004],
                [-.02,sign*.03,.02],[.02,sign*.03,.02],[.02,sign*.03,.08],[-.02,sign*.03,.08]])
    f=np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
    if sign==1:f=f[:,::-1]
    pad,p,valid=fit_v2_distal_surface(v,f,number)
    assert pad["pitch_m"]==[.002,.002]
    assert 288<=valid.sum()<=300,valid.sum()  # edge-centered taxels can include both endpoints
    assert np.allclose(p[valid,1],y+sign*.0014)
    assert np.all(p[valid,2]>=-.052-1e-7) and np.all(p[valid,2]<=-.004+1e-7)
    assert np.array_equal(np.unpackbits(np.frombuffer(bytes.fromhex(pad["support_mask_hex"]),dtype=np.uint8),bitorder="little").astype(bool),valid)
    assert len(bytes.fromhex(pad["normal_depth_um_hex"]))==768
print("PASS: fixed 2mm grid; shorter surface has explicit unsupported cells; mirrored mounting")
