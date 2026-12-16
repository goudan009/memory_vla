import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from benchmarks.b1k2026.evaluation.flexitac import pad_geometry,rasterize,ROWS,COLS

vertices=np.array([[-.012,-.032,-.005],[.012,.032,.005]])
pad=pad_geometry(vertices,[0,0,1])
assert np.allclose(pad["pitch_m"],[.002,.002])
def point(r,c,z=.005):
    return [pad["low_m"][0]+(r+.5)*pad["pitch_m"][0],pad["low_m"][1]+(c+.5)*pad["pitch_m"][1],z]
result=rasterize([point(2,5),point(9,25),point(4,4,-.005),[.1,0,.005]],[2,8,9,9],pad)
grid=np.array(result["values"]).reshape(ROWS,COLS)
assert grid[2,5]==51 and grid[9,25]==204
assert np.count_nonzero(grid)==2
assert result["contact_points"]==2 and result["outside_pad_points"]==2
assert abs(result["pad_force_n"]-10)<1e-6
assert not any(rasterize([],[],pad)["values"])
print("PASS: 12x32 taxel localization, fixed scale, outside-face rejection, empty contact")
