"""Exercise native adapter wiring with an explicit simulated API, not Isaac Sim."""
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from benchmarks.b1k2026.evaluation.flexoelectric import sample_robot, Patch, FINGER_NAMES

class View:
    def __init__(self):
        self.force = torch.zeros(5, 6, 3)
        self.calls = []
    def get_contact_force_matrix(self, *, dt):
        self.calls.append(dt)
        return self.force

s0, s1 = object(), object()
v0, v1 = View(), View()
r0 = SimpleNamespace(scene=s0, link_prim_paths=["/scene0/"+p for p in FINGER_NAMES]+["/scene0/wrist"])
r1 = SimpleNamespace(scene=s1, link_prim_paths=["/scene1/"+p for p in FINGER_NAMES]+["/scene1/wrist"])
pairs = {0:set(),1:set()}
def get_pairs(idx, *, query_set, with_set, current_only):
    assert current_only is True and with_set is None
    assert query_set == set((r0,r1)[idx].link_prim_paths[:4])
    return pairs[idx]
api = SimpleNamespace(_CONTACT_VIEW={0:v0,1:v1},
    _ROW_IDX_TO_PATH={0:r0.link_prim_paths,1:r1.link_prim_paths},
    _COL_IDX_TO_PATH={0:["/scene0/wall",*r0.link_prim_paths],
                      1:["/scene1/door",*r1.link_prim_paths]},
    get_contact_pairs=get_pairs)
og = ModuleType("omnigibson")
og.sim = SimpleNamespace(scenes=[s0,s1], get_physics_dt=lambda:1/120)
utils = ModuleType("omnigibson.utils")
usd = ModuleType("omnigibson.utils.usd_utils")
usd.RigidContactAPI = api
sys.modules.update({"omnigibson":og,"omnigibson.utils":utils,"omnigibson.utils.usd_utils":usd})
finger = r1.link_prim_paths[0]
def get():
    result = sample_robot(r1)
    assert result["available"], result
    assert result["physics_dt_s"] == 1/120
    json.dumps(result,allow_nan=False)
    assert len(result["channels"]) == 4 and r1.link_prim_paths[-1] not in result["channels"]
    return result["channels"][finger]
assert get()["charge_c"] == 0
v1.force[0,0] = torch.tensor([3.,4.,0.])
v1.force[0,5] = torch.tensor([999.,0.,0.])  # robot self-contact must stay excluded
v1.force[4,0] = torch.tensor([999.,0.,0.])  # non-finger contact must not be recorded
pairs[1] = {(finger,"/scene1/door")}
assert math.isclose(get()["charge_c"], Patch().response(5)["charge_c"], rel_tol=1e-8)
v1.force.zero_()
assert not get()["available"]
pairs[1].clear()
assert get()["charge_c"] == 0
assert v0.calls == [] and v1.calls == [1/120]*4
assert sample_robot(SimpleNamespace(scene=object(),link_prim_paths=[]))["available"] is False
del api._CONTACT_VIEW[1]
assert sample_robot(r1)["available"] is False
print("PASS: MOCK adapter: four fingers only, self-contact excluded, scene selection, physics dt, 0->5 N->unknown->0, missing view; no simulation launched")
