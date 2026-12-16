"""Regression for extraction of native tactile recordings (synthetic fixture)."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from workbench.artifacts.flexoelectric_diagnostics import recover,SCHEMA
def sample(t,v):
    return dict(event="restored" if t==0 else "step",control_tick=t,
                physical_state={"frame":t},spatial_truth={"flexoelectric":v})
def frame(q,available=True):
    return dict(schema=SCHEMA,available=True,channels={"/left_gripper_finger_link1":dict(available=available,charge_c=q),"/wheel":dict(available=True,charge_c=1e-9)})
records=[sample(0,frame(0)),sample(1,frame(3.75e-12)),sample(2,frame(None,False)),
         sample(3,frame(0)),sample(4,dict(schema=SCHEMA,available=False,reason="unavailable view"))]
d=recover(records,4,max_points=2)
assert d["summary"]["recorded_samples"]==5
assert d["summary"]["positive_frames"]==1
assert d["summary"]["channel_count"]==1
assert d["summary"]["measured_frames"]==3
assert d["summary"]["unavailable_reasons"]=={"unavailable view":1}
c=d["channels"][0]
assert c["peak_charge_pc"]==3.75 and c["peak_tick"]==1
assert c["unknown_samples"]==2 and c["zero_samples"]==2
assert 1 in c["ticks"] and c["charge_pc"][-1] is None
assert recover([dict(event="restored",control_tick=0,physical_state={})],0) is None
try: recover([sample(0,frame(0)),sample(0,frame(0))],4)
except ValueError: pass
else: raise AssertionError("duplicate tick accepted")
print("PASS: tactile trace extraction, unknown versus zero, exact peak preservation, historical compatibility")
