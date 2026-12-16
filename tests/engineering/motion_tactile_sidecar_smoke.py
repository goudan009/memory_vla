import sys
from pathlib import Path
import tempfile
import py_compile
import numpy as np
import h5py
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
py_compile.compile(str(root/"benchmarks/b1k2026/simulation/behavior_acceptance.py"),cfile="/tmp/motion-tactile-source-test.pyc",doraise=True)
from benchmarks.b1k2026.simulation.tactile_replay import write_episode,collect_row,NAMES
def sample(t):
    p=dict(joint_positions=[0.,1.],joint_velocities=[0.,0.],truth={"held":t>0})
    e={k:dict(position=[0.,0.,0.],quaternion=[0.,0.,0.,1.]) for k in ("left","right")}
    v=dict(available=True,schema="b1k_flexitac_taxels_v1",shape=[4,12,32],channels={n:dict(normalized_values=[.5 if t and j==1 else 0. for j in range(384)],geometry=dict(support_mask_hex="ff"*48)) for n in NAMES})
    return collect_row(t,p,dict(eef_poses=e),v,None if t==0 else [0.]*23,100+t)
with tempfile.TemporaryDirectory() as d:
    path=Path(d)/"episode.hdf5"
    rows=[sample(0),sample(1),sample(2)]
    summary=write_episode(path,rows,dict(episode=8000,split="train"))
    assert summary["states"]==3 and summary["actions"]==2
    with h5py.File(path,"r") as f:
        assert f["state/tactile_normalized"].shape==(3,4,12,32)
        assert np.array_equal(f["state/source_frame"][:],[100,101,102])
        assert f["action/physical23"].shape==(2,23)
        assert f["state/tactile_normalized"][1,0,0,1]==.5
    for bad in ([sample(0),sample(2)],[sample(0),sample(1)]):
        if bad[1]["control_tick"]==1:bad[1]["spatial_truth"]["flexitac"]["available"]=False
        try:write_episode(Path(d)/"bad.hdf5",bad,dict(episode=8000,split="train"))
        except ValueError:pass
        else:raise AssertionError("invalid frame accepted")
print("PASS: aligned actions, states, 1536 taxels and source indices; invalid inputs rejected")
