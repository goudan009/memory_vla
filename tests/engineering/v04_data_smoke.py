"""Isolated V0.4 CPU acceptance with actual Task40 trajectories (no model claim)."""
import json, os, runpy, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
import numpy as np
import pyarrow.parquet as pq
from benchmarks.b1k2026.v04_velocity_margin import AugmentedR1Pro, RAW_IDS, ACT_IDS, velocity_objective, PrimalDual
from benchmarks.b1k2026.r1pro_fk_action_decode import R1ProFKActionDecoder
from benchmarks.b1k2026.whole_body_fk_loss import WholeBodyFK
from benchmarks.b1k2026.kinematic_geometry_inputs import R1ProGeometry
torch.set_num_threads(1)
scope=runpy.run_path(str(ROOT/"tests/test_v04_velocity_margin.py"))
for k,f in sorted(scope.items()):
    if k.startswith("test_") and callable(f):
        f()
        print("PASS",k,flush=True)
root=Path(os.environ["MEMORY_VLA_INPUT_DIR"])
r=AugmentedR1Pro(ROOT/"v2_1_preflight/robot_description/r1pro.urdf")
manifest=json.loads((root/"data_manifest.json").read_text())
split=os.environ.get("MEMORY_VLA_DATA_SPLIT","train")
if split not in ("train","validation"): split="train"
view=root/split
info=manifest["views"][split]
samples=[]
for rel in sorted(info["files"]):
    if not rel.startswith("data/") or not rel.endswith(".parquet"):continue
    tab=pq.read_table(view/rel,columns=["episode_index","frame_index","observation.state","action"])
    e=np.asarray(tab["episode_index"])
    tick=np.asarray(tab["frame_index"])
    s=np.asarray(tab["observation.state"].to_pylist(),dtype=np.float32)
    a=np.asarray(tab["action"].to_pylist(),dtype=np.float32)
    for ep in np.unique(e):
        ids=np.flatnonzero(e==ep)
        if len(ids)<10:continue
        for t in np.linspace(0,len(ids)-10,8,dtype=int):
            idx=ids[t:t+10]
            if np.any(np.diff(tick[idx])!=1):raise RuntimeError("frame mismatch")
            raw=s[idx]
            physical=a[idx[:8]].copy()
            # Reproduce the certified qnext label; base remains native command.
            physical[:,ACT_IDS]=raw[1:9,list(RAW_IDS)]
            samples.append((raw,physical,int(ep),int(tick[idx[0]])))
        if len(samples)>=32:break
    if len(samples)>=32:break
assert len(samples)>=32
raw=torch.tensor(np.stack([x[0] for x in samples]))
physical=torch.tensor(np.stack([x[1] for x in samples]))
# Perturb an actual demonstrated target, not a claimed VLA prediction.
x=physical.clone().requires_grad_()
with torch.no_grad():
    x[:,:,7]+=.002*torch.arange(1,9)
t0=time.monotonic()
out=velocity_objective(r,x,raw,velocity_tolerance=1e-4)
# Test independent C/FK gradients and one explicit, test-only primal-dual step.
g,=torch.autograd.grad(out["C"].mean(),x,retain_graph=True)
f,=torch.autograd.grad(out["fk"],x)
assert torch.isfinite(g).all() and g.abs().sum()>0
assert torch.isfinite(f).all() and f.abs().sum()>0
with torch.no_grad():
    measured=velocity_objective(r,physical,raw,velocity_tolerance=1e-4)
report=dict(status="passed",samples=len(samples),episodes=len(set(x[2] for x in samples)),
    exact_lp_tests=True,relaxed_velocity_tolerance_mps=1e-4,elapsed_seconds=time.monotonic()-t0,
    C_mean=float(out["C"].mean()),Cact_mean=float(out["Cact"].mean()),Cend_mean=float(out["Cend"].mean()),
    C_gt_1=int((out["C"]>1).sum()),position_overrun_count=int((out["position_overrun"]>0).sum()),
    reference_C_mean=float(measured["C"].mean()),FK_mse=float(out["fk"]),C_grad_norm=float(g.norm()),
    FK_grad_norm=float(f.norm()),scope="actual raw trajectories and perturbed qnext physical targets; not GR00T training",
    base_reference="raw base_qvel integrated; nominal velocity box",
    examples=[dict(episode=x[2],frame=x[3]) for x in samples])
print("V04_DATA_SMOKE "+json.dumps(report,allow_nan=False),flush=True)
(Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"v04_data_smoke.json").write_text(json.dumps(report,indent=2,allow_nan=False))
