"""Actual held-out Task40 short-window evaluation; no model prediction claim."""
import os,json,sys,time,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
import numpy as np
import pyarrow.parquet as pq
from benchmarks.b1k2026.v04_velocity_margin import AugmentedR1Pro,RAW_IDS,ACT_IDS
from benchmarks.b1k2026.v04_lookahead import sequence_cost
torch.set_num_threads(1)
for name in ("test_v04_velocity_margin.py","test_v04_lookahead.py"):
    for key,fn in sorted(runpy.run_path(str(ROOT/"tests"/name)).items()):
        if key.startswith("test_") and callable(fn):
            fn();print("PASS",key,flush=True)
r=AugmentedR1Pro(ROOT/"v2_1_preflight/robot_description/r1pro.urdf")
root=Path(os.environ["MEMORY_VLA_INPUT_DIR"])
split=os.environ.get("MEMORY_VLA_DATA_SPLIT","validation")
if split not in ("train","validation"):raise ValueError("invalid split")
manifest=json.loads((root/"data_manifest.json").read_text())
h=k=8;count=h+k+1
samples=[]
for rel in sorted(manifest["views"][split]["files"]):
    if not rel.startswith("data/") or not rel.endswith(".parquet"):continue
    tab=pq.read_table(root/split/rel,columns=["episode_index","frame_index","observation.state","action"])
    e=np.asarray(tab["episode_index"]);frame=np.asarray(tab["frame_index"])
    raw=np.asarray(tab["observation.state"].to_pylist(),dtype=np.float32)
    act=np.asarray(tab["action"].to_pylist(),dtype=np.float32)
    for ep in np.unique(e):
        ids=np.flatnonzero(e==ep)
        if len(ids)<count:continue
        for start in np.linspace(0,len(ids)-count,8,dtype=int):
            ix=ids[start:start+count]
            if not np.all(np.diff(frame[ix])==1):raise ValueError("frame discontinuity")
            states=raw[ix];physical=act[ix[:h]].copy()
            physical[:,ACT_IDS]=states[1:h+1,list(RAW_IDS)]
            # Native base command is [-1,1] times physical scale.
            physical[:,:3]=np.clip(physical[:,:3],-1,1)*np.asarray([.75,.75,1.])
            samples.append((states,physical,int(ep),int(frame[ix[0]])))
        if len(samples)>=32:break
    if len(samples)>=32:break
assert len(samples)>=32
raw=torch.tensor(np.stack([v[0] for v in samples]))
x=torch.tensor(np.stack([v[1] for v in samples]))
x[:,:,7]+=.002*torch.arange(1,h+1)
x.requires_grad_()
t0=time.monotonic()
# Relaxation is explicit; exact LP feasibility audited separately below.
full=sequence_cost(r,x,raw,lookahead=k,mode="full",velocity_tolerance=1e-4)
g,=torch.autograd.grad(full["C"].mean(),x)
assert torch.isfinite(g).all() and g[:,:-1,list(ACT_IDS)].abs().sum()>0
gen=torch.Generator().manual_seed(42)
t1=time.monotonic()
s=sequence_cost(r,x,raw,lookahead=k,generator=gen,velocity_tolerance=1e-4)
sg,=torch.autograd.grad(s["C"].mean(),x)
assert torch.isfinite(sg).all()
torch.testing.assert_close(s["C"],full["grid"][torch.arange(len(x)),s["step"]-1,s["offset"]])
# 32 sampled exact LPs (explicitly report failure, never substitute a success).
exact_ok=0;exact_error=[]
for n in range(len(x)):
    try:
        with torch.no_grad():
            v=sequence_cost(r,x[n:n+1],raw[n:n+1],lookahead=k,
                indices=(s["step"][n:n+1],s["offset"][n:n+1]))
        exact_ok+=1;exact_error.append(abs(float(v["C"])-float(s["C"][n])))
    except RuntimeError as err:
        if "LP failed" not in str(err):raise
ref=full["Vref"].norm(dim=-1)
report=dict(status="passed",split=split,samples=len(samples),episodes=len(set(v[2] for v in samples)),
    H=h,K=k,relaxed_velocity_tolerance_mps=1e-4,full_C_mean=float(full["C"].mean()),
    terminal_single_mean=float(full["grid"][:,-1,0].mean()),sample_C_mean=float(s["C"].mean()),
    full_C_grad_norm=float(g.norm()),sample_C_grad_norm=float(sg.norm()),
    per_step_joint_grad_norm=g[...,list(ACT_IDS)].square().sum((0,2)).sqrt().tolist(),
    nonzero_next_fraction=float((ref[:,1:h+1]>1e-6).float().mean()),
    nonzero_window_fraction=float((ref[:,1:].unfold(1,k,1)>1e-6).any(-1).float().mean()),
    Cact_mean=float(full["Cact"].mean()),position_overrun_count=int((full["position_overrun"]>0).sum()),
    exact_sample_lp_success=exact_ok,exact_sample_lp_total=len(x),
    exact_relaxed_max_abs=max(exact_error) if exact_error else None,
    full_forward_backward_seconds=t1-t0,
    sampled_forward_backward_and_exact_audit_seconds=time.monotonic()-t1,
    scope="perturbed qnext demonstration targets; no trained policy or native model forward")
if "--task-base" in sys.argv[1:]:
    scale=.35271364450454723
    prior=sequence_cost(r,x,raw,lookahead=k,base_task_scale=scale,velocity_tolerance=1e-4,
        indices=(s["step"],s["offset"]))
    pg,=torch.autograd.grad(prior["C"].mean(),x)
    assert torch.isfinite(pg).all() and pg.abs().sum()>0
    assert (prior["C"]>=s["C"]-1e-5).all()
    assert ((pg-sg).abs().sum()>1e-8)
    torch.testing.assert_close(prior["Cact"],s["Cact"])
    report.update(task_base_scale=scale,task_base_C_mean=float(prior["C"].mean()),
        base_alpha_mean=float(prior["base_alpha"].mean()),
        task_base_grad_norm=float(pg.norm()),task_base_gradient_delta_norm=float((pg-sg).norm()))
print("V04_LOOKAHEAD "+json.dumps(report,allow_nan=False),flush=True)
(Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"v04_lookahead_smoke.json").write_text(json.dumps(report,indent=2,allow_nan=False))
