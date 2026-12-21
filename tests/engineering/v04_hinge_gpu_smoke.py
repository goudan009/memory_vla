"""Isolated CUDA decoder, LP, per-pair hinge, calibration and backward. No training."""
import os,json,sys,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
from benchmarks.b1k2026.v04_lookahead import lookahead_loss,gradient_calibration_terms,calibrated_velocity_weight
scope=runpy.run_path(str(ROOT/"tests/test_v04_lookahead.py"))
scope["test_hinge_before_grid_mean_and_same_denominator"]()
scope["test_hinge_gate_and_spec"]()
assert torch.cuda.is_available()
device=torch.device("cuda:0")
r,raw,future,_=scope["fixture"](8,8,2)
r=r.to(device)
raw,future=(x.to(device) for x in (raw,future))
# A fixed, fast synthetic reference on one sample and no motion on the other.
# Inject an excessive synthetic base speed on the selected interval 3 -> 4.
# A single joint jump can be compensated by the redundant axes.
future[0,3,0]=12.
future[1]=raw[1]
future.requires_grad_()
p=torch.zeros(2,8,23,device=device,requires_grad=True)
dec=scope["decoder_fixture"]().to(device)
vel,d=lookahead_loss(robot=r,decoder=dec,prediction=p,noisy=torch.zeros_like(p),
    tau_data=torch.tensor([.5,.8],device=device),action_mask=torch.ones_like(p,dtype=torch.bool),
    raw_state=raw,step_valid=torch.ones(2,8,device=device,dtype=torch.bool),
    raw_future=future,future_valid=torch.ones(2,device=device,dtype=torch.bool),
    horizon=8,lookahead=8,hinge=True,velocity_tolerance=1e-4,
    indices=(torch.tensor([2,5]),torch.tensor([1,2])))
assert d["C"][0]>1 and d["C"][1]<=1
grad,=torch.autograd.grad(vel,p,retain_graph=True)
assert torch.isfinite(grad).all() and grad[0].abs().sum()>0 and grad[1].abs().sum()==0
base=(p-.2).square().mean()
terms=gradient_calibration_terms(base,vel,p)
weight=calibrated_velocity_weight(terms,.1)
(base+weight*vel).backward()
assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 and future.grad is None
report=dict(status="passed",device=torch.cuda.get_device_name(),eligible=d["eligible"],
    rho=d["C"].tolist(),velocity_loss=float(vel.detach()),weight=weight,grad=float(p.grad.norm()),
    scope="CUDA decoder, synthetic reference, LP, hinge and output gradient only")
print("HINGE_GPU_SMOKE "+json.dumps(report,allow_nan=False),flush=True)
(Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"hinge_gpu_smoke.json").write_text(json.dumps(report,indent=2,allow_nan=False))
