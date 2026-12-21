"""V0.4 revised formula parity, gradient and metadata tests."""
from pathlib import Path
import numpy as np
import torch
import pandas as pd
from benchmarks.b1k2026.v04_velocity_margin import AugmentedR1Pro, RAW_IDS, ACT_IDS, minimum_demand
from benchmarks.b1k2026.v04_lookahead import (sequence_cost,lookahead_loss,future_metadata,
    training_loss,gradient_calibration_terms,calibrated_velocity_weight)
from benchmarks.b1k2026.r1pro_fk_action_decode import R1ProFKActionDecoder
from benchmarks.b1k2026.whole_body_fk_loss import fk_position_loss

ROOT=Path(__file__).resolve().parents[1]

def fixture(h=3,k=3,b=2):
    r=AugmentedR1Pro(ROOT/"v2_1_preflight/robot_description/r1pro.urdf")
    raw=torch.zeros(b,61)
    raw[:,list(RAW_IDS)]=(r.lower+r.upper)/2
    future=raw[:,None].repeat(1,h+k+1,1)
    future[:,2:,3]+=.003*torch.arange(h+k-1)
    future[:,h+1:,29]+=.002*torch.arange(k)
    physical=torch.zeros(b,h,23)
    physical[...,list(ACT_IDS)]=raw[:,None,list(RAW_IDS)]
    physical[...,0]=.03
    physical[...,7]+=.02
    return r,raw,future,physical

def decoder_fixture():
    # Synthetic normalization fixture, not production data statistics.
    d={"action":{"base":{"q01":[-1]*3,"q99":[1]*3}},"relative_action":{}}
    for name,lo,hi,_,_ in R1ProFKActionDecoder.JOINT_GROUPS:
        d["relative_action"][name]={"min":[[-.2]*(hi-lo)]*16,"max":[[.2]*(hi-lo)]*16}
    return R1ProFKActionDecoder({"new_embodiment":d})

def test_grid_and_sample_value_gradient():
    h=k=3
    r,raw,future,physical=fixture(h,k)
    x=physical.requires_grad_()
    full=sequence_cost(r,x,future,lookahead=k,mode="full")
    gs,=torch.autograd.grad(full["C"].sum(),x)
    # Enumerating all fixed sampled pairs exactly recovers both value and gradient.
    vals=[];grads=[]
    for i in range(1,h+1):
        for j in range(k):
            s=sequence_cost(r,x,future,lookahead=k,indices=(torch.full((2,),i),torch.full((2,),j)))
            torch.testing.assert_close(s["C"],full["grid"][:,i-1,j])
            g,=torch.autograd.grad(s["C"].sum(),x)
            vals.append(s["C"].detach());grads.append(g)
    torch.testing.assert_close(torch.stack(vals).mean(0),full["C"])
    torch.testing.assert_close(torch.stack(grads).mean(0),gs,atol=2e-6,rtol=2e-4)
    assert torch.isfinite(gs).all() and gs[:,:-1,list(ACT_IDS)].abs().sum()>0

def test_terminal_and_middle_direct_gradient():
    r,_,future,physical=fixture()
    x=physical.requires_grad_()
    for i in (2,3):
        s=sequence_cost(r,x,future,lookahead=3,indices=(torch.full((2,),i),torch.zeros(2,dtype=torch.long)))
        g,=torch.autograd.grad(s["C"].sum(),x)
        joints=g[...,list(ACT_IDS)]
        assert joints[:,i-1].abs().sum()>0
        assert torch.count_nonzero(joints[:,:i-1])==0
        assert torch.count_nonzero(joints[:,i:])==0

def test_stationary_then_motion_not_cancelled():
    r,raw,_,x=fixture(2,3,1)
    future=raw[:,None].repeat(1,6,1)
    # q2->q3 stationary, then positive and negative motion.
    future[:,4,3]+=.01
    s=sequence_cost(r,x,future,lookahead=3,mode="full")
    assert s["grid"][0,1,0].item()==0
    assert (s["grid"][0,1,1:]>0).all()
    assert s["C"].item()>0

def test_metadata_and_no_cross_episode():
    r,raw,future,_=fixture(3,3,1)
    df=pd.DataFrame({"observation.state":future[0].numpy().tolist(),"frame_index":np.arange(7),"episode_index":[4]*7})
    assert future_metadata(df,0,horizon=3,lookahead=3)["v04_future_valid"]
    assert not future_metadata(df,1,horizon=3,lookahead=3)["v04_future_valid"]
    df.loc[5,"episode_index"]=5
    assert not future_metadata(df,0,horizon=3,lookahead=3)["v04_future_valid"]

def test_fm_decode_mask_tau_and_fixed_labels():
    r,raw,future,_=fixture()
    dec=decoder_fixture()
    p=torch.zeros(2,3,23,requires_grad=True)
    noisy=torch.zeros_like(p)
    noisy[1]=float("nan")
    future=future.clone().requires_grad_()
    kw=dict(robot=r,decoder=dec,prediction=p,noisy=noisy,tau_data=torch.tensor([.5,.8]),
        action_mask=torch.ones_like(p,dtype=torch.bool),raw_state=raw,
        step_valid=torch.ones(2,3,dtype=torch.bool),raw_future=future,
        future_valid=torch.tensor([True,False]),horizon=3,lookahead=3,
        indices=(torch.tensor([2]),torch.tensor([1])))
    loss,d=lookahead_loss(**kw)
    expected=sequence_cost(r,dec(torch.zeros(1,3,23),raw[:1]),future[:1],
        lookahead=3,indices=kw["indices"])["C"].mean()*.25
    torch.testing.assert_close(loss,expected)
    assert d["eligible"]==1
    loss.backward()
    assert p.grad[0].abs().sum()>0 and torch.count_nonzero(p.grad[1])==0
    assert future.grad is None
    kw["future_valid"]=torch.zeros(2,dtype=torch.bool)
    zero,d=lookahead_loss(**kw)
    assert d["eligible"]==0 and zero.item()==0 and zero.requires_grad

def test_combined_loss_preserves_baseline_fk_and_calibration():
    r,raw,future,_=fixture()
    dec=decoder_fixture()
    p=torch.full((2,3,23),.05,requires_grad=True)
    noisy=torch.zeros_like(p)
    clean=torch.full_like(p,.1)
    native=(p-.2).square().mean()
    # FK interface uses exactly the existing V0.2 loss function.
    class FK(torch.nn.Module):
        needed_actions=tuple([0,1,2,*ACT_IDS])
        needed_state=RAW_IDS
        def forward(self,a,raw):
            q,_=r.rollout(a,raw)
            return r.fk_jac(q[:,1:])[0].reshape(len(a),a.shape[1],2,3)
    fk=FK()
    kw=dict(native_loss=native,fk=fk,robot=r,decoder=dec,prediction=p,noisy=noisy,clean=clean,
        tau_data=torch.tensor([.5,.8]),action_mask=torch.ones_like(p,dtype=torch.bool),
        raw_state=raw,step_valid=torch.ones(2,3,dtype=torch.bool),raw_future=future,
        future_valid=torch.ones(2,dtype=torch.bool),horizon=3,lookahead=3,mode="full",fk_weight=.2)
    base,_=training_loss(**kw,velocity_weight=0.)
    ref=fk_position_loss(fk=fk,prediction=p,noisy=noisy,clean=clean,tau_data=kw["tau_data"],
        action_mask=kw["action_mask"],raw_state=raw,step_valid=kw["step_valid"],
        decode_physical=lambda a:dec(a,raw),horizon=3,reference_m=1.)
    torch.testing.assert_close(base,native+.2*ref)
    total,d=training_loss(**kw,velocity_weight=.3)
    torch.testing.assert_close(total,base+.3*d["vel"])
    vel,_=lookahead_loss(**{key:kw[key] for key in ("robot","decoder","prediction","noisy","tau_data","action_mask","raw_state","step_valid","raw_future","future_valid","horizon","lookahead","mode")})
    terms=gradient_calibration_terms(base,vel,p)
    w=calibrated_velocity_weight(terms,.1)
    assert abs(w*float((terms[1]/terms[0]).sqrt())-.1)<1e-6
    total.backward()
    assert torch.isfinite(p.grad).all()


def test_task_base_alpha_window():
    from benchmarks.b1k2026.v04_lookahead import task_base_alpha
    r,_,future,_=fixture(8,8,2)
    future.requires_grad_()
    scale=.35271364450454723
    with torch.no_grad():
        future[1,10,0]=float(r.base_cap[0])*scale
    alpha=task_base_alpha(r,future,scale)
    assert not alpha.requires_grad
    torch.testing.assert_close(alpha[0],torch.full((16,),.2))
    torch.testing.assert_close(alpha[1,7:14],torch.ones(7))
    torch.testing.assert_close(alpha[1,:7],torch.full((7,),.2))
    torch.testing.assert_close(alpha[1,14:],torch.full((2,),.2))

def test_task_base_sample_full_and_gradients():
    from benchmarks.b1k2026.v04_lookahead import task_base_alpha
    r,_,future,physical=fixture()
    scale=.35271364450454723
    future[:,0,0]=.02
    future[1,:,0]=float(r.base_cap[0])*scale
    future.requires_grad_()
    x=physical.requires_grad_()
    kw=dict(lookahead=3,velocity_tolerance=1e-4)
    old=sequence_cost(r,x,future,mode="full",**kw)
    new=sequence_cost(r,x,future,mode="full",base_task_scale=scale,**kw)
    assert (new["grid"]>=old["grid"]-1e-5).all()
    torch.testing.assert_close(new["grid"][1],old["grid"][1])
    torch.testing.assert_close(new["Cact"],old["Cact"])
    torch.testing.assert_close(new["position_overrun"],old["position_overrun"])
    alpha=task_base_alpha(r,future,scale)
    torch.testing.assert_close(new["base_alpha"],alpha[:,1:].unfold(1,3,1))
    gfull,=torch.autograd.grad(new["C"].sum(),x)
    gs=[]
    for i in range(1,4):
        for j in range(3):
            p=sequence_cost(r,x,future,base_task_scale=scale,
                indices=(torch.full((2,),i),torch.full((2,),j)),**kw)
            torch.testing.assert_close(p["C"],new["grid"][:,i-1,j])
            torch.testing.assert_close(p["base_alpha"],alpha[:,i+j])
            g,=torch.autograd.grad(p["C"].sum(),x)
            gs.append(g)
    torch.testing.assert_close(torch.stack(gs).mean(0),gfull,atol=2e-6,rtol=2e-4)
    assert torch.isfinite(gfull).all() and gfull.abs().sum()>0
    assert future.grad is None

def test_task_base_native_loss_mask():
    r,raw,future,_=fixture()
    dec=decoder_fixture()
    p=torch.zeros(2,3,23,requires_grad=True)
    future.requires_grad_()
    loss,details=lookahead_loss(robot=r,decoder=dec,prediction=p,noisy=torch.zeros_like(p),
        tau_data=torch.tensor([.5,.8]),action_mask=torch.ones_like(p,dtype=torch.bool),
        raw_state=raw,step_valid=torch.ones(2,3,dtype=torch.bool),raw_future=future,
        future_valid=torch.tensor([True,False]),horizon=3,lookahead=3,
        base_task_scale=.35271364450454723,velocity_tolerance=1e-4,
        indices=(torch.tensor([2]),torch.tensor([1])))
    assert details["eligible"]==1 and details["base_alpha"].shape==(1,)
    loss.backward()
    assert torch.isfinite(p.grad).all() and p.grad[0].abs().sum()>0
    assert torch.count_nonzero(p.grad[1])==0 and future.grad is None

def test_task_base_submission_receipt_compatibility():
    from benchmarks.b1k2026.training import v04_lookahead_submission as sub
    cfg=dict(recipe=sub.RECIPE,target_ratio=.1,calibration_batches=8,velocity_tolerance=1e-4,
             baseline_checkpoint_sha256=sub.BASELINE_SHA)
    bound=dict(config=cfg,geometry_reference={},fk_weight=1.,data_manifest_sha256="demo")
    old=sub.runtime_spec(ROOT,dict(velocity_lookahead=bound))
    assert "base_task_scale" not in old
    bound["config"]=dict(cfg,recipe=sub.TASK_BASE_RECIPE,base_task_scale=sub.TASK_BASE_SCALE)
    new=sub.runtime_spec(ROOT,dict(velocity_lookahead=bound))
    assert new==dict(old,base_task_scale=sub.TASK_BASE_SCALE)

def test_hinge_before_grid_mean_and_same_denominator():
    from benchmarks.b1k2026.v04_lookahead import velocity_objective
    x=torch.tensor([[[0.,2.]],[[.5,1.]]],requires_grad=True)
    record=dict(C=x.mean((1,2)),grid=x)
    tau=torch.tensor([.5,1.])
    loss=velocity_objective(record,tau,hinge=True)
    torch.testing.assert_close(loss,torch.tensor(.0625))
    loss.backward()
    torch.testing.assert_close(x.grad,torch.tensor([[[0.,.0625]],[[0.,0.]]]))
    old=velocity_objective(record,tau)
    torch.testing.assert_close(old,torch.tensor(.5))
    sampled=[velocity_objective(dict(C=x[:,0,i],grid=None),tau,hinge=True) for i in range(2)]
    torch.testing.assert_close(torch.stack(sampled).mean(),loss)


def test_hinge_gate_and_spec():
    from benchmarks.b1k2026.v04_lookahead_runtime import hinge_summary
    from benchmarks.b1k2026.training import v04_lookahead_submission as sub
    cfg=dict(recipe=sub.HINGE_RECIPE,target_ratio=.1,calibration_batches=8,velocity_tolerance=1e-4,
             baseline_checkpoint_sha256=sub.BASELINE_SHA)
    bound=dict(config=cfg,geometry_reference={},fk_weight=1.,data_manifest_sha256="demo")
    spec=sub.runtime_spec(ROOT,dict(velocity_lookahead=bound))
    assert spec["hinge"] and "base_task_scale" not in spec
    grad=[torch.tensor([1.,.01])]*8
    assert hinge_summary([torch.tensor([.5,2.])],grad)["passed"]
    assert not hinge_summary([torch.ones(256)],grad)["passed"]
    assert not hinge_summary([torch.ones(256)*2],[torch.tensor([1.,0.])]*7+grad[:1])["passed"]
    assert not hinge_summary([torch.ones(256)*2],[torch.tensor([1.,1e-16])]*8)["passed"]
