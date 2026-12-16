"""V0.4 exact LP, analytic Jacobian, relative decode and primal-dual checks."""
from pathlib import Path
import torch
import numpy as np
from benchmarks.b1k2026.v04_velocity_margin import (AugmentedR1Pro, minimum_demand, actual_demand,
    PrimalDual, RAW_IDS, ACT_IDS, velocity_objective, URDF_SHA)
from benchmarks.b1k2026.r1pro_fk_action_decode import R1ProFKActionDecoder
import hashlib
import os
ROOT=Path(__file__).resolve().parents[1]

def test_lp_and_gradient():
    # Two actuators supply one task velocity: optimum 8/(6+6).
    J=torch.tensor([[[1.,1.]]],dtype=torch.double,requires_grad=True)
    bp=torch.tensor([[6.,6.]],dtype=torch.double,requires_grad=True)
    bm=bp.detach().clone()
    v=torch.tensor([[8.]],dtype=torch.double,requires_grad=True)
    rho=minimum_demand(J,bp,bm,v)
    torch.testing.assert_close(rho,torch.tensor([2/3],dtype=torch.double))
    rho.sum().backward()
    torch.testing.assert_close(bp.grad,torch.full_like(bp,-8/144))
    torch.testing.assert_close(J.grad,torch.full_like(J,-1/3))
    torch.testing.assert_close(v.grad,torch.full_like(v,1/12))
    r=actual_demand(torch.tensor([[6.,2.]]),bp.detach().float(),bm.float())
    assert r.item()==1.

def test_asymmetric_and_relaxed():
    J=torch.tensor([[[1.,1.]]])
    p=torch.tensor([[2.,4.]])
    m=torch.tensor([[1.,2.]])
    torch.testing.assert_close(minimum_demand(J,p,m,torch.tensor([[3.]])),torch.tensor([.5]))
    torch.testing.assert_close(minimum_demand(J,p,m,torch.tensor([[-3.]])),torch.tensor([1.]))
    zero=minimum_demand(torch.zeros_like(J),p,m,torch.tensor([[.1]]),velocity_tolerance=.01)
    torch.testing.assert_close(zero,torch.tensor([10.]))

def test_dual():
    d=PrimalDual(.01,.2,.1)
    loss,g=d(torch.tensor([.5]),torch.tensor(.02),torch.tensor(.1))
    d.dual_step(g)
    torch.testing.assert_close(d.lam,torch.tensor([.1,0.]))

def robot():
    p=ROOT/"v2_1_preflight/robot_description/r1pro.urdf"
    assert hashlib.sha256(p.read_bytes()).hexdigest()==URDF_SHA
    return AugmentedR1Pro(p)

def test_analytic_jacobian():
    r=robot()
    q=torch.zeros(1,21,dtype=torch.double)
    q[:,2]=.3
    q[:,3:]=(r.lower+r.upper)/2
    q.requires_grad_()
    p,J=r.double().fk_jac(q)
    direct=torch.stack([torch.autograd.grad(p[0,i],q,retain_graph=True)[0][0] for i in range(6)])
    # Virtual x,y coordinates use anchor frame, whereas u_b uses body axes.
    c,s=q[0,2].cos(),q[0,2].sin()
    S=torch.eye(21,dtype=q.dtype)
    S[:2,:2]=torch.stack([torch.stack([c,-s]),torch.stack([s,c])])
    torch.testing.assert_close(J[0],direct@S,atol=1e-8,rtol=1e-7)

def test_anchor_relative_and_objective():
    r=robot()
    raw=torch.zeros(1,61)
    raw[:,list(RAW_IDS)]=(r.lower+r.upper)/2
    a=torch.zeros(1,8,23)
    a[...,list(ACT_IDS)]=raw[:,None,list(RAW_IDS)]
    a[...,0]=.05
    a[...,7]+=.01
    Q,U=r.rollout(a,raw)
    assert torch.allclose(U[:,1:,7],torch.zeros_like(U[:,1:,7]))
    future=raw[:,None].repeat(1,10,1)
    future[...,0]=.05
    future[:,1:,3]+=.01
    a.requires_grad_()
    out=velocity_objective(r,a,future,velocity_tolerance=1e-4)
    loss=out["C"].mean()+out["fk"]
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(a.grad).all() and a.grad.abs().sum()>0

def test_stationary_zero_limit_no_spurious_gradient():
    u=torch.zeros(1,2,requires_grad=True)
    bp=torch.tensor([[0.,6.]])
    bm=torch.tensor([[6.,6.]])
    r=actual_demand(u,bp,bm)
    r.sum().backward()
    assert r.item()==0 and torch.count_nonzero(u.grad)==0

def test_boundary_gradient_preconditioning_preserves_value():
    u=torch.tensor([[1.e-6,0.]],requires_grad=True)
    bp=torch.tensor([[0.,6.]])
    bm=torch.tensor([[6.,6.]])
    rated=torch.tensor([6.,6.])
    exact=actual_demand(u,bp,bm)
    stable=actual_demand(u,bp,bm,rated=rated)
    torch.testing.assert_close(exact,stable)
    stable.sum().backward()
    torch.testing.assert_close(u.grad,torch.tensor([[1/6,0.]]))


def test_lp_recovers_highs_not_set_and_preserves_gradient():
    from unittest.mock import patch
    from scipy.optimize import linprog
    from scipy.optimize import OptimizeResult
    import warnings
    def evaluate():
        j=torch.tensor([[[1.,1.]]],dtype=torch.double,requires_grad=True)
        p=torch.tensor([[2.,4.]],dtype=torch.double,requires_grad=True)
        m=torch.tensor([[1.,2.]],dtype=torch.double,requires_grad=True)
        v=torch.tensor([[.003]],dtype=torch.double,requires_grad=True)
        rho=minimum_demand(j,p,m,v,velocity_tolerance=1e-4)
        return rho.detach(),torch.autograd.grad(rho.sum(),(j,p,m,v))
    ref,gref=evaluate()
    # Force primary failure, and separately force every primal attempt to
    # fail, so the independent dual formulation must recover the answer.
    for failures in (1,3):
        calls=[]
        def flaky(*args,**kwargs):
            calls.append(kwargs["method"])
            if len(calls)<=failures:
                return OptimizeResult(success=False,message="(HiGHS Status 0: Not Set)")
            return linprog(*args,**kwargs)
        with patch("scipy.optimize.linprog",side_effect=flaky), warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            value,grad=evaluate()
        assert len(calls)==failures+1 and captured
        torch.testing.assert_close(value,ref,atol=1e-10,rtol=1e-6)
        for a,b in zip(grad,gref):
            torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-6)


def test_lp_rejects_unrecoverable_failure():
    from unittest.mock import patch
    from scipy.optimize import OptimizeResult
    import warnings
    with patch("scipy.optimize.linprog",return_value=OptimizeResult(success=False,message="injected")):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                minimum_demand(torch.ones(1,1,1),torch.ones(1,1),
                               torch.ones(1,1),torch.ones(1,1),velocity_tolerance=1e-4)
            except RuntimeError as exc:
                assert "after certified retries" in str(exc)
            else:
                raise AssertionError("uncertified solution accepted")
            assert captured
