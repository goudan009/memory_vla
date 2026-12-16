"""V0.4 candidate: task-conditioned velocity demand, training-only.

Exact box-constrained terminal LP (SciPy HiGHS) with envelope gradients.
Use R1Pro's anchor-relative decoder: base is physical BODY twist, other
kinematic channels are absolute position targets after decoding.
No new network parameters, no inference dependency.
"""
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch import nn

from .kinematic_geometry_inputs import urdf_origin
from .whole_body_fk_loss import WholeBodyFK

from .v04_contract import URDF_SHA
NAMES = tuple([f"torso_joint{i}" for i in range(1, 5)] +
              [f"{side}_arm_joint{i}" for side in ("left", "right") for i in range(1, 8)])
RAW_IDS = tuple([*range(53, 57), *range(3, 10), *range(28, 35)])
ACT_IDS = tuple([*range(3, 14), *range(15, 22)])
BASE_CAP = (.75, .75, 1.)  # verified nominal native command scale, not dynamics


class AugmentedR1Pro(nn.Module):
    """21 kinematic controls: body vx,vy,w, 4 torso and 14 arm joints.
    Base coordinates are virtual SE(2) pose, not independent joint limits.
    TCP offsets match the accepted V0.2 geometry. All coordinates in anchor frame.
    """
    def __init__(self, urdf, *, dt=1/30, reserve_time=8/30):
        super().__init__()
        p = Path(urdf)
        if hashlib.sha256(p.read_bytes()).hexdigest() != URDF_SHA:
            raise ValueError("V0.4 requires the verified R1Pro URDF")
        if not (math.isfinite(dt) and math.isfinite(reserve_time) and dt > 0 and reserve_time >= dt):
            raise ValueError("explicit valid control/reserve time")
        self.dt, self.reserve_time = dt, reserve_time
        robot = ET.parse(p).getroot()
        joints = {x.attrib["name"]: x for x in robot.findall("joint")}
        incoming = {x.find("child").attrib["link"]: x for x in joints.values()}
        lim = []
        for name in NAMES:
            j = joints[name]
            if j.attrib["type"] != "revolute":
                raise ValueError("unexpected R1Pro joint type")
            l = j.find("limit").attrib
            lim.append([float(l[k]) for k in ("lower","upper","velocity")])
        lim = torch.tensor(lim, dtype=torch.float32)
        if not torch.isfinite(lim).all() or not (lim[:,1]>lim[:,0]).all() or not (lim[:,2]>0).all():
            raise ValueError("invalid URDF limits")
        self.register_buffer("lower", lim[:,0])
        self.register_buffer("upper", lim[:,1])
        self.register_buffer("cap", lim[:,2])
        self.register_buffer("base_cap", torch.tensor(BASE_CAP))
        self.register_buffer("tcp_offset", torch.tensor([0.,0.,-.06]))
        self.chains = []
        for side in ("left","right"):
            link = side+"_gripper_link"
            chain = []
            while link != "base_link":
                j = incoming[link]
                link = j.find("parent").attrib["link"]
                chain.append(j)
            rows = []
            for k,j in enumerate(reversed(chain)):
                name = j.attrib["name"]
                kind = j.attrib["type"]
                idx = -1 if kind == "fixed" else NAMES.index(name)
                if kind not in ("fixed","revolute"):
                    raise ValueError("unsupported chain")
                axis = [float(v) for v in j.find("axis").get("xyz","1 0 0").split()] if idx>=0 else [0.,0.,1.]
                axis = torch.tensor(axis,dtype=torch.float32)
                axis = axis / axis.norm()
                key = f"{side}_{k}"
                self.register_buffer(key+"_origin",torch.tensor(urdf_origin(j.find("origin")),dtype=torch.float32))
                self.register_buffer(key+"_axis",axis)
                rows.append((key,idx))
            self.chains.append(rows)

    def rollout(self, physical, raw):
        """[B,H,23] physical commands, [B,61] initial raw -> Q[B,H+1,21], U[B,H,21].
        Joint targets already anchor-relative decoded; never cumulatively sum them.
        """
        if physical.ndim != 3 or physical.shape[-1] != 23 or raw.shape != (physical.shape[0],61):
            raise ValueError("native shape mismatch")
        a, raw = physical.float(), raw.float()
        base = a[...,:3]
        yaw_step = base[...,2]*self.dt
        yaw = yaw_step.cumsum(1)
        prev = yaw-yaw_step
        sinc = torch.sinc(yaw_step/math.pi)
        cosc = .5*yaw_step*torch.sinc(yaw_step/(2*math.pi)).square()
        dx = self.dt*(sinc*base[...,0]-cosc*base[...,1])
        dy = self.dt*(cosc*base[...,0]+sinc*base[...,1])
        xy = torch.stack(((prev.cos()*dx-prev.sin()*dy).cumsum(1),
                          (prev.sin()*dx+prev.cos()*dy).cumsum(1)),dim=-1)
        b = torch.cat((xy,yaw[...,None]),-1)
        j = torch.cat((raw[:,None,list(RAW_IDS)],a[...,list(ACT_IDS)]),1)
        q = torch.cat((torch.cat((torch.zeros_like(b[:,:1]),b),1),j),-1)
        u = torch.cat((base,(j[:,1:]-j[:,:-1])/self.dt),-1)
        return q,u

    def observed_reference(self, states):
        """Measured joint positions and measured base velocities.
        Base displacement is integrated raw base_qvel, not absolute odometry.
        [B,H+2,61] -> anchor-frame observed-motion proxy Q, U.
        """
        if states.ndim!=3 or states.shape[-1]!=61 or states.shape[1]<3:
            raise ValueError("future raw61 sequence including anchor required")
        a = states.new_zeros((states.shape[0],states.shape[1]-1,23))
        a[...,:3] = states[:,:-1,:3]
        a[...,list(ACT_IDS)] = states[:,1:,list(RAW_IDS)]
        return self.rollout(a,states[:,0])

    def fk_jac(self, q):
        """Analytic augmented geometric Jacobian, differentiable in q.
        q[...,21] -> p[...,6], J[...,6,21], in fixed anchor frame.
        """
        x,y,yaw = q[...,:3].unbind(-1)
        z,o = torch.zeros_like(x),torch.ones_like(x)
        c,s = yaw.cos(),yaw.sin()
        rb = torch.stack((c,-s,z,s,c,z,z,z,o),-1).reshape(*x.shape,3,3)
        pb = torch.stack((x,y,z),-1)
        ps, js = [],[]
        for chain in self.chains:
            r,p = rb,pb
            info = {}
            for key,idx in chain:
                origin = getattr(self,key+"_origin")
                axis = getattr(self,key+"_axis")
                p = p+(r@origin[:3,3,None]).squeeze(-1)
                r = r@origin[:3,:3]
                if idx>=0:
                    info[idx] = ((r@axis[:,None]).squeeze(-1),p)
                    r = r@WholeBodyFK._rotation(axis,q[...,3+idx])
            p = p+(r@self.tcp_offset[:,None]).squeeze(-1)
            off=p-pb
            yawcol=torch.stack((-off[...,1],off[...,0],z),-1)
            cols=[rb[..., :,0],rb[..., :,1],yawcol]
            for idx in range(len(NAMES)):
                cols.append(torch.linalg.cross(info[idx][0],p-info[idx][1],dim=-1) if idx in info else torch.zeros_like(p))
            ps.append(p)
            js.append(torch.stack(cols,-1))
        return torch.cat(ps,-1),torch.cat(js,-2)

    def bounds(self,q):
        """One-sided b_i^+/- stacked in B vectors; base nominal box."""
        joint=q[...,3:]
        base=self.base_cap.expand(*joint.shape[:-1],3)
        # Legal states: exact formula. Invalid states need separate restoration.
        plus=torch.minimum(self.cap,(self.upper-joint)/self.reserve_time).clamp_min(0)
        minus=torch.minimum(self.cap,(joint-self.lower)/self.reserve_time).clamp_min(0)
        return torch.cat((base,plus),-1),torch.cat((base,minus),-1)

    def overrun(self,q):
        """Dimensionless recovery signal only outside legal joint range.
        At a legal state returns zero. This is not part of exact legal-state R.
        """
        j=q[...,3:]
        return torch.maximum((j-self.upper).clamp_min(0),(self.lower-j).clamp_min(0))/(self.cap*self.reserve_time)


def actual_demand(u,bp,bm,*,floor=1e-6,rated=None):
    """R(q,u). Numerical floor only prevents division by zero at a limit.
    Illegal motion into a zero bound receives a large finite value; zero/zero=0.
    """
    ratio=torch.where(u>0,u/bp.clamp_min(floor),
                      torch.where(u<0,-u/bm.clamp_min(floor),torch.zeros_like(u)))
    if rated is not None:
        # The forward ratio is unchanged. Precondition the active ratio gradient
        # by its physical boundary/rated-speed ratio, and 1/max(1,r).
        # This is a bounded constraint-gradient surrogate, not the exact
        # derivative of the sample-averaged objective. No learned loss weight.
        denom=torch.where(u>0,bp.clamp_min(floor),bm.clamp_min(floor))
        scale=(denom/rated).clamp(max=1)/ratio.detach().clamp_min(1)
        ratio=ratio.detach()+(ratio-ratio.detach())*scale.detach()
    return ratio.amax(-1)


def _lp_certificate(x, mu, y, A, b, E, d, c):
    """Check the original LP primal/dual feasibility and objective gap."""
    if (x.shape != c.shape or mu.shape != b.shape
            or y.shape != ((0,) if E is None else d.shape)
            or not all(np.isfinite(t).all() for t in (x, mu, y))):
        return False
    # Scale residuals relative to the evaluated row/column, not rho alone.
    eps = 5e-7
    ax = A @ x
    if x[-1] < -eps or np.any(ax-b > eps*(1+np.abs(b)+np.abs(A)@np.abs(x))):
        return False
    if E is not None and np.any(np.abs(E@x-d) > eps*(1+np.abs(d)+np.abs(E)@np.abs(x))):
        return False
    if np.any(mu > eps):
        return False
    dual = A.T @ mu
    mag = np.abs(A).T @ np.abs(mu)
    dual_value = float(b@mu)
    if E is not None:
        dual += E.T @ y
        mag += np.abs(E).T @ np.abs(y)
        dual_value += float(d@y)
    if (np.any(np.abs(dual[:-1]-c[:-1]) > eps*(1+mag[:-1]))
            or dual[-1]-c[-1] > eps*(1+mag[-1])):
        return False
    primal = float(c@x)
    return abs(primal-dual_value) <= eps*(1+abs(primal)+abs(dual_value))


def _solve_velocity_lp(linprog, A, b, E, d, c, w):
    """Retry the same LP, preserving its value and envelope derivative.

    The demand problem is positively homogeneous in w. On retry normalize
    the RHS and rescale the primal solution; the RHS dual is unchanged.
    An independent dual formulation is the final fallback.
    """
    n = len(c)-1
    bounds = [(None,None)]*n+[(0,None)]
    attempts = []
    scale = max(float(np.max(np.abs(w))), 1e-12)
    for name, method, presolve, s, dual_form in (
            ("native", "highs", True, 1., False),
            ("scaled-simplex", "highs-ds", False, scale, False),
            ("scaled-ipm", "highs-ipm", False, scale, False),
            ("scaled-dual", "highs-ds", False, scale, True),
            ("scaled-dual-ipm", "highs-ipm", True, scale, True)):
        bs = b/s
        ds = None if E is None else d/s
        try:
            if not dual_form:
                ans = linprog(c,A_ub=A,b_ub=bs,A_eq=E,b_eq=ds,
                              bounds=bounds,method=method,options={"presolve":presolve})
                if ans.success:
                    x = np.asarray(ans.x)
                    mu = np.asarray(ans.ineqlin.marginals)
                    y = np.empty(0) if E is None else np.asarray(ans.eqlin.marginals)
            else:
                # Dual: maximize b^T mu+d^T y, mu<=0, y free,
                # with equality for free u and inequality for rho>=0.
                cols = A.T if E is None else np.concatenate((A.T,E.T),axis=1)
                obj = -bs if E is None else -np.r_[bs,ds]
                dbounds = [(None,0)]*len(b) + [(None,None)]*(0 if E is None else len(d))
                ans = linprog(obj,A_ub=cols[-1:],b_ub=c[-1:],
                              A_eq=cols[:-1],b_eq=c[:-1],bounds=dbounds,
                              method=method,options={"presolve":presolve})
                if ans.success:
                    mu = np.asarray(ans.x[:len(b)])
                    y = np.asarray(ans.x[len(b):])
                    x = -np.r_[ans.eqlin.marginals,ans.ineqlin.marginals]
            if not ans.success:
                attempts.append((name,str(ans.message)))
                continue
            if not _lp_certificate(x,mu,y,A,bs,E,ds,c):
                attempts.append((name,"invalid primal/dual certificate"))
                continue
            return x*s,mu,y,attempts,name
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            attempts.append((name,str(exc)))
    return None,None,None,attempts,None


def _record_lp_recovery(a,p,mn,w,tol,attempts,method):
    # Only numerical exceptions produce a replay record, never every sample.
    import json
    import os
    import warnings
    record = dict(J=a.tolist(),b_plus=p.tolist(),b_minus=mn.tolist(),
                  target=w.tolist(),velocity_tolerance=tol,attempts=attempts,
                  recovered_by=method)
    spec = os.environ.get("MEMORYVLA_V04_LOOKAHEAD_SPEC")
    if spec:
        with (Path(spec).parent/"v04_lp_recovery.jsonl").open("a") as f:
            f.write(json.dumps(record,allow_nan=False)+"\n")
    warnings.warn("V0.4 LP numerical recovery: "+str(method)+"; "+str(attempts),
                  RuntimeWarning,stacklevel=2)


def minimum_demand(J,bp,bm,v,*,velocity_tolerance=0.):
    """Exact LP value + envelope gradient at the solved active set.
    Optional scaled residual relaxation |Ju-v| <= rho*tolerance (m/s).
    CPU solver; certified retries preserve the objective and envelope gradient.
    """
    from scipy.optimize import linprog
    n=J.shape[-1]; m=J.shape[-2]
    if J.ndim!=3 or bp.shape!=J.shape[:1]+(n,) or bm.shape!=bp.shape or v.shape!=J.shape[:1]+(m,):
        raise ValueError("LP batch shapes")
    if velocity_tolerance<0 or not math.isfinite(velocity_tolerance):
        raise ValueError("invalid LP tolerance")
    if not all(torch.isfinite(t).all() for t in (J,bp,bm,v)) or (bp<0).any() or (bm<0).any():
        raise ValueError("invalid LP inputs")
    j,b,c,d=(t.detach().double().cpu().numpy() for t in (J,bp,bm,v))
    values=[]; gj=[]; gb=[]; gc=[]; gv=[]
    eye=np.eye(n); obj=np.r_[np.zeros(n),1.]
    for a,p,mn,w in zip(j,b,c,d):
        aub=np.concatenate((np.c_[eye,-p],np.c_[-eye,-mn]),0)
        rhs=np.zeros(2*n)
        if velocity_tolerance:
            aub=np.concatenate((aub,np.c_[a,np.full(len(w),-velocity_tolerance)],
                                np.c_[-a,np.full(len(w),-velocity_tolerance)]),0)
            rhs=np.r_[rhs,w,-w]
            eq=beq=None
        else:
            eq=np.c_[a,np.zeros(len(w))]
            beq=w
        x,mu,yeq,attempts,method=_solve_velocity_lp(linprog,aub,rhs,eq,beq,obj,w)
        if attempts:
            _record_lp_recovery(a,p,mn,w,velocity_tolerance,attempts,method)
        if x is None:
            raise RuntimeError("V0.4 LP failed after certified retries: "+str(attempts))
        u,rho=x[:-1],max(0.,float(x[-1]))
        y=mu[2*n:2*n+len(w)]-mu[2*n+len(w):] if velocity_tolerance else yeq
        values.append(rho)
        # d opt / d A = -dual * x for SciPy RHS marginals.
        gj.append(-y[:,None]*u[None,:])
        gb.append(mu[:n]*rho)
        gc.append(mu[n:2*n]*rho)
        gv.append(y)
    def tensor(x,like):
        return torch.as_tensor(np.asarray(x),device=like.device,dtype=like.dtype)
    # First-order envelope derivative, exact away from active-set changes.
    out=tensor(values,J)
    for x,g in ((J,gj),(bp,gb),(bm,gc),(v,gv)):
        out=out+((x-x.detach())*tensor(g,x)).reshape(x.shape[0],-1).sum(-1)
    return out


def velocity_objective(robot,physical,raw_future,*,velocity_tolerance=0.):
    """Full valid prefix only; raw_future [B,H+2,61] includes terminal lookahead.
    No padded or out-of-episode rows accepted by the caller.
    """
    h=physical.shape[1]
    if raw_future.shape!=(physical.shape[0],h+2,61):
        raise ValueError("exact anchor and H+1 observed future states required")
    if not torch.isfinite(raw_future).all() or not torch.isfinite(physical).all():
        raise ValueError("nonfinite physical inputs")
    Q,U=robot.rollout(physical,raw_future[:,0])
    with torch.no_grad():
        Qref,_=robot.observed_reference(raw_future)
        Pref,_=robot.fk_jac(Qref)
        Vref=(Pref[:,1:]-Pref[:,:-1])/robot.dt
    P,J=robot.fk_jac(Q)
    bp,bm=robot.bounds(Q)
    R=actual_demand(U,bp[:,:-1],bm[:,:-1],rated=torch.cat((robot.base_cap,robot.cap)))
    Cact=R.amax(1)
    Cend=minimum_demand(J[:,-1],bp[:,-1],bm[:,-1],Vref[:,-1],
                        velocity_tolerance=velocity_tolerance)
    C=torch.maximum(Cact,Cend)
    # Explicitly recover illegal predicted positions without a separate weighted loss.
    over=robot.overrun(Q[:,1:]).amax((1,2))
    C=torch.maximum(C,torch.where(over>0,1+over,torch.zeros_like(over)))
    # Mean squared distance per TCP; units m^2. No arbitrary FK weight.
    fk=(P[:,1:].reshape(-1,h,2,3)-Pref[:,1:h+1].reshape(-1,h,2,3)).square().sum(-1).mean()
    return dict(C=C, Cact=Cact, Cend=Cend, fk=fk, Q=Q, U=U, P=P, Vref=Vref,
                R=R, position_overrun=over)


class PrimalDual(nn.Module):
    """Explicit positive baseline thresholds; update once per optimizer step.
    Persist buffers in the training checkpoint; no fixed FK/velocity weights.
    """
    def __init__(self,eps_p,eps_a,dual_lr):
        super().__init__()
        if not all(math.isfinite(x) and x>0 for x in (eps_p,eps_a,dual_lr)):
            raise ValueError("positive measured baseline thresholds and dual LR required")
        self.register_buffer("eps",torch.tensor([eps_p,eps_a]))
        self.register_buffer("lam",torch.zeros(2))
        self.register_buffer("dual_lr",torch.tensor(dual_lr))
    def forward(self,C,fk,fm):
        g=torch.stack((fk,fm))/self.eps-1
        return C.mean()+(self.lam.detach()*g).sum(),g
    @torch.no_grad()
    def dual_step(self,g):
        self.lam.add_(self.dual_lr*g.detach()).clamp_min_(0)
