"""V0.4 revised: one task-conditioned lookahead auxiliary loss.

C_n = mean_{k=1..H,j=0..K-1} rho_min(Qhat[n,k], Vstar[n,k+j]).
Train with one uniform pair per eligible sample; full grid for evaluation.
The legacy actual-demand/max/primal-dual objective remains in
v04_velocity_margin.py and is NOT used by this module.
"""
import math
import numpy as np
import torch

from .v04_velocity_margin import minimum_demand, actual_demand, ACT_IDS
from .whole_body_fk_loss import fk_position_loss

HORIZON = 8
LOOKAHEAD = 8
KINEMATIC_IDS = (0, 1, 2, *ACT_IDS)


def future_metadata(episode_data, step_index, *, horizon=HORIZON, lookahead=LOOKAHEAD):
    """Fixed-shape auxiliary metadata, never a policy input.

    Caller supplies a single ordered episode; require explicit frame/episode
    identity for every eligible window. Missing future rows do not suppress FM/FK.
    """
    if horizon < 1 or lookahead < 1 or not 0 <= step_index < len(episode_data):
        raise ValueError("invalid lookahead anchor")
    count = horizon + lookahead + 1
    future = np.zeros((count, 61), dtype=np.float32)
    result = {"v04_raw_future": future, "v04_future_valid": np.bool_(False)}
    if step_index + count > len(episode_data):
        return result
    if not {"observation.state", "frame_index", "episode_index"}.issubset(episode_data.columns):
        raise ValueError("V0.4 requires explicit episode/frame identity")
    rows = episode_data.iloc[step_index:step_index+count]
    frames = np.asarray(rows["frame_index"])
    episodes = np.asarray(rows["episode_index"])
    if not np.all(episodes == episodes[0]) or not np.all(np.diff(frames) == 1):
        return result
    states = np.asarray(rows["observation.state"].tolist(), dtype=np.float32)
    if states.shape != future.shape or not np.isfinite(states).all():
        return result
    future[:] = states
    result["v04_future_valid"] = np.bool_(True)
    return result


def _indices(batch, h, k, device, generator, indices):
    if indices is None:
        # Generator optional: native torch CPU RNG must be checkpointed by trainer.
        # CPU generator is intentional so a caller can reproduce sampling.
        step = torch.randint(1, h+1, (batch,), generator=generator)
        offset = torch.randint(0, k, (batch,), generator=generator)
    else:
        step, offset = indices
        if step.dtype != torch.long or offset.dtype != torch.long:
            raise ValueError("lookahead indices must be int64")
        if step.shape != (batch,) or offset.shape != (batch,):
            raise ValueError("one pair per eligible sample")
    if not ((step>=1)&(step<=h)).all() or not ((offset>=0)&(offset<k)).all():
        raise ValueError("lookahead index out of range")
    return step.to(device), offset.to(device)


@torch.no_grad()
def task_base_alpha(robot, raw_future, scale):
    """Detached, training-only measured body-velocity prior; +/-3 frames."""
    if not math.isfinite(scale) or not .05 <= scale <= 1.:
        raise ValueError("invalid task-base calibration scale")
    r=(raw_future[:,:-1,:3].detach().float().abs()/robot.base_cap).amax(-1)
    r=torch.nn.functional.max_pool1d(r[:,None],kernel_size=7,stride=1,padding=3).squeeze(1)
    return .2+.8*(r/scale).clamp(max=1.)


def _scale_base(bounds,alpha):
    return torch.cat((bounds[...,:3]*alpha[...,None],bounds[...,3:]),dim=-1)


def sequence_cost(robot, physical, raw_future, *, lookahead=LOOKAHEAD,
                  mode="sample", generator=None, indices=None, velocity_tolerance=0.,
                  base_task_scale=None):
    """Eligible samples only. physical [B,H,23] already decoded by native decoder.

    raw_future [B,H+K+1,61] includes anchor; references detached.
    Exact LP by default, optional explicit relaxed LP has different semantics.
    Full grid gives per-sample C; sample gives one unbiased estimate.
    No R/max/PrimalDual or extra FK penalty enters C.
    """
    if physical.ndim != 3 or physical.shape[-1] != 23:
        raise ValueError("physical action shape")
    b,h,_ = physical.shape
    k = lookahead
    if b<1 or h<1 or k<1 or raw_future.shape!=(b,h+k+1,61):
        raise ValueError("lookahead requires B,H+K+1,61 consecutive observations")
    if mode not in ("sample","full") or (mode=="full" and indices is not None):
        raise ValueError("invalid lookahead evaluation mode")
    if not torch.isfinite(raw_future).all() or not torch.isfinite(physical).all():
        raise ValueError("nonfinite eligible sample")
    with torch.autocast(device_type=physical.device.type, enabled=False):
        q,u=robot.rollout(physical,raw_future[:,0].detach())
        with torch.no_grad():
            qref,_=robot.observed_reference(raw_future.detach())
            pref,_=robot.fk_jac(qref)
            vref=(pref[:,1:]-pref[:,:-1])/robot.dt
            bp,bm=robot.bounds(q.detach())
            # Diagnostics only; never backpropagate legacy actual-demand ratio.
            cact=actual_demand(u.detach(),bp[:,:-1],bm[:,:-1]).amax(1)
            over=robot.overrun(q[:,1:].detach()).amax((1,2))
            active=vref[:,1:].norm(dim=-1)>0
            coverage=active.unfold(1,k,1).any(-1).float().mean(1)
            alpha=None if base_task_scale is None else task_base_alpha(robot,raw_future,base_task_scale)
        selected_alpha=None
        rows=torch.arange(b,device=q.device)
        if mode=="sample":
            step,offset=_indices(b,h,k,q.device,generator,indices)
            qs=q[rows,step]
            target=vref[rows,step+offset]
            _,jac=robot.fk_jac(qs)
            plus,minus=robot.bounds(qs)
            if alpha is not None:
                selected_alpha=alpha[rows,step+offset]
                plus,minus=_scale_base(plus,selected_alpha),_scale_base(minus,selected_alpha)
            cost=minimum_demand(jac,plus,minus,target,velocity_tolerance=velocity_tolerance)
            grid=None
        else:
            _,jac=robot.fk_jac(q[:,1:])
            plus,minus=robot.bounds(q[:,1:])
            target=vref[:,1:].unfold(1,k,1).transpose(-1,-2).contiguous()
            # target [B,H,K,6]; match same q_k to all subsequent v_{k+j}.
            plus=plus[:,:,None].expand(-1,-1,k,-1)
            minus=minus[:,:,None].expand(-1,-1,k,-1)
            if alpha is not None:
                selected_alpha=alpha[:,1:].unfold(1,k,1)
                plus,minus=_scale_base(plus,selected_alpha),_scale_base(minus,selected_alpha)
            grid=minimum_demand(
                jac[:,:,None].expand(-1,-1,k,-1,-1).reshape(b*h*k,6,-1),
                plus.reshape(b*h*k,-1),
                minus.reshape(b*h*k,-1),
                target.reshape(b*h*k,6),velocity_tolerance=velocity_tolerance).reshape(b,h,k)
            cost=grid.mean((1,2))
            step=offset=None
        result=dict(C=cost,grid=grid,step=step,offset=offset,Vref=vref,Q=q,U=u,
                    Cact=cact,position_overrun=over,nonzero_window_coverage=coverage,
                    velocity_tolerance=velocity_tolerance)
        if selected_alpha is not None:result["base_alpha"]=selected_alpha
        return result


def velocity_objective(result, tau, *, hinge=False):
    """Keep every eligible row in the denominator; threshold before averaging."""
    cost = result["C"]
    if hinge:
        grid = result["grid"]
        cost = torch.relu(cost-1.) if grid is None else torch.relu(grid-1.).mean((1,2))
    return (tau.square()*cost).mean()


def lookahead_loss(*,robot,decoder,prediction,noisy,tau_data,action_mask,
                   raw_state,step_valid,raw_future,future_valid,
                   horizon=HORIZON,lookahead=LOOKAHEAD,mode="sample",
                   generator=None,indices=None,velocity_tolerance=0.,base_task_scale=None,hinge=False):
    """Native FM outputs -> one auxiliary loss. Padded/ineligible rows excluded
    BEFORE decode/LP. Returns graph-connected zero when no eligible label.
    Inputs must be native action columns, not a state-dropout observation.
    """
    if prediction.ndim!=3 or prediction.shape!=noisy.shape or prediction.shape!=action_mask.shape:
        raise ValueError("unaligned native FM arrays")
    b,t,d=prediction.shape
    h,k=horizon,lookahead
    if (d!=23 or not 1<=h<=t or k<1 or step_valid.shape!=(b,t)
            or raw_state.shape!=(b,61) or raw_future.shape!=(b,h+k+1,61)
            or future_valid.shape!=(b,)):
        raise ValueError("invalid V0.4 auxiliary contract")
    if future_valid.dtype!=torch.bool:
        raise ValueError("future_valid must be boolean")
    tau=tau_data.float().reshape(b)
    if not torch.isfinite(tau).all() or (tau<0).any() or (tau>1).any():
        raise ValueError("invalid flow data coefficient")
    valid=step_valid[:,:h].bool().all(1)&action_mask[:,:h,list(KINEMATIC_IDS)].bool().all((1,2))
    valid=valid&future_valid&torch.isfinite(raw_state).all(1)&torch.isfinite(raw_future).all((1,2))
    rows=valid.nonzero(as_tuple=True)[0]
    if rows.numel()==0:
        # Empty sum avoids NaN from multiplying padded values by zero.
        zero=prediction.reshape(-1)[:0].float().sum()
        return zero,dict(eligible=0,batch=b,rows=rows)
    if not torch.equal(raw_state[rows].float(),raw_future[rows,0].float()):
        raise ValueError("raw_future anchor differs from actual FK raw state")
    with torch.autocast(device_type=prediction.device.type,enabled=False):
        active=action_mask[rows,:h].bool()
        p=torch.where(active,prediction[rows,:h].float(),0.)
        a=torch.where(active,noisy[rows,:h].float(),0.)
        estimate=a+(1-tau[rows,None,None])*p
        if not torch.isfinite(estimate).all():
            raise ValueError("nonfinite eligible FM estimate")
        physical=decoder(estimate,raw_state[rows].detach())
        result=sequence_cost(robot,physical,raw_future[rows],lookahead=k,mode=mode,
                             generator=generator,indices=indices,velocity_tolerance=velocity_tolerance,
                             base_task_scale=base_task_scale)
        loss=velocity_objective(result,tau[rows],hinge=hinge)
    return loss,dict(result,eligible=int(rows.numel()),batch=b,rows=rows)


def training_loss(*,native_loss,fk,robot,decoder,prediction,noisy,clean,tau_data,
                  action_mask,raw_state,step_valid,raw_future,future_valid,
                  fk_weight,velocity_weight,horizon=HORIZON,lookahead=LOOKAHEAD,
                  mode="sample",generator=None,indices=None,velocity_tolerance=0.,base_task_scale=None):
    """Integration-ready native loss adapter; reuses V0.2 FK implementation.
    Fixed coefficients must come from matched baseline/calibration, not defaults.
    Native loss and inference policy are untouched. No workbench registration here.
    """
    if not all(math.isfinite(w) and w>=0 for w in (fk_weight,velocity_weight)):
        raise ValueError("invalid explicit weights")
    fk_loss=fk_position_loss(fk=fk,prediction=prediction,noisy=noisy,clean=clean,
                             tau_data=tau_data,action_mask=action_mask,raw_state=raw_state,
                             step_valid=step_valid,decode_physical=lambda a:decoder(a,raw_state),
                             horizon=horizon,reference_m=1.)
    base=native_loss+fk_weight*fk_loss
    if velocity_weight==0:
        return base,dict(fm=native_loss.detach(),fk=fk_loss.detach(),velocity_skipped=True)
    vel,details=lookahead_loss(robot=robot,decoder=decoder,prediction=prediction,noisy=noisy,
                               tau_data=tau_data,action_mask=action_mask,raw_state=raw_state,
                               step_valid=step_valid,raw_future=raw_future,future_valid=future_valid,
                               horizon=horizon,lookahead=lookahead,mode=mode,generator=generator,
                               indices=indices,velocity_tolerance=velocity_tolerance,
                               base_task_scale=base_task_scale)
    total=base+velocity_weight*vel
    if not torch.isfinite(total).all():
        raise RuntimeError("nonfinite V0.4 total loss")
    return total,dict(details,fm=native_loss.detach(),fk=fk_loss.detach(),vel=vel.detach())


def gradient_calibration_terms(base_loss,velocity_loss,prediction):
    """Squared output-gradient norms; aggregate representative microbatches/ranks.
    Caller retains graph and persists a fixed coefficient before formal training.
    """
    g0,=torch.autograd.grad(base_loss,prediction,retain_graph=True)
    g1,=torch.autograd.grad(velocity_loss,prediction,retain_graph=True)
    return torch.stack((g0.float().square().sum(),g1.float().square().sum())).detach()


def calibrated_velocity_weight(summed_terms,target_ratio):
    if not math.isfinite(target_ratio) or not 0<target_ratio<1:
        raise ValueError("explicit positive calibration ratio required")
    if summed_terms.shape!=(2,) or not torch.isfinite(summed_terms).all() or (summed_terms<=0).any():
        raise ValueError("zero/nonfinite signal: investigate before calibration")
    return float(target_ratio*(summed_terms[0]/summed_terms[1]).sqrt())
