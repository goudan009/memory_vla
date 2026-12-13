"""V0.2: differentiable whole-body TCP position loss, training only.

Consumes the existing verified R1ProGeometry provider. No camera feature
adapter, new model parameters, object poses or inference-time dependency.
The caller must bind the actual Train009 action decoder, control period,
TCP links and native flow-time convention before enabling the loss.
"""
import math
import torch
from torch import nn


class WholeBodyFK(nn.Module):
    """Batched FK in the initial base frame; 23D physical native actions.

    Commands: the three planar base velocity channels followed by the
    verified provider's action_to_node entries. Only absolute joint-position
    commands are supported; callers must verify the native controller.
    TCP points are link origins or explicitly calibrated local offsets.
    """
    def __init__(self, geometry, *, tcp_links, tcp_offsets, dt,
                 velocity_frame, held_state_indices=()):
        super().__init__()
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("verified positive control period required")
        if velocity_frame not in ("body", "initial_base"):
            raise ValueError("explicit native planar velocity frame required")
        if len(tcp_links) != 2 or len(set(tcp_links)) != 2:
            raise ValueError("two distinct verified TCP links required")
        self.dt = float(dt)
        self.velocity_frame = velocity_frame
        self.tcp_nodes = tuple(geometry.link_indices[k] for k in tcp_links)
        offsets = torch.as_tensor(tcp_offsets, dtype=torch.float32)
        if offsets.shape != (2, 3) or not torch.isfinite(offsets).all():
            raise ValueError("two finite TCP offsets required")
        self.register_buffer("offsets", offsets, persistent=False)
        command_nodes = list(geometry.action_to_node)
        if len(command_nodes) != 23 or command_nodes[:3] != [-1] * 3:
            raise ValueError("native 23D action mapping required")
        direct = {}
        joint_by_node = {j[1]: j for j in geometry.joints}
        for ai, node in enumerate(command_nodes[3:], 3):
            if node < 0:
                continue
            if ai in (14, 22) and node == self.tcp_nodes[(ai == 22)]:
                # Gripper open/close command does not move the EEF helper origin.
                continue
            if node not in joint_by_node:
                raise ValueError("command mapped to non-joint node")
            mapping = joint_by_node[node][-1]
            if mapping is None:
                raise ValueError("command mapped to fixed joint")
            idx, mul, offset = mapping
            if mul != 1 or offset != 0:
                raise ValueError("command must map to source, not mimic")
            if idx in direct:
                raise ValueError("duplicate physical joint command")
            direct[idx] = ai
        required = set()
        for node in self.tcp_nodes:
            while node > 0:
                required.add(node)
                node = geometry.parents[node]
        self.chain = []
        needed_actions = {0, 1, 2}
        needed_state = set()
        for parent, ji, li, kind, origin, axis, mapping in geometry.joints:
            if li not in required:
                continue
            key = len(self.chain)
            self.register_buffer(f"origin_{key}", torch.as_tensor(origin, dtype=torch.float32), persistent=False)
            self.register_buffer(f"axis_{key}", torch.as_tensor(axis, dtype=torch.float32), persistent=False)
            ai = -1
            if mapping is not None:
                idx, _, _ = mapping
                if idx in direct:
                    ai = direct[idx]
                    needed_actions.add(ai)
                elif idx in held_state_indices:
                    needed_state.add(idx)
                else:
                    raise ValueError(f"unmapped movable TCP ancestor: state[{idx}]")
            self.chain.append((parent, li, kind, mapping, ai))
        self.needed_actions = tuple(sorted(needed_actions))
        self.needed_state = tuple(sorted(needed_state))

    @staticmethod
    def _rotation(axis, angle):
        x, y, z = axis.unbind()
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
        a = angle[..., None, None]
        eye = torch.eye(3, device=angle.device, dtype=angle.dtype)
        return eye + a.sin() * skew + (1 - a.cos()) * (skew @ skew)

    def _base_pose(self, a):
        # Constant twist over each control interval. Initial base is identity.
        dphi = a[..., 2] * self.dt
        phi = dphi.cumsum(dim=1)
        vx, vy = a[..., 0], a[..., 1]
        if self.velocity_frame == "body":
            # Stable analytic SE(2) integration including the zero-yaw limit.
            sinc = torch.sinc(dphi / math.pi)
            cosc = .5 * dphi * torch.sinc(dphi / (2 * math.pi)).square()
            dx = self.dt * (sinc * vx - cosc * vy)
            dy = self.dt * (cosc * vx + sinc * vy)
            prev = phi - dphi
            dx, dy = prev.cos() * dx - prev.sin() * dy, prev.sin() * dx + prev.cos() * dy
        else:
            dx, dy = self.dt * vx, self.dt * vy
        x, y = dx.cumsum(1), dy.cumsum(1)
        z, o = torch.zeros_like(x), torch.ones_like(x)
        return torch.stack((phi.cos(), -phi.sin(), z, x,
                            phi.sin(), phi.cos(), z, y,
                            z, z, o, z, z, z, z, o), dim=-1).reshape(*x.shape, 4, 4)

    def forward(self, physical, raw_state, *, return_rotations=False):
        if physical.ndim != 3 or physical.shape[-1] != 23:
            raise ValueError("physical actions must be [B,H,23]")
        if raw_state.shape != (physical.shape[0], 61):
            raise ValueError("initial raw proprio must be [B,61]")
        a, raw = physical.float(), raw_state.float()
        poses = {0: self._base_pose(a)}
        for k, (parent, li, kind, mapping, ai) in enumerate(self.chain):
            pre = poses[parent] @ getattr(self, f"origin_{k}")
            if kind == "fixed":
                poses[li] = pre
                continue
            idx, mul, offset = mapping
            value = (a[..., ai] if ai >= 0 else raw[:, idx, None].expand_as(a[..., 0])) * mul + offset
            axis = getattr(self, f"axis_{k}")
            r, p = pre[..., :3, :3], pre[..., :3, 3]
            if kind in ("revolute", "continuous"):
                r = r @ self._rotation(axis, value)
            elif kind == "prismatic":
                p = p + (r @ (axis * value[..., None]).unsqueeze(-1)).squeeze(-1)
            else:
                raise ValueError(f"unsupported joint: {kind}")
            upper = torch.cat((r, p[..., None]), dim=-1)
            poses[li] = torch.cat((upper, pre[..., 3:4, :]), dim=-2)
        points, rotations = [], []
        for i, node in enumerate(self.tcp_nodes):
            t = poses[node]
            points.append(t[..., :3, 3] + (t[..., :3, :3] @ self.offsets[i, :, None]).squeeze(-1))
            if return_rotations:
                rotations.append(t[..., :3, :3])
        positions = torch.stack(points, dim=2)
        if return_rotations:
            return positions, torch.stack(rotations, dim=2)
        return positions


def fk_position_loss(*, fk, prediction, noisy, clean, tau_data,
                     action_mask, raw_state, decode_physical, horizon=8,
                     reference_m=1.0, step_valid=None, return_orientation=False):
    """Auxiliary FM loss; prediction is the native noise-to-data velocity.

    All action tensors and mask must already be aligned to native 23 channels.
    decode_physical must be differentiable, reproduce native inverse
    normalization in FP32, and return physical [B,H,23] actions.
    tau_data is the clean-data interpolation coefficient, not rollout time.
    A missing required command invalidates that step and all later steps.
    """
    if prediction.shape != noisy.shape or prediction.shape != clean.shape:
        raise ValueError("unaligned FM tensors")
    if prediction.ndim != 3 or prediction.shape[-1] != 23:
        raise ValueError("expected explicitly selected native 23 channels")
    if action_mask.shape != prediction.shape:
        raise ValueError("per-action validity mask required")
    if horizon <= 0 or not math.isfinite(reference_m) or reference_m <= 0:
        raise ValueError("invalid FK horizon/reference")
    b, h, _ = prediction.shape
    if h == 0 or raw_state.shape != (b, 61):
        raise ValueError("missing physical trajectory/proprio")
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        k = min(h, horizon)
        tau = tau_data.float().reshape(b, 1, 1)
        if not torch.isfinite(tau).all() or (tau < 0).any() or (tau > 1).any():
            raise ValueError("invalid data interpolation coefficient")
        mask = action_mask[:, :k].bool()
        valid = mask[..., list(fk.needed_actions)].all(-1)
        if step_valid is not None:
            if step_valid.shape != (b, h):
                raise ValueError("step validity must be [B,H]")
            valid = valid & step_valid[:, :k].bool()
        valid = valid.cumprod(1).bool()
        valid = valid & torch.isfinite(raw_state).all(-1, keepdim=True)
        if fk.needed_state:
            valid = valid & torch.isfinite(raw_state[:, list(fk.needed_state)]).all(-1, keepdim=True)
        # Mask before decoding and FK: padding may contain nonfinite values.
        active = valid[..., None] & mask
        def sanitized(x):
            return torch.where(active, x[:, :k].float(), 0.)
        estimate = sanitized(noisy) + (1 - tau) * sanitized(prediction)
        physical_pred = decode_physical(estimate)
        with torch.no_grad():
            physical_ref = decode_physical(sanitized(clean))
        if physical_pred.shape != (b, k, 23) or physical_ref.shape != physical_pred.shape:
            raise ValueError("decoder returned non-native action shape")
        physical_pred = torch.where(valid[..., None], physical_pred, 0.)
        physical_ref = torch.where(valid[..., None], physical_ref, 0.)
        raw = torch.where(torch.isfinite(raw_state), raw_state.float(), 0.)
        if return_orientation:
            p, rotation = fk(physical_pred, raw, return_rotations=True)
            with torch.no_grad():
                target, target_rotation = fk(physical_ref, raw, return_rotations=True)
        else:
            p = fk(physical_pred, raw)
            with torch.no_grad():
                target = fk(physical_ref, raw)
        weights = tau[:, 0, 0].square()[:, None]
        denominator = valid.sum().clamp_min(1)
        error = ((p - target) / reference_m).square().sum(-1).mean(-1)
        position_loss = (torch.where(valid, error, 0.) * weights).sum() / denominator
        if not return_orientation:
            return position_loss
        # Half squared chordal SO(3) distance: 4 sin^2(theta/2).
        # Smooth near identity; no acos/log singularities, no Euler wrap.
        angular_error = .5 * (rotation - target_rotation).square().sum((-2, -1)).mean(-1)
        orientation_loss = (torch.where(valid, angular_error, 0.) * weights).sum() / denominator
        return position_loss, orientation_loss


def combine_loss(native_loss, *, weight, **kwargs):
    """Zero weight is the untouched native loss; no auxiliary graph."""
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("FK weight must be finite and nonnegative")
    if weight == 0:
        return native_loss
    return native_loss + weight * fk_position_loss(**kwargs)


def calibrated_weight(native_loss, auxiliary_loss, prediction, target_ratio=.075):
    """One-time output-gradient calibration, not per-step adaptive weighting.

    Caller aggregates a few representative valid batches and freezes weight.
    This calibrates output-space gradient ratio, not parameter-space ratio.
    """
    if not 0 < target_ratio < 1:
        raise ValueError("invalid target ratio")
    g0, = torch.autograd.grad(native_loss, prediction, retain_graph=True)
    g1, = torch.autograd.grad(auxiliary_loss, prediction, retain_graph=True)
    n0, n1 = g0.float().norm().item(), g1.float().norm().item()
    if not math.isfinite(n0 + n1) or min(n0, n1) <= 0:
        raise ValueError("nonfinite or zero calibration gradient")
    return target_ratio * n0 / n1
