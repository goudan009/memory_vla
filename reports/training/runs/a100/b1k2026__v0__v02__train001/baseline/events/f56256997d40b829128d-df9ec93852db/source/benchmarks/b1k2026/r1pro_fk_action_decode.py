"""Train009 native relative-action to physical FK command conversion.

No new inference dependency. Statistics must be the actual checkpoint's
statistics.json, with native use_relative_action and use_percentiles true.
Only FK-relevant commands are decoded; gripper aperture is deliberately
excluded because the USD EEF helper is fixed to the gripper link.
"""
import torch
from torch import nn


class R1ProFKActionDecoder(nn.Module):
    JOINT_GROUPS = (("torso", 3, 7, 53, 57),
                    ("left_arm", 7, 14, 3, 10),
                    ("right_arm", 15, 22, 28, 35))

    def __init__(self, statistics, embodiment="new_embodiment"):
        super().__init__()
        stats = statistics[embodiment]
        self._bounds("base", stats["action"]["base"], "q01", "q99", (3,))
        for name, a0, a1, _, _ in self.JOINT_GROUPS:
            self._bounds(name, stats["relative_action"][name], "min", "max", (16, a1-a0))
        self.register_buffer("base_scale", torch.tensor([.75, .75, 1.]), persistent=False)

    def _bounds(self, name, source, lo_key, hi_key, shape):
        lo = torch.as_tensor(source[lo_key], dtype=torch.float32)
        hi = torch.as_tensor(source[hi_key], dtype=torch.float32)
        if lo.shape != shape or hi.shape != shape:
            raise ValueError(f"unexpected Train009 normalization shape for {name}")
        if not torch.isfinite(lo).all() or not torch.isfinite(hi).all() or (hi < lo).any():
            raise ValueError(f"invalid Train009 statistics for {name}")
        self.register_buffer(name+"_lo", lo, persistent=False)
        self.register_buffer(name+"_hi", hi, persistent=False)

    def _decode(self, value, name):
        lo, hi = getattr(self, name+"_lo"), getattr(self, name+"_hi")
        if lo.ndim == 2:
            lo, hi = lo[:value.shape[1]], hi[:value.shape[1]]
        return (value.clamp(-1., 1.) + 1.) * .5 * (hi-lo) + lo

    def forward(self, normalized, raw_state):
        if normalized.ndim != 3 or normalized.shape[-1] != 23 or not 1 <= normalized.shape[1] <= 16:
            raise ValueError("expected [B,1..16,23] Train009 action prefix")
        if raw_state.shape != (normalized.shape[0], 61):
            raise ValueError("expected initial unnormalized raw61 state")
        with torch.autocast(device_type=normalized.device.type, enabled=False):
            a = normalized.float()
            raw = torch.where(torch.isfinite(raw_state), raw_state.float(), 0.)
            base = self._decode(a[..., :3], "base").clamp(-1., 1.) * self.base_scale
            groups = {}
            for name, a0, a1, s0, s1 in self.JOINT_GROUPS:
                groups[name] = self._decode(a[..., a0:a1], name) + raw[:, None, s0:s1]
            # Not physical gripper commands: unused placeholders for fixed EEF point.
            ignored = torch.zeros_like(a[..., 14:15])
            return torch.cat((base, groups["torso"], groups["left_arm"], ignored,
                              groups["right_arm"], ignored), dim=-1)
