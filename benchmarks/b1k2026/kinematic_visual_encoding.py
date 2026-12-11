"""V0.3 research primitives: observation-only visual geometry and paired FK response.

Not a registered training recipe. Integration must prove processor alignment,
native checkpoint reload, and matched train/inference behavior before launch.
No target ground truth enters the model. The paired objective requires
independent real expert observations/actions, not synthetic RGB edits.
"""
import torch
from torch import nn
from torch.nn import functional as F


class KinematicVisualEncoding(nn.Module):
    """Zero-output-initialized residual on existing image tokens only.

    Ray origin/direction and hand poses are measured from the current
    observation in a common robot-base frame. Hand transforms are
    base_from_hand [B,2,4,4], left then right, from verified FK.
    No joint tokens, no attention replacement, no global map.
    """
    def __init__(self, visual_dim: int, width: int = 128):
        super().__init__()
        if visual_dim < 1 or width < 1:
            raise ValueError("invalid feature dimensions")
        self.visual_dim = visual_dim
        self.encoder = nn.Sequential(nn.Linear(18, width), nn.SiLU(),
                                     nn.Linear(width, visual_dim, bias=False))
        if not self.encoder[-1].weight.is_meta:
            nn.init.zeros_(self.encoder[-1].weight)

    @torch.no_grad()
    def reset_fresh_adapter(self):
        """Only after fresh base load, never on trained checkpoint reload."""
        self.encoder[0].reset_parameters()
        nn.init.zeros_(self.encoder[-1].weight)

    def forward(self, visual, *, ray_origin, ray_direction, ray_valid,
                image_mask, attention_mask, body_valid, hand_pose):
        if visual.ndim != 3 or visual.shape[-1] != self.visual_dim:
            raise ValueError("visual [B,S,D] required")
        b, s, _ = visual.shape
        if ray_origin.shape != (b, s, 3) or ray_direction.shape != (b, s, 3):
            raise ValueError("rays must match native sequence")
        if hand_pose.shape != (b, 2, 4, 4):
            raise ValueError("verified left/right hand transforms required")
        for mask in (ray_valid, image_mask, attention_mask):
            if mask.shape != (b, s) or mask.dtype != torch.bool:
                raise ValueError("native boolean masks required")
        if body_valid.shape != (b,) or body_valid.dtype != torch.bool:
            raise ValueError("body_valid must be bool [B]")
        valid = ray_valid & image_mask & attention_mask & body_valid[:, None]
        # Invalid/padded rows must not propagate nonfinite geometry.
        origin = torch.where(valid[..., None], ray_origin.float(), 0.)
        direction = torch.where(valid[..., None], ray_direction.float(), 0.)
        pose = torch.where(body_valid[:, None, None, None], hand_pose.float(), 0.)
        if not (torch.isfinite(origin).all() and torch.isfinite(direction).all()
                and torch.isfinite(pose).all()):
            raise ValueError("nonfinite valid geometry")
        norm = direction.norm(dim=-1)
        if (valid & (norm < 1e-6)).any():
            raise ValueError("valid camera ray has zero length")
        direction = F.normalize(direction, dim=-1, eps=1e-6)
        rotation = pose[..., :3, :3]
        translation = pose[..., :3, 3]
        hand_o = torch.einsum("bhij,bhsi->bhsj", rotation,
                              origin[:, None] - translation[:, :, None])
        hand_d = torch.einsum("bhij,bsi->bhsj", rotation, direction)
        # Two hand-relative coordinate systems plus robot-base ray.
        feature = torch.cat((origin, direction,
                             hand_o[:, 0], hand_d[:, 0],
                             hand_o[:, 1], hand_d[:, 1]), dim=-1)
        delta = self.encoder(feature.to(self.encoder[0].weight.dtype))
        delta = torch.where(valid[..., None], delta, torch.zeros_like(delta))
        # Preserve exact values for non-image, invalid or state-dropout tokens.
        return torch.where(valid[..., None], visual + delta.to(visual.dtype), visual)


def paired_fk_response_loss(pred_displacement, expert_displacement,
                            pair_indices, valid_mask, *, scale_m: float = 0.1):
    """Match expert response differences on certified cross-episode pairs.

    Displacements [B,H,2,3] are decoded from clean actions via differentiable
    whole-body FK, relative to each initial observed hand pose, expressed in
    the same aligned orientation/metric frame. Never pass raw flow velocity.
    pair_indices [P,2] and valid_mask [P,H,2] come from an audited pair sampler;
    it must ensure same stage, comparable states, real different visual
    targets, disjoint episodes, compatible action horizon and active hands.
    Do not form pairs from shuffled images or contact-mismatched stages.
    """
    if pred_displacement.shape != expert_displacement.shape or (
            pred_displacement.ndim != 4 or pred_displacement.shape[-2:] != (2, 3)):
        raise ValueError("matching [B,H,2,3] displacements required")
    b, h = pred_displacement.shape[:2]
    if pair_indices.ndim != 2 or pair_indices.shape[-1] != 2 or pair_indices.dtype != torch.long:
        raise ValueError("pair_indices must be int64 [P,2]")
    if valid_mask.shape != (len(pair_indices), h, 2) or valid_mask.dtype != torch.bool:
        raise ValueError("pair valid_mask must be bool [P,H,2]")
    if not scale_m > 0:
        raise ValueError("positive metric scale required")
    if len(pair_indices) and ((pair_indices < 0).any() or
            (pair_indices >= b).any() or (pair_indices[:, 0] == pair_indices[:, 1]).any()):
        raise ValueError("invalid pair indices")
    i, j = pair_indices.unbind(-1)
    pred = pred_displacement.float()
    expert = expert_displacement.detach().float()
    error = (pred[i] - pred[j]) - (expert[i] - expert[j])
    error = torch.where(valid_mask[..., None], error, torch.zeros_like(error))
    if not torch.isfinite(error).all():
        raise ValueError("nonfinite valid pair error")
    count = valid_mask.sum()
    loss = (error / scale_m).square().sum() / (3 * count.clamp_min(1))
    return loss, count.detach()
