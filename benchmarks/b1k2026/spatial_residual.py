"""Opt-in R1Pro current-view residual for pinned B1K-2026 GR00T N1.7.

No history, simulator truth, old 2025 state mapping, or changes to the native
flow target. This module is a research candidate, not a registered training
recipe. The default native model remains unchanged. See the adjacent README.
"""
from pathlib import Path
import argparse
import ast
import hashlib

import torch
from torch import nn
from torch.nn import functional as F


# Order of modality_keys in pinned examples/b1k/r1pro.py, NOT raw 61D offsets.
GROUPS = (
    ("base", 0, 3, 0, 3),
    ("torso", 3, 7, 3, 7),
    ("left_arm", 7, 14, 7, 14),
    ("left_gripper", 14, 16, 14, 15),
    ("right_arm", 16, 23, 15, 22),
    ("right_gripper", 23, 25, 22, 23),
)


class R1ProSpatialResidual(nn.Module):
    """Current image-token retrieval, one query per action institution.

    The body enters retrieval queries only. Values come only from current
    image positions in the native contextualized VLM sequence. This is a
    visual-conditioned group residual, not calibrated metric FK grounding.
    """
    def __init__(self, visual_dim: int, hidden_dim: int, width: int = 128):
        super().__init__()
        if min(visual_dim, hidden_dim, width) <= 0:
            raise ValueError("positive feature dimensions required")
        self.width = width
        self.body = nn.ModuleList(nn.Linear(se - ss, width) for _, ss, se, _, _ in GROUPS)
        self.group_query = nn.Parameter(torch.empty(len(GROUPS), width))
        self.qnorm = nn.LayerNorm(width)
        self.vision_norm = nn.LayerNorm(visual_dim)
        self.key = nn.Linear(visual_dim, width, bias=False)
        self.value = nn.Linear(visual_dim, width, bias=False)
        self.knorm = nn.LayerNorm(width)
        self.hidden = nn.Linear(hidden_dim, width)
        self.heads = nn.ModuleList(nn.Linear(width, ae - aa, bias=False)
                                   for _, _, _, aa, ae in GROUPS)
        # HF may construct the new branch on meta before weight loading.
        # Fresh-base callers must reset after materialization; reload callers
        # must preserve the learned state dict.
        if not any(p.is_meta for p in self.parameters()):
            self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        """Call after loading an ORIGINAL base, never after resume/reload.

        Explicit initialization is needed after HF meta/no-init loading of
        newly added parameters. The upstream base tensors are not touched.
        """
        if any(p.is_meta for p in self.parameters()):
            raise RuntimeError("materialize adapter before fresh initialization")
        nn.init.normal_(self.group_query, std=0.02)
        for module in (*self.body, self.qnorm, self.vision_norm,
                       self.key, self.value, self.knorm, self.hidden):
            module.reset_parameters()
        for head in self.heads:
            nn.init.zeros_(head.weight)

    def prepare(self, visual, image_mask, attention_mask, state):
        """Cache current visual context once per real decision, not per flow step."""
        if visual.ndim != 3 or image_mask.shape != visual.shape[:2]:
            raise ValueError("native visual tokens / image_mask shape mismatch")
        if attention_mask.shape != image_mask.shape:
            raise ValueError("native attention mask shape mismatch")
        if state.ndim != 3 or state.shape[1] != 1 or state.shape[0] != visual.shape[0] or state.shape[-1] < 25:
            raise ValueError("R1Pro requires [B,1,>=25] packed state")
        valid = image_mask.bool() & attention_mask.bool()
        has_image = valid.any(dim=1)
        # Invalid tokens must not affect values or normalization, including
        # non-finite padding. No softmax over an all-masked row.
        clean = torch.where(valid[..., None], visual, torch.zeros_like(visual))
        clean = self.vision_norm(clean)
        keys = self.knorm(self.key(clean))
        values = self.value(clean)
        queries = torch.stack([layer(state[:, 0, ss:se])
                               for layer, (_, ss, se, _, _) in zip(self.body, GROUPS)], dim=1)
        queries = self.qnorm(queries + self.group_query[None])
        logits = (queries.float() @ keys.float().transpose(-2, -1)) / self.width**0.5
        logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
        logits = torch.where(has_image[:, None, None], logits, torch.zeros_like(logits))
        weights = logits.softmax(dim=-1).to(values.dtype)
        weights = torch.where(valid[:, None, :], weights, torch.zeros_like(weights))
        context = weights @ values
        return context, has_image

    def correct(self, action_hidden, base_velocity, prepared):
        """Return the normalized flow field; keep all padded columns unchanged."""
        context, has_image = prepared
        if action_hidden.ndim != 3 or base_velocity.ndim != 3:
            raise ValueError("expected [B,H,D] hidden and velocity")
        if action_hidden.shape[:2] != base_velocity.shape[:2] or base_velocity.shape[-1] < 23:
            raise ValueError("native action horizon / dimensions mismatch")
        if context.shape != (base_velocity.shape[0], len(GROUPS), self.width):
            raise ValueError("group context shape mismatch")
        hidden = F.silu(self.hidden(action_hidden))
        # Multiplicative conditioning keeps a direct state-only residual
        # path out of the adapter. Native base hidden features remain intact.
        delta = torch.cat([head(hidden * context[:, i, None, :])
                           for i, head in enumerate(self.heads)], dim=-1)
        delta = torch.where(has_image[:, None, None], delta, torch.zeros_like(delta))
        corrected = base_velocity[..., :23] + delta.to(base_velocity.dtype)
        return torch.cat((corrected, base_velocity[..., 23:]), dim=-1)


# Pinned upstream Git blob IDs; no edits to the canonical upstream checkout.
NATIVE_FILES = {
    "gr00t/configs/model/gr00t_n1d7.py": "f7815781aa92cfceb01a38c2ab14df35b18267b0",
    "gr00t/model/gr00t_n1d7/gr00t_n1d7.py": "346b597a4b9a115a9a5b1053621f47f07833da09",
}


def _blob(data):
    return hashlib.sha1(("blob %d\0" % len(data)).encode() + data).hexdigest()


def _replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError("native integration anchor changed: " + old[:80])
    return source.replace(old, new, 1)


def render_native_overlay(source_root):
    """Return verified patched file texts; never modify the input tree."""
    root = Path(source_root)
    originals = {}
    for name, expected in NATIVE_FILES.items():
        data = (root / name).read_bytes()
        if _blob(data) != expected:
            raise ValueError("not the verified pinned native source: " + name)
        originals[name] = data.decode("utf-8")
    config_path, model_path = NATIVE_FILES
    cfg, src = originals[config_path], originals[model_path]
    cfg = _replace(cfg, "    # State augmentation parameters\n",
                   "    # Opt-in research candidate; default baseline unchanged.\n"
                   "    r1pro_spatial_residual: bool = False\n\n"
                   "    # State augmentation parameters\n")
    src = _replace(src,
        "        self.set_trainable_parameters(\n"
        "            config.tune_projector, config.tune_diffusion_model, config.tune_vlln\n"
        "        )\n",
        "        self.set_trainable_parameters(\n"
        "            config.tune_projector, config.tune_diffusion_model, config.tune_vlln\n"
        "        )\n"
        "        self.spatial_residual = None\n"
        "        if config.r1pro_spatial_residual:\n"
        "            if config.state_history_length != 1 or config.apply_sincos_state_encoding:\n"
        "                raise ValueError('R1Pro spatial adapter requires native single-frame state without sincos')\n"
        "            from .r1pro_spatial_residual import R1ProSpatialResidual\n"
        "            self.spatial_residual = R1ProSpatialResidual(\n"
        "                config.backbone_embedding_dim, config.hidden_size)\n")
    src = _replace(src, "        # Dropout state features (training only): zero out dropped states.\n",
        "        spatial_state = action_input.state\n"
        "        # Dropout state features (training only): zero out dropped states.\n")
    src = _replace(src, "            state_features = state_features * (1 - do_dropout)\n",
        "            state_features = state_features * (1 - do_dropout)\n"
        "            if self.spatial_residual is not None:\n"
        "                spatial_state = spatial_state * (1 - do_dropout)\n"
        "        spatial_context = None\n"
        "        if self.spatial_residual is not None:\n"
        "            spatial_context = self.spatial_residual.prepare(\n"
        "                vl_embeds, backbone_output.image_mask,\n"
        "                backbone_output.backbone_attention_mask, spatial_state)\n")
    src = _replace(src, "        pred_actions = pred[:, -actions.shape[1] :]\n",
        "        pred_actions = pred[:, -actions.shape[1] :]\n"
        "        if self.spatial_residual is not None:\n"
        "            pred_actions = self.spatial_residual.correct(\n"
        "                model_output[:, -actions.shape[1]:], pred_actions, spatial_context)\n")
    src = _replace(src, "        # Run denoising steps.\n",
        "        spatial_context = None\n"
        "        if self.spatial_residual is not None:\n"
        "            spatial_context = self.spatial_residual.prepare(\n"
        "                vl_embeds, backbone_output.image_mask,\n"
        "                backbone_output.backbone_attention_mask, action_input.state)\n"
        "        # Run denoising steps.\n")
    src = _replace(src, "            pred_velocity = pred[:, -self.action_horizon :]\n",
        "            pred_velocity = pred[:, -self.action_horizon :]\n"
        "            if self.spatial_residual is not None:\n"
        "                pred_velocity = self.spatial_residual.correct(\n"
        "                    model_output[:, -self.action_horizon:], pred_velocity, spatial_context)\n")
    module_path = str(Path(model_path).with_name("r1pro_spatial_residual.py"))
    result = {config_path: cfg, model_path: src,
              module_path: Path(__file__).read_text(encoding="utf-8")}
    for name, content in result.items():
        ast.parse(content, filename=name)
    return result


def write_native_overlay(source_root, output):
    source_root, output = Path(source_root).resolve(), Path(output).resolve()
    if output == source_root or source_root in output.parents or output.exists():
        raise ValueError("output must be a new directory outside the pinned source tree")
    rendered = render_native_overlay(source_root)
    for name, source in rendered.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return sorted(rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render an isolated opt-in native source overlay")
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    for path in write_native_overlay(args.source_root, args.output):
        print(path)
