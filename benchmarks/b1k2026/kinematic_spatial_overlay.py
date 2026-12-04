"""Render the opt-in N1.7 integration without editing the canonical checkout.

Only accepts the verified native source blobs. An enabled model requires
explicit sequence-aligned geometry inputs; no guessed FK or simulator truth.
The processor/collator producing these inputs is a separate verified contract.
"""
import argparse
import ast
import hashlib
from pathlib import Path

NATIVE_FILES = {
    "gr00t/configs/model/gr00t_n1d7.py": "f7815781aa92cfceb01a38c2ab14df35b18267b0",
    "gr00t/model/gr00t_n1d7/gr00t_n1d7.py": "346b597a4b9a115a9a5b1053621f47f07833da09",
}


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError("native anchor changed: " + old[:80])
    return src.replace(old, new, 1)


def render(source_root):
    root = Path(source_root)
    originals = {}
    for name, expected in NATIVE_FILES.items():
        data = (root / name).read_bytes()
        blob = hashlib.sha1(("blob %d\0" % len(data)).encode() + data).hexdigest()
        if blob != expected:
            raise ValueError("unverified native file: " + name)
        originals[name] = data.decode("utf-8")
    cfg_path, model_path = NATIVE_FILES
    cfg, src = originals[cfg_path], originals[model_path]
    cfg = replace(cfg, "    # State augmentation parameters\n",
        "    # Opt-in, verified topology and mapping; None = native baseline.\n"
        "    kinematic_spatial_config: dict | None = None\n\n"
        "    # State augmentation parameters\n")
    src = replace(src,
        "        self.set_trainable_parameters(\n"
        "            config.tune_projector, config.tune_diffusion_model, config.tune_vlln\n"
        "        )\n",
        "        self.set_trainable_parameters(\n"
        "            config.tune_projector, config.tune_diffusion_model, config.tune_vlln\n"
        "        )\n"
        "        self.kinematic_spatial = None\n"
        "        if config.kinematic_spatial_config is not None:\n"
        "            from .kinematic_spatial_residual import KinematicSpatialResidual\n"
        "            spec = dict(config.kinematic_spatial_config)\n"
        "            self.kinematic_spatial = KinematicSpatialResidual(\n"
        "                visual_dim=config.backbone_embedding_dim, hidden_dim=config.hidden_size, **spec)\n")
    src = replace(src, "    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:\n",
        "    def _prepare_kinematic_spatial(self, backbone_output, action_input, dropout=None):\n"
        "        if self.kinematic_spatial is None:\n"
        "            return None\n"
        "        if 'kinematic_geometry' not in action_input:\n"
        "            raise ValueError('Enabled kinematic adapter needs verified geometry input')\n"
        "        geometry = dict(action_input['kinematic_geometry'])\n"
        "        if dropout is not None:\n"
        "            geometry['body_valid'] = geometry['body_valid'].bool() & ~dropout.reshape(-1).bool()\n"
        "        return self.kinematic_spatial.prepare(\n"
        "            visual=backbone_output.backbone_features,\n"
        "            image_mask=backbone_output.image_mask.bool(),\n"
        "            attention_mask=backbone_output.backbone_attention_mask.bool(), **geometry)\n\n"
        "    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:\n")
    src = replace(src, "        # Dropout state features (training only): zero out dropped states.\n",
        "        do_dropout = None\n"
        "        # Dropout state features (training only): zero out dropped states.\n")
    src = replace(src, "        # Embed noised action trajectory.\n        actions = action_input.action\n",
        "        spatial = self._prepare_kinematic_spatial(backbone_output, action_input, do_dropout)\n"
        "        # Embed noised action trajectory.\n        actions = action_input.action\n")
    src = replace(src, "        pred_actions = pred[:, -actions.shape[1] :]\n",
        "        pred_actions = pred[:, -actions.shape[1] :]\n"
        "        if self.kinematic_spatial is not None:\n"
        "            pred_actions = self.kinematic_spatial.correct(\n"
        "                hidden=model_output[:, -actions.shape[1]:], noisy_action=noisy_trajectory,\n"
        "                base_velocity=pred_actions, flow_time=t[:, 0, 0], prepared=spatial)\n")
    src = replace(src, "        # Run denoising steps.\n",
        "        spatial = self._prepare_kinematic_spatial(backbone_output, action_input)\n"
        "        # Run denoising steps.\n")
    src = replace(src, "            pred_velocity = pred[:, -self.action_horizon :]\n",
        "            pred_velocity = pred[:, -self.action_horizon :]\n"
        "            if self.kinematic_spatial is not None:\n"
        "                pred_velocity = self.kinematic_spatial.correct(\n"
        "                    hidden=model_output[:, -self.action_horizon:], noisy_action=actions,\n"
        "                    base_velocity=pred_velocity, flow_time=actions.new_full((batch_size,), t_cont),\n"
        "                    prepared=spatial)\n")
    src = replace(src, "        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)\n",
        "        geometry = action_inputs.pop('kinematic_geometry', None)\n"
        "        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)\n"
        "        if geometry is not None:\n"
        "            # Keep calibrated physical geometry in its original float precision.\n"
        "            action_inputs['kinematic_geometry'] = tree.map_structure(\n"
        "                lambda x: x.to(self.device), geometry)\n")
    module_path = str(Path(model_path).with_name("kinematic_spatial_residual.py"))
    result = {cfg_path: cfg, model_path: src,
              module_path: Path(__file__).with_name("kinematic_spatial_residual.py").read_text()}
    for name, source in result.items():
        ast.parse(source, filename=name)
    return result


def write(source_root, output):
    root, dst = Path(source_root).resolve(), Path(output).resolve()
    if dst == root or root in dst.parents or dst.exists():
        raise ValueError("output must be a new directory outside the native checkout")
    result = render(root)
    for name, source in result.items():
        path = dst / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    return sorted(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    for f in write(args.source_root, args.output):
        print(f)
