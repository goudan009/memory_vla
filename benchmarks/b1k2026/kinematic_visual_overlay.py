"""Isolated V0.3 N1.7 integration for observation-only visual geometry.

The overlay is rendered only from the pinned native source.  It does not
modify the canonical checkout and it does not reuse the V0.1 spatial residual.
The only model-side insertion is a zero-initialized residual on existing image
tokens before the native DiT cross-attention.
"""
import ast
import hashlib
import json
from pathlib import Path
import shutil

from .kinematic_geometry_overlay import PINS
from .kinematic_spatial_overlay import NATIVE_FILES, replace

CONFIG = "gr00t/configs/model/gr00t_n1d7.py"
MODEL = "gr00t/model/gr00t_n1d7/gr00t_n1d7.py"
SETUP = "gr00t/model/gr00t_n1d7/setup.py"
PROCESSOR = "gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py"
LOADER = "gr00t/data/dataset/lerobot_episode_loader.py"
DATASET = "gr00t/data/dataset/sharded_single_step_dataset.py"
IMAGE = "gr00t/model/gr00t_n1d7/image_augmentations.py"
EVAL = "gr00t/eval/eval_b1k_wrapper.py"
POLICY = "gr00t/policy/gr00t_policy.py"
CORE = "gr00t/model/gr00t_n1d7/kinematic_visual_encoding.py"

HAND_LINKS = ("left_gripper_link", "right_gripper_link")
SPEC_SCHEMA = "v03-kinematic-visual-encoding-v1"


def pinned(root, name):
    data = (root / name).read_bytes()
    expected = (PINS | NATIVE_FILES)[name]
    blob = hashlib.sha1(("blob %d\0" % len(data)).encode() + data).hexdigest()
    if blob != expected:
        raise ValueError("unverified V0.3 native source: " + name)
    return data.decode("utf-8")


def visual_model_spec(provider, *, width=128):
    """Small serializable adapter config; no joint-tree or FK residual."""
    from .kinematic_geometry_inputs import load_reference

    if width < 1:
        raise ValueError("visual adapter width must be positive")
    if not isinstance(provider, object) or not hasattr(provider, "link_indices"):
        raise ValueError("verified R1Pro geometry provider required")
    missing = [name for name in HAND_LINKS if name not in provider.link_indices]
    if missing:
        raise ValueError("verified gripper FK links missing: " + ",".join(missing))
    return dict(
        schema=SPEC_SCHEMA,
        width=int(width),
        hand_links=list(HAND_LINKS),
        geometry_manifest_sha256=hashlib.sha256(provider.path.read_bytes()).hexdigest(),
    )


def hand_poses(provider, samples):
    """Select exact left/right link transforms from each full FK sample."""
    import numpy as np

    if not samples:
        raise ValueError("at least one real geometry sample required")
    indices = tuple(provider.link_indices[name] for name in HAND_LINKS)
    poses = []
    for sample in samples:
        pose = np.asarray(sample["pose"])
        if pose.ndim != 3 or pose.shape[1:] != (4, 4) or pose.shape[0] <= max(indices):
            raise ValueError("full FK pose has invalid shape")
        selected = pose[list(indices)]
        if not np.isfinite(selected).all():
            raise ValueError("nonfinite verified gripper FK pose")
        poses.append(selected.astype(np.float32, copy=False))
    return np.stack(poses)


def pack_visual_samples(samples, grids, input_ids, attention_mask,
                        image_token_id, merge_size, image_order, provider):
    """Pack native rays plus the two verified gripper transforms."""
    import torch
    from .kinematic_geometry_inputs import pack_samples

    geometry = pack_samples(
        samples, grids, input_ids, attention_mask, image_token_id,
        merge_size, image_order,
    )
    geometry["hand_pose"] = torch.from_numpy(hand_poses(provider, samples))
    return geometry


def attach_fresh_visual_adapter(model, reference):
    """Attach only after the official base model has loaded without errors."""
    import torch
    from .kinematic_geometry_inputs import load_reference
    from .kinematic_visual_encoding import KinematicVisualEncoding

    if getattr(model.action_head, "kinematic_visual", None) is not None:
        raise ValueError("fresh visual adapter cannot replace a trained adapter")
    provider = load_reference(reference)
    spec = visual_model_spec(provider)
    parameter = next(model.action_head.parameters())
    adapter = KinematicVisualEncoding(
        visual_dim=model.config.backbone_embedding_dim,
        width=spec["width"],
    )
    adapter.to(device=parameter.device, dtype=parameter.dtype)
    adapter.reset_fresh_adapter()
    adapter.requires_grad_(True)
    model.action_head.kinematic_visual = adapter
    model.config.kinematic_visual_config = spec
    model.config.kinematic_visual_geometry_spec = reference
    if hasattr(model.action_head, "config"):
        model.action_head.config.kinematic_visual_config = spec
        model.action_head.config.kinematic_visual_geometry_spec = reference
    return provider


COMMON_PATCHES = {
    LOADER: [
        [
            "        return sorted(c for c in cols if isinstance(c, str))",
            "        from benchmarks.b1k2026.kinematic_geometry_inputs import dataset_geometry_enabled, RAW_COLUMNS\n"
            "        if dataset_geometry_enabled():\n"
            "            cols.update(RAW_COLUMNS)\n"
            "        return sorted(c for c in cols if isinstance(c, str))",
        ],
        [
            "        loaded_df = pd.DataFrame()\n",
            "        loaded_df = pd.DataFrame()\n"
            "        from benchmarks.b1k2026.kinematic_geometry_inputs import dataset_geometry_enabled, RAW_COLUMNS\n"
            "        if dataset_geometry_enabled():\n"
            "            for column in RAW_COLUMNS:\n"
            "                if column not in original_df:\n"
            "                    raise ValueError(\"missing real geometry column: \" + column)\n"
            "                loaded_df[column] = original_df[column].reset_index(drop=True)\n",
        ],
    ],
    DATASET: [
        [
            "    return vla_step_data\n",
            "    from benchmarks.b1k2026.kinematic_geometry_inputs import dataset_geometry_enabled, training_metadata, METADATA_KEY\n"
            "    if dataset_geometry_enabled():\n"
            "        vla_step_data.metadata[METADATA_KEY] = training_metadata(episode_data.iloc[step_index])\n"
            "    return vla_step_data\n",
        ]
    ],
    IMAGE: [
        [
            "def apply_with_replay(transform, images, masks=None, replay=None):",
            "def apply_with_replay(transform, images, masks=None, replay=None, *,\n"
            "                      geometry_traces=None, previous_geometry=None):",
        ],
        [
            "    transformed_tensors = []\n    current_replay = replay\n",
            "    transformed_tensors = []\n"
            "    current_replay = replay\n"
            "    if geometry_traces is not None:\n"
            "        import sys\n"
            "        from benchmarks.b1k2026 import kinematic_pixel_trace\n"
            "        kinematic_pixel_trace.install(sys.modules[__name__])\n"
            "        kinematic_pixel_trace.validate_pipeline(transform, sys.modules[__name__])\n"
            "        if previous_geometry is not None and len(previous_geometry) != len(images):\n"
            "            raise ValueError(\"wrapper geometry does not match camera frames\")\n",
        ],
        [
            "        if has_replay:\n"
            "            if current_replay is None:\n"
            "                # First image - create replay data\n"
            "                augmented_image = transform(image=img_array)\n"
            "                current_replay = augmented_image[\"replay\"]\n"
            "            else:\n"
            "                # Subsequent images - use replay for consistent transforms\n"
            "                with warnings.catch_warnings():\n"
            "                    warnings.filterwarnings(\"ignore\", category=UserWarning)\n"
            "                    augmented_image = transform.replay(\n"
            "                        image=img_array, saved_augmentations=current_replay\n"
            "                    )\n"
            "        else:\n"
            "            # Regular Compose transform - no replay functionality\n"
            "            augmented_image = transform(image=img_array)\n"
            "\n"
            "        img_array = augmented_image[\"image\"]\n",
            "        if geometry_traces is not None:\n"
            "            trace, trace_token = kinematic_pixel_trace.start_frame(\n"
            "                img_array.shape[:2], None if previous_geometry is None else previous_geometry[idx])\n"
            "        try:\n"
            "            if has_replay:\n"
            "                if current_replay is None:\n"
            "                    # First image - create replay data\n"
            "                    augmented_image = transform(image=img_array)\n"
            "                    current_replay = augmented_image[\"replay\"]\n"
            "                else:\n"
            "                    # Subsequent images - use replay for consistent transforms\n"
            "                    with warnings.catch_warnings():\n"
            "                        warnings.filterwarnings(\"ignore\", category=UserWarning)\n"
            "                        augmented_image = transform.replay(\n"
            "                            image=img_array, saved_augmentations=current_replay\n"
            "                        )\n"
            "            else:\n"
            "                # Regular Compose transform - no replay functionality\n"
            "                augmented_image = transform(image=img_array)\n"
            "\n"
            "        finally:\n"
            "            if geometry_traces is not None:\n"
            "                kinematic_pixel_trace.end_frame(trace_token)\n"
            "        img_array = augmented_image[\"image\"]\n"
            "        if geometry_traces is not None:\n"
            "            geometry_traces.append(trace.finish(img_array.shape[:2]))\n",
        ],
    ],
    EVAL: [
        [
            "        batch_size = prop_state.shape[0]\n        # Process camera images from robot config\n",
            "        batch_size = prop_state.shape[0]\n"
            "        geometry_enabled = getattr(getattr(self.policy, \"processor\", None), \"geometry_provider\", None) is not None\n"
            "        original_hw = {}\n"
            "        if geometry_enabled and prop_state.shape != (batch_size, 1, 61):\n"
            "            raise ValueError(\"geometry requires raw B1K [B,1,61] proprio\")\n"
            "        # Process camera images from robot config\n",
        ],
        [
            "            camera_obs = resize_with_pad(camera_obs, *self.obs_size)\n",
            "            if geometry_enabled:\n"
            "                original_hw[camera_key] = tuple(camera_obs.shape[-3:-1])\n"
            "            camera_obs = resize_with_pad(camera_obs, *self.obs_size)\n",
        ],
        [
            "        return processed_input, batch_size\n",
            "        if geometry_enabled:\n"
            "            from benchmarks.b1k2026.kinematic_geometry_inputs import inference_metadata, METADATA_KEY\n"
            "            if any(v.shape[:2] != (batch_size, 1) for v in video.values()):\n"
            "                raise ValueError(\"actual camera frame batch/time mismatch\")\n"
            "            processed_input[METADATA_KEY] = [\n"
            "                inference_metadata(prop_state[i,0], original_hw, self.obs_size)\n"
            "                for i in range(batch_size)]\n"
            "            processed_input[\"language\"][\"annotation.human.task_description\"] = [[self.text_prompt] for _ in range(batch_size)]\n"
            "        return processed_input, batch_size\n",
        ],
        [
            "            sub_batch = {k: v[indices_needing_inference] for k, v in input_batch.items()}\n",
            "            if \"r1pro_geometry\" in input_batch:\n"
            "                from benchmarks.b1k2026.kinematic_geometry_inputs import select_observations\n"
            "                sub_batch = select_observations(input_batch, indices_needing_inference)\n"
            "            else:\n"
            "                sub_batch = {k: v[indices_needing_inference] for k, v in input_batch.items()}\n",
        ],
        [
            "            sub_batch = {k: v[indices_needing_replan] for k, v in input_batch.items()}\n",
            "            if \"r1pro_geometry\" in input_batch:\n"
            "                from benchmarks.b1k2026.kinematic_geometry_inputs import select_observations\n"
            "                sub_batch = select_observations(input_batch, indices_needing_replan)\n"
            "            else:\n"
            "                sub_batch = {k: v[indices_needing_replan] for k, v in input_batch.items()}\n",
        ],
    ],
    POLICY: [
        [
            "        return {k: _rec_to_dtype(v, dtype) for k, v in x.items()}  # type: ignore\n",
            "        return {k: v if k == \"kinematic_visual_geometry\" else _rec_to_dtype(v, dtype)\n"
            "                for k, v in x.items()}  # type: ignore\n",
        ],
        [
            "        self.processor.eval()\n\n        # Store embodiment-specific configurations",
            "        self.processor.eval()\n"
            "        geometry_ref = getattr(self.processor, \"kinematic_visual_geometry_spec\", None)\n"
            "        if geometry_ref != getattr(self.model.config, \"kinematic_visual_geometry_spec\", None):\n"
            "            raise ValueError(\"model/processor visual geometry manifest identity mismatch\")\n"
            "        if (geometry_ref is not None) != (self.model.action_head.kinematic_visual is not None):\n"
            "            raise ValueError(\"model/processor kinematic visual adapter mismatch\")\n"
            "\n"
            "        # Store embodiment-specific configurations",
        ],
        [
            "            unbatched_obs.append(unbatched_value)\n",
            "            if self.processor.geometry_provider is not None:\n"
            "                from benchmarks.b1k2026.kinematic_geometry_inputs import METADATA_KEY\n"
            "                if METADATA_KEY not in value or len(value[METADATA_KEY]) != batch_size:\n"
            "                    raise ValueError(\"geometry wrapper metadata missing or wrong batch size\")\n"
            "                unbatched_value[METADATA_KEY] = value[METADATA_KEY][i]\n"
            "            unbatched_obs.append(unbatched_value)\n",
        ],
        [
            "            embodiment=self.embodiment_tag,\n        )\n",
            "            embodiment=self.embodiment_tag,\n"
            "            metadata={\"r1pro_geometry\": observation[\"r1pro_geometry\"]}\n"
            "            if self.processor.geometry_provider is not None else {},\n"
            "        )\n",
        ],
    ],
}


def render(source_root):
    root = Path(source_root)
    files = {}
    for name in (LOADER, DATASET, IMAGE, PROCESSOR, EVAL, POLICY, SETUP):
        src = pinned(root, name)
        for old, new in COMMON_PATCHES.get(name, []):
            src = replace(src, old, new)
        files[name] = src

    # The model config is deliberately separate from the V0.1 spatial config.
    cfg = pinned(root, CONFIG)
    cfg = replace(cfg, "    # State augmentation parameters\n",
        "    # V0.3 observation-only visual geometry; None preserves native behavior.\n"
        "    kinematic_visual_config: dict | None = None\n"
        "    kinematic_visual_geometry_spec: dict | None = None\n\n"
        "    # State augmentation parameters\n")
    files[CONFIG] = cfg

    src = pinned(root, MODEL)
    src = replace(src,
        "        self.set_trainable_parameters(\n"
        "            config.tune_projector, config.tune_diffusion_model, config.tune_vlln\n"
        "        )\n",
        "        self.kinematic_visual = None\n"
        "        if config.kinematic_visual_config is not None:\n"
        "            from .kinematic_visual_encoding import KinematicVisualEncoding\n"
        "            self.kinematic_visual = KinematicVisualEncoding(\n"
        "                visual_dim=config.backbone_embedding_dim,\n"
        "                width=config.kinematic_visual_config[\"width\"],\n"
        "            )\n"
        "        self.set_trainable_parameters(\n"
        "            config.tune_projector, config.tune_diffusion_model, config.tune_vlln\n"
        "        )\n")
    src = replace(src,
        "        backbone_features = backbone_output[\"backbone_features\"]\n"
        "        backbone_features = self.vlln(backbone_features)\n"
        "        backbone_features = self.vl_self_attention(backbone_features)\n"
        "        backbone_output[\"backbone_features\"] = backbone_features\n"
        "        return backbone_output\n",
        "        backbone_features = backbone_output[\"backbone_features\"]\n"
        "        backbone_features = self.vlln(backbone_features)\n"
        "        backbone_features = self.vl_self_attention(backbone_features)\n"
        "        backbone_output[\"backbone_features\"] = backbone_features\n"
        "        return backbone_output\n"
        "\n"
        "    def _apply_kinematic_visual(self, backbone_output, action_input, dropout=None):\n"
        "        if self.kinematic_visual is None:\n"
        "            return backbone_output\n"
        "        key = \"kinematic_visual_geometry\"\n"
        "        if key not in action_input:\n"
        "            raise ValueError(\"enabled V0.3 visual adapter needs verified geometry\")\n"
        "        geometry = dict(action_input[key])\n"
        "        image_mask = backbone_output.image_mask.bool()\n"
        "        if (\"kinematic_visual_image_mask\" not in action_input or\n"
        "                not torch.equal(action_input[\"kinematic_visual_image_mask\"].bool(), image_mask)):\n"
        "            raise ValueError(\"packed visual geometry mask differs from native image tokens\")\n"
        "        body_valid = geometry[\"body_valid\"].bool()\n"
        "        if dropout is not None:\n"
        "            body_valid = body_valid & ~dropout.reshape(-1).bool()\n"
        "        backbone_output[\"backbone_features\"] = self.kinematic_visual(\n"
        "            backbone_output[\"backbone_features\"],\n"
        "            ray_origin=geometry[\"ray_origin\"],\n"
        "            ray_direction=geometry[\"ray_direction\"],\n"
        "            ray_valid=geometry[\"ray_valid\"],\n"
        "            image_mask=image_mask,\n"
        "            attention_mask=backbone_output.backbone_attention_mask.bool(),\n"
        "            body_valid=body_valid,\n"
        "            hand_pose=geometry[\"hand_pose\"],\n"
        "        )\n"
        "        return backbone_output\n")
    src = replace(src,
        "        # Dropout state features (training only): zero out dropped states.\n",
        "        do_dropout = None\n"
        "        # Dropout state features (training only): zero out dropped states.\n")
    src = replace(src,
        "        # Embed noised action trajectory.\n        actions = action_input.action\n",
        "        if self.kinematic_visual is not None:\n"
        "            backbone_output = self._apply_kinematic_visual(backbone_output, action_input, do_dropout)\n"
        "            vl_embeds = backbone_output.backbone_features\n"
        "        # Embed noised action trajectory.\n"
        "        actions = action_input.action\n")
    src = replace(src,
        "        backbone_output = self.process_backbone_output(backbone_output)\n\n"
        "        # Get vision and language embeddings.\n"
        "        vl_embeds = backbone_output.backbone_features\n"
        "        embodiment_id = action_input.embodiment_id\n",
        "        backbone_output = self.process_backbone_output(backbone_output)\n"
        "        if self.kinematic_visual is not None:\n"
        "            backbone_output = self._apply_kinematic_visual(backbone_output, action_input)\n\n"
        "        # Get vision and language embeddings.\n"
        "        vl_embeds = backbone_output.backbone_features\n"
        "        embodiment_id = action_input.embodiment_id\n")
    src = replace(src,
        "        backbone_inputs = self.backbone.prepare_input(inputs)\n",
        "        inputs = dict(inputs)\n"
        "        visual_geometry = inputs.pop(\"kinematic_visual_geometry\", None)\n"
        "        visual_image_mask = inputs.pop(\"kinematic_visual_image_mask\", None)\n"
        "        backbone_inputs = self.backbone.prepare_input(inputs)\n")
    src = replace(src,
        "        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)\n",
        "        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)\n"
        "        if visual_geometry is not None:\n"
        "            if visual_image_mask is None:\n"
        "                raise ValueError(\"V0.3 visual geometry needs the exact packed image mask\")\n"
        "            action_inputs[\"kinematic_visual_geometry\"] = tree.map_structure(\n"
        "                lambda x: x.to(self.device), visual_geometry)\n"
        "            action_inputs[\"kinematic_visual_image_mask\"] = visual_image_mask.to(self.device)\n")
    files[MODEL] = src

    setup = pinned(root, SETUP)
    setup = replace(setup,
        "        logging.debug(f\"Model Config: {model.config}\")\n",
        "        if self.model_config.kinematic_visual_geometry_spec is not None:\n"
        "            from benchmarks.b1k2026.kinematic_visual_overlay import (\n"
        "                attach_fresh_visual_adapter, visual_model_spec)\n"
        "            from benchmarks.b1k2026.kinematic_geometry_inputs import load_reference\n"
        "            reference = self.model_config.kinematic_visual_geometry_spec\n"
        "            provider = load_reference(reference)\n"
        "            expected = visual_model_spec(provider)\n"
        "            if model.action_head.kinematic_visual is None:\n"
        "                if skip_weight_loading:\n"
        "                    raise ValueError(\"V0.3 candidate requires the official base model\")\n"
        "                attach_fresh_visual_adapter(model, reference)\n"
        "            elif (model.config.kinematic_visual_geometry_spec != reference or\n"
        "                    model.config.kinematic_visual_config != expected):\n"
        "                raise ValueError(\"candidate checkpoint visual geometry schema changed\")\n"
        "        logging.debug(f\"Model Config: {model.config}\")\n")
    setup = replace(setup,
        "                state_dropout_prob=self.model_config.state_dropout_prob,\n"
        "                use_mean_std=self.model_config.use_mean_std,\n"
        "                **self.transformers_loading_kwargs,",
        "                state_dropout_prob=self.model_config.state_dropout_prob,\n"
        "                use_mean_std=self.model_config.use_mean_std,\n"
        "                kinematic_visual_geometry_spec=self.model_config.kinematic_visual_geometry_spec,\n"
        "                **self.transformers_loading_kwargs,")
    setup = replace(setup,
        "                state_dropout_prob=self.model_config.state_dropout_prob,\n"
        "                use_mean_std=self.model_config.use_mean_std,\n"
        "                transformers_loading_kwargs=self.transformers_loading_kwargs,",
        "                state_dropout_prob=self.model_config.state_dropout_prob,\n"
        "                use_mean_std=self.model_config.use_mean_std,\n"
        "                kinematic_visual_geometry_spec=self.model_config.kinematic_visual_geometry_spec,\n"
        "                transformers_loading_kwargs=self.transformers_loading_kwargs,")
    files[SETUP] = setup

    proc = pinned(root, PROCESSOR)
    proc = replace(proc,
        "    return Qwen3VLProcessor.from_pretrained(model_name, **transformers_loading_kwargs)\n",
        "    from benchmarks.b1k2026.offline_processor import local_processor_source\n"
        "    source, loading = local_processor_source(model_name, transformers_loading_kwargs)\n"
        "    return Qwen3VLProcessor.from_pretrained(source, **loading)\n")
    proc = replace(proc,
        "        keys = list(set().union(*(elem.keys() for elem in features)))\n",
        "        keys = list(set().union(*(elem.keys() for elem in features)) - {\"kinematic_visual_sample\"})\n")
    proc = replace(proc,
        "        return BatchFeature(data={\"inputs\": batch})\n",
        "        geometry_samples = [elem.get(\"kinematic_visual_sample\") for elem in features]\n"
        "        geometry_provider = getattr(self, \"geometry_provider\", None)\n"
        "        if geometry_provider is not None:\n"
        "            from benchmarks.b1k2026.kinematic_visual_overlay import pack_visual_samples\n"
        "            from benchmarks.b1k2026.kinematic_geometry_inputs import qwen_parameters, batch_evidence\n"
        "            if any(sample is None for sample in geometry_samples):\n"
        "                raise ValueError(\"V0.3 collator requires every real geometry sample\")\n"
        "            params = getattr(self, \"_kinematic_qwen_parameters\", None)\n"
        "            if params is None:\n"
        "                params = qwen_parameters(self.processor, geometry_provider)\n"
        "                self._kinematic_qwen_parameters = params\n"
        "            order = geometry_samples[0][\"image_order\"]\n"
        "            if any(sample[\"image_order\"] != order for sample in geometry_samples):\n"
        "                raise ValueError(\"inconsistent actual image order\")\n"
        "            batch[\"kinematic_visual_geometry\"] = pack_visual_samples(\n"
        "                geometry_samples, batch[\"image_grid_thw\"], batch[\"input_ids\"],\n"
        "                batch[\"attention_mask\"], params[\"image_token_id\"], params[\"merge_size\"], order, geometry_provider)\n"
        "            batch[\"kinematic_visual_image_mask\"] = batch[\"input_ids\"] == params[\"image_token_id\"]\n"
        "            batch_evidence({\n"
        "                \"kinematic_geometry\": batch[\"kinematic_visual_geometry\"],\n"
        "                \"image_grid_thw\": batch[\"image_grid_thw\"],\n"
        "                \"kinematic_image_mask\": batch[\"kinematic_visual_image_mask\"],\n"
        "            }, order, params[\"merge_size\"])\n"
        "        elif any(sample is not None for sample in geometry_samples):\n"
        "            raise ValueError(\"geometry samples supplied to disabled V0.3 collator\")\n"
        "        return BatchFeature(data={\"inputs\": batch})\n")
    proc = replace(proc,
        "        letter_box_transform: bool = False,\n    ):",
        "        letter_box_transform: bool = False,\n"
        "        kinematic_visual_geometry_spec: dict | None = None,\n    ):")
    proc = replace(proc,
        "        self.letter_box_transform = letter_box_transform\n",
        "        self.letter_box_transform = letter_box_transform\n"
        "        self.kinematic_visual_geometry_spec = kinematic_visual_geometry_spec\n"
        "        self.geometry_provider = None\n"
        "        if kinematic_visual_geometry_spec is not None:\n"
        "            from benchmarks.b1k2026.kinematic_geometry_inputs import load_reference\n"
        "            if not use_albumentations:\n"
        "                raise ValueError(\"verified V0.3 geometry requires pinned albumentations\")\n"
        "            self.geometry_provider = load_reference(kinematic_visual_geometry_spec)\n")
    proc = replace(proc,
        "        self.train()\n\n    @property\n    def collator",
        "        if self.geometry_provider is not None:\n"
        "            self._collator.geometry_provider = self.geometry_provider\n"
        "        self.train()\n\n    @property\n    def collator")
    proc = replace(proc,
        "        modality_config = self.modality_configs[embodiment_tag.value]\n"
        "        transformed_observation = {}\n",
        "        if self.geometry_provider is not None:\n"
        "            raise ValueError(\"V0.3 geometry must use B1KPolicyWrapper -> collator\")\n"
        "        modality_config = self.modality_configs[embodiment_tag.value]\n"
        "        transformed_observation = {}\n")
    proc = replace(proc,
        "        state_data = content.states\n\n        # Use StateActionProcessor",
        "        state_data = content.states\n"
        "        geometry_metadata = None\n"
        "        if self.geometry_provider is not None:\n"
        "            from benchmarks.b1k2026.kinematic_geometry_inputs import METADATA_KEY, assert_raw_state_groups\n"
        "            if METADATA_KEY not in content.metadata:\n"
        "                raise ValueError(\"missing raw V0.3 geometry metadata\")\n"
        "            geometry_metadata = content.metadata[METADATA_KEY]\n"
        "            assert_raw_state_groups(state_data, geometry_metadata)\n"
        "        # Use StateActionProcessor")
    proc = replace(proc,
        "        if exclude_state or (\n"
        "            self.state_dropout_prob > 0\n"
        "            and random.random() < self.state_dropout_prob\n"
        "            and self.training\n"
        "        ):\n",
        "        drop_state = exclude_state or (\n"
        "            self.state_dropout_prob > 0\n"
        "            and random.random() < self.state_dropout_prob\n"
        "            and self.training\n"
        "        )\n"
        "        if drop_state:\n")
    proc = replace(proc,
        "            image_transform=image_transform,\n"
        "            language=language,\n"
        "        )\n\n        transformed_inputs = {",
        "            image_transform=image_transform,\n"
        "            language=language,\n"
        "            geometry_metadata=geometry_metadata,\n"
        "            body_valid=not drop_state,\n"
        "        )\n\n        transformed_inputs = {")
    proc = replace(proc,
        "        language: str,\n    ):\n        temporal_stacked_images = {}\n",
        "        language: str,\n"
        "        geometry_metadata=None,\n"
        "        body_valid=True,\n"
        "    ):\n"
        "        temporal_stacked_images = {}\n"
        "        traces = {}\n")
    proc = replace(proc,
        "                transformed_images, replay = apply_with_replay(\n"
        "                    image_transform, view_images, view_masks, replay\n"
        "                )\n",
        "                if geometry_metadata is not None:\n"
        "                    if len(view_images) != 1:\n"
        "                        raise ValueError(\"V0.3 accepts one actual frame per view\")\n"
        "                    frame_traces = []\n"
        "                    previous = geometry_metadata.get(\"previous\")\n"
        "                    transformed_images, replay = apply_with_replay(\n"
        "                        image_transform, view_images, view_masks, replay,\n"
        "                        geometry_traces=frame_traces,\n"
        "                        previous_geometry=None if previous is None else [previous[view]])\n"
        "                    if len(frame_traces) != 1:\n"
        "                        raise ValueError(\"incomplete native pixel trace\")\n"
        "                    traces[view] = frame_traces[0]\n"
        "                else:\n"
        "                    transformed_images, replay = apply_with_replay(\n"
        "                        image_transform, view_images, view_masks, replay\n"
        "                    )\n")
    proc = replace(proc,
        "        vlm_inputs = self._apply_vlm_processing(stacked_images, language)\n"
        "        return vlm_inputs\n",
        "        vlm_inputs = self._apply_vlm_processing(stacked_images, language)\n"
        "        if geometry_metadata is not None:\n"
        "            sample = self.geometry_provider.sample(geometry_metadata, traces, body_valid)\n"
        "            sample[\"image_order\"] = list(image_keys)\n"
        "            vlm_inputs[\"kinematic_visual_sample\"] = sample\n"
        "        return vlm_inputs\n")
    proc = replace(proc,
        "                \"state_dropout_prob\": self.state_dropout_prob,\n",
        "                \"state_dropout_prob\": self.state_dropout_prob,\n"
        "                \"kinematic_visual_geometry_spec\": self.kinematic_visual_geometry_spec,\n")
    proc = replace(proc,
        "                \"max_action_dim\",\n"
        "            ]\n"
        "            for key in override_keys:",
        "                \"max_action_dim\",\n"
        "                \"kinematic_visual_geometry_spec\",\n"
        "            ]\n"
        "            for key in override_keys:")
    files[PROCESSOR] = proc

    core = Path(__file__).with_name("kinematic_visual_encoding.py").read_text()
    files[CORE] = core
    for name, source in files.items():
        ast.parse(source, filename=name)
    return files


def materialize(source_root, output):
    """Copy a source package and render only the V0.3 files into a new tree."""
    root, dst = Path(source_root).resolve(), Path(output).resolve()
    if dst.exists() or root == dst or root in dst.parents:
        raise ValueError("V0.3 overlay destination must be new and isolated")
    files = render(root)
    dst.mkdir(parents=True)
    for name in ("gr00t", "examples/b1k"):
        shutil.copytree(root / name, dst / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, source in files.items():
        target = dst / name
        if target.is_symlink():
            raise ValueError("refuse V0.3 overlay symlink")
        target.write_text(source)
    marker = {
        name: hashlib.sha256((dst / name).read_bytes()).hexdigest()
        for name in files
    }
    (dst / "kinematic_visual_overlay.json").write_text(
        json.dumps(marker, sort_keys=True, indent=2)
    )
    return marker


def verify_materialized(source_root, output):
    root, dst = Path(source_root).resolve(), Path(output).resolve(strict=True)
    if root == dst or root in dst.parents:
        raise ValueError("V0.3 overlay must be isolated")
    expected = {
        name: hashlib.sha256(source.encode()).hexdigest()
        for name, source in render(root).items()
    }
    actual = json.loads((dst / "kinematic_visual_overlay.json").read_text())
    if actual != expected:
        raise ValueError("V0.3 overlay marker mismatch")
    for name, digest in expected.items():
        path = dst / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("V0.3 overlay file missing or symlinked: " + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("V0.3 overlay source changed: " + name)
    return dst


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(materialize(args.source_root, args.output), indent=2))
