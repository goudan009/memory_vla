"""Extended pinned native overlay for the V0.1 real geometry data path.

The original action-head renderer is reused unchanged. All new files are
rendered from exact upstream git blobs into an independent source directory.
Never apply these patches to a running or canonical native checkout.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

from .kinematic_spatial_overlay import render as render_model, replace

PINS = {
  "gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py": "2620df6bbd65057edd5725da1ceaeef3fea6223e",
  "gr00t/model/gr00t_n1d7/image_augmentations.py": "be73215a9f4df2fdf5ee701f35f67cab8f93996f",
  "gr00t/data/dataset/lerobot_episode_loader.py": "16dec6e245e50bab0bfb35d84cc7c0f676c1c9fd",
  "gr00t/data/dataset/sharded_single_step_dataset.py": "61ed81e4faf1d6178db92362801c060b44b70ca7",
  "gr00t/eval/eval_b1k_wrapper.py": "f9167c74e2f3dca325d60005abb78bf63f56e351",
  "gr00t/policy/gr00t_policy.py": "0abb10e30599763731624ea68fb04a6bae6abaea",
  "gr00t/model/gr00t_n1d7/setup.py": "2fe33a9e93516f3fe78279452d282d63afe45eeb",
  "gr00t/model/modules/qwen3_backbone.py": "658ea88f0d3cfb07a78aa67f6eba50994936ce58"
}

PATCHES = {
  "gr00t/data/dataset/lerobot_episode_loader.py": [
    [
      "        return sorted(c for c in cols if isinstance(c, str))",
      "        from benchmarks.b1k2026.kinematic_geometry_inputs import dataset_geometry_enabled, RAW_COLUMNS\n        if dataset_geometry_enabled():\n            cols.update(RAW_COLUMNS)\n        return sorted(c for c in cols if isinstance(c, str))"
    ],
    [
      "        loaded_df = pd.DataFrame()\n",
      "        loaded_df = pd.DataFrame()\n        from benchmarks.b1k2026.kinematic_geometry_inputs import dataset_geometry_enabled, RAW_COLUMNS\n        if dataset_geometry_enabled():\n            for column in RAW_COLUMNS:\n                if column not in original_df:\n                    raise ValueError(\"missing real geometry column: \" + column)\n                loaded_df[column] = original_df[column].reset_index(drop=True)\n"
    ]
  ],
  "gr00t/data/dataset/sharded_single_step_dataset.py": [
    [
      "    return vla_step_data\n",
      "    from benchmarks.b1k2026.kinematic_geometry_inputs import dataset_geometry_enabled, training_metadata, METADATA_KEY\n    if dataset_geometry_enabled():\n        vla_step_data.metadata[METADATA_KEY] = training_metadata(episode_data.iloc[step_index])\n    return vla_step_data\n"
    ]
  ],
  "gr00t/model/gr00t_n1d7/image_augmentations.py": [
    [
      "def apply_with_replay(transform, images, masks=None, replay=None):",
      "def apply_with_replay(transform, images, masks=None, replay=None, *,\n                      geometry_traces=None, previous_geometry=None):"
    ],
    [
      "    transformed_tensors = []\n    current_replay = replay\n",
      "    transformed_tensors = []\n    current_replay = replay\n    if geometry_traces is not None:\n        import sys\n        from benchmarks.b1k2026 import kinematic_pixel_trace\n        kinematic_pixel_trace.install(sys.modules[__name__])\n        kinematic_pixel_trace.validate_pipeline(transform, sys.modules[__name__])\n        if previous_geometry is not None and len(previous_geometry) != len(images):\n            raise ValueError(\"wrapper geometry does not match camera frames\")\n"
    ],
    [
      "        if has_replay:\n            if current_replay is None:\n                # First image - create replay data\n                augmented_image = transform(image=img_array)\n                current_replay = augmented_image[\"replay\"]\n            else:\n                # Subsequent images - use replay for consistent transforms\n                with warnings.catch_warnings():\n                    warnings.filterwarnings(\"ignore\", category=UserWarning)\n                    augmented_image = transform.replay(\n                        image=img_array, saved_augmentations=current_replay\n                    )\n        else:\n            # Regular Compose transform - no replay functionality\n            augmented_image = transform(image=img_array)\n\n        img_array = augmented_image[\"image\"]\n",
      "        if geometry_traces is not None:\n            trace, trace_token = kinematic_pixel_trace.start_frame(\n                img_array.shape[:2], None if previous_geometry is None else previous_geometry[idx])\n        try:\n            if has_replay:\n                if current_replay is None:\n                    # First image - create replay data\n                    augmented_image = transform(image=img_array)\n                    current_replay = augmented_image[\"replay\"]\n                else:\n                    # Subsequent images - use replay for consistent transforms\n                    with warnings.catch_warnings():\n                        warnings.filterwarnings(\"ignore\", category=UserWarning)\n                        augmented_image = transform.replay(\n                            image=img_array, saved_augmentations=current_replay\n                        )\n            else:\n                # Regular Compose transform - no replay functionality\n                augmented_image = transform(image=img_array)\n\n        finally:\n            if geometry_traces is not None:\n                kinematic_pixel_trace.end_frame(trace_token)\n        img_array = augmented_image[\"image\"]\n        if geometry_traces is not None:\n            geometry_traces.append(trace.finish(img_array.shape[:2]))\n"
    ]
  ],
  "gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py": [
    [
      "        keys = list(set().union(*(elem.keys() for elem in features)))\n",
      "        keys = list(set().union(*(elem.keys() for elem in features)) - {\"kinematic_sample\"})\n"
    ],
    [
      "        return BatchFeature(data={\"inputs\": batch})\n",
      "        geometry_samples = [elem.get(\"kinematic_sample\") for elem in features]\n        geometry_provider = getattr(self, \"geometry_provider\", None)\n        if geometry_provider is not None:\n            from benchmarks.b1k2026.kinematic_geometry_inputs import qwen_parameters, pack_samples, batch_evidence\n            if any(sample is None for sample in geometry_samples):\n                raise ValueError(\"geometry-enabled collator requires every real sample\")\n            params = getattr(self, \"_kinematic_qwen_parameters\", None)\n            if params is None:\n                params = qwen_parameters(self.processor, geometry_provider)\n                self._kinematic_qwen_parameters = params\n            order = geometry_samples[0][\"image_order\"]\n            if any(sample[\"image_order\"] != order for sample in geometry_samples):\n                raise ValueError(\"inconsistent actual image order\")\n            batch[\"kinematic_geometry\"] = pack_samples(\n                geometry_samples, batch[\"image_grid_thw\"], batch[\"input_ids\"],\n                batch[\"attention_mask\"], params[\"image_token_id\"], params[\"merge_size\"], order)\n            batch[\"kinematic_image_mask\"] = batch[\"input_ids\"] == params[\"image_token_id\"]\n            batch_evidence(batch, order, params[\"merge_size\"])\n        elif any(sample is not None for sample in geometry_samples):\n            raise ValueError(\"geometry samples supplied to disabled collator\")\n        return BatchFeature(data={\"inputs\": batch})\n"
    ],
    [
      "        letter_box_transform: bool = False,\n    ):",
      "        letter_box_transform: bool = False,\n        kinematic_geometry_spec: dict | None = None,\n    ):"
    ],
    [
      "        self.letter_box_transform = letter_box_transform\n",
      "        self.letter_box_transform = letter_box_transform\n        self.kinematic_geometry_spec = kinematic_geometry_spec\n        self.geometry_provider = None\n        if kinematic_geometry_spec is not None:\n            from benchmarks.b1k2026.kinematic_geometry_inputs import load_reference\n            if not use_albumentations:\n                raise ValueError(\"verified geometry requires pinned albumentations pipeline\")\n            self.geometry_provider = load_reference(kinematic_geometry_spec)\n"
    ],
    [
      "        self.train()\n\n    @property\n    def collator",
      "        if self.geometry_provider is not None:\n            self._collator.geometry_provider = self.geometry_provider\n        self.train()\n\n    @property\n    def collator"
    ],
    [
      "        modality_config = self.modality_configs[embodiment_tag.value]\n        transformed_observation = {}\n",
      "        if self.geometry_provider is not None:\n            raise ValueError(\"geometry-enabled observations must use B1KPolicyWrapper -> VLAStepData -> collator\")\n        modality_config = self.modality_configs[embodiment_tag.value]\n        transformed_observation = {}\n"
    ],
    [
      "        state_data = content.states\n\n        # Use StateActionProcessor",
      "        state_data = content.states\n        geometry_metadata = None\n        if self.geometry_provider is not None:\n            from benchmarks.b1k2026.kinematic_geometry_inputs import METADATA_KEY, assert_raw_state_groups\n            if METADATA_KEY not in content.metadata:\n                raise ValueError(\"missing real raw joint/camera metadata before normalization\")\n            geometry_metadata = content.metadata[METADATA_KEY]\n            assert_raw_state_groups(state_data, geometry_metadata)\n        # Use StateActionProcessor"
    ],
    [
      "        if exclude_state or (\n            self.state_dropout_prob > 0\n            and random.random() < self.state_dropout_prob\n            and self.training\n        ):\n",
      "        drop_state = exclude_state or (\n            self.state_dropout_prob > 0\n            and random.random() < self.state_dropout_prob\n            and self.training\n        )\n        if drop_state:\n"
    ],
    [
      "            image_transform=image_transform,\n            language=language,\n        )\n\n        transformed_inputs = {",
      "            image_transform=image_transform,\n            language=language,\n            geometry_metadata=geometry_metadata,\n            body_valid=not drop_state,\n        )\n\n        transformed_inputs = {"
    ],
    [
      "        language: str,\n    ):\n        temporal_stacked_images = {}\n",
      "        language: str,\n        geometry_metadata=None,\n        body_valid=True,\n    ):\n        temporal_stacked_images = {}\n        traces = {}\n"
    ],
    [
      "                transformed_images, replay = apply_with_replay(\n                    image_transform, view_images, view_masks, replay\n                )\n",
      "                if geometry_metadata is not None:\n                    if len(view_images) != 1:\n                        raise ValueError(\"geometry adapter only accepts one actual frame per view\")\n                    frame_traces = []\n                    previous = geometry_metadata.get(\"previous\")\n                    transformed_images, replay = apply_with_replay(\n                        image_transform, view_images, view_masks, replay,\n                        geometry_traces=frame_traces,\n                        previous_geometry=None if previous is None else [previous[view]])\n                    if len(frame_traces) != 1:\n                        raise ValueError(\"incomplete native pixel trace\")\n                    traces[view] = frame_traces[0]\n                else:\n                    transformed_images, replay = apply_with_replay(\n                        image_transform, view_images, view_masks, replay\n                    )\n"
    ],
    [
      "        vlm_inputs = self._apply_vlm_processing(stacked_images, language)\n        return vlm_inputs\n",
      "        vlm_inputs = self._apply_vlm_processing(stacked_images, language)\n        if geometry_metadata is not None:\n            sample = self.geometry_provider.sample(geometry_metadata, traces, body_valid)\n            sample[\"image_order\"] = list(image_keys)\n            vlm_inputs[\"kinematic_sample\"] = sample\n        return vlm_inputs\n"
    ],
    [
      "                \"state_dropout_prob\": self.state_dropout_prob,\n",
      "                \"state_dropout_prob\": self.state_dropout_prob,\n                \"kinematic_geometry_spec\": self.kinematic_geometry_spec,\n"
    ],
    [
      "                \"max_action_dim\",\n            ]\n            for key in override_keys:",
      "                \"max_action_dim\",\n                \"kinematic_geometry_spec\",\n            ]\n            for key in override_keys:"
    ]
  ],
  "gr00t/eval/eval_b1k_wrapper.py": [
    [
      "        batch_size = prop_state.shape[0]\n        # Process camera images from robot config\n",
      "        batch_size = prop_state.shape[0]\n        geometry_enabled = getattr(getattr(self.policy, \"processor\", None), \"geometry_provider\", None) is not None\n        original_hw = {}\n        if geometry_enabled and prop_state.shape != (batch_size, 1, 61):\n            raise ValueError(\"geometry requires raw B1K [B,1,61] proprio\")\n        # Process camera images from robot config\n"
    ],
    [
      "            camera_obs = resize_with_pad(camera_obs, *self.obs_size)\n",
      "            if geometry_enabled:\n                original_hw[camera_key] = tuple(camera_obs.shape[-3:-1])\n            camera_obs = resize_with_pad(camera_obs, *self.obs_size)\n"
    ],
    [
      "        return processed_input, batch_size\n",
      "        if geometry_enabled:\n            from benchmarks.b1k2026.kinematic_geometry_inputs import inference_metadata, METADATA_KEY\n            if any(v.shape[:2] != (batch_size, 1) for v in video.values()):\n                raise ValueError(\"actual camera frame batch/time mismatch\")\n            processed_input[METADATA_KEY] = [\n                inference_metadata(prop_state[i,0], original_hw, self.obs_size)\n                for i in range(batch_size)]\n            processed_input[\"language\"][\"annotation.human.task_description\"] = [[self.text_prompt] for _ in range(batch_size)]\n        return processed_input, batch_size\n"
    ],
    [
      "            sub_batch = {k: v[indices_needing_inference] for k, v in input_batch.items()}\n",
      "            if \"r1pro_geometry\" in input_batch:\n                from benchmarks.b1k2026.kinematic_geometry_inputs import select_observations\n                sub_batch = select_observations(input_batch, indices_needing_inference)\n            else:\n                sub_batch = {k: v[indices_needing_inference] for k, v in input_batch.items()}\n"
    ],
    [
      "            sub_batch = {k: v[indices_needing_replan] for k, v in input_batch.items()}\n",
      "            if \"r1pro_geometry\" in input_batch:\n                from benchmarks.b1k2026.kinematic_geometry_inputs import select_observations\n                sub_batch = select_observations(input_batch, indices_needing_replan)\n            else:\n                sub_batch = {k: v[indices_needing_replan] for k, v in input_batch.items()}\n"
    ]
  ],
  "gr00t/policy/gr00t_policy.py": [
    [
      "        return {k: _rec_to_dtype(v, dtype) for k, v in x.items()}  # type: ignore\n",
      "        return {k: v if k == \"kinematic_geometry\" else _rec_to_dtype(v, dtype)\n                for k, v in x.items()}  # type: ignore\n"
    ],
    [
      "        self.processor.eval()\n\n        # Store embodiment-specific configurations",
      "        self.processor.eval()\n        geometry_ref = getattr(self.processor, \"kinematic_geometry_spec\", None)\n        if geometry_ref != getattr(self.model.config, \"kinematic_geometry_spec\", None):\n            raise ValueError(\"model/processor geometry manifest identity mismatch\")\n        if (geometry_ref is not None) != (self.model.action_head.kinematic_spatial is not None):\n            raise ValueError(\"model/processor kinematic adapter mismatch\")\n\n        # Store embodiment-specific configurations"
    ],
    [
      "            unbatched_obs.append(unbatched_value)\n",
      "            if self.processor.geometry_provider is not None:\n                from benchmarks.b1k2026.kinematic_geometry_inputs import METADATA_KEY\n                if METADATA_KEY not in value or len(value[METADATA_KEY]) != batch_size:\n                    raise ValueError(\"geometry wrapper metadata missing or wrong batch size\")\n                unbatched_value[METADATA_KEY] = value[METADATA_KEY][i]\n            unbatched_obs.append(unbatched_value)\n"
    ],
    [
      "            embodiment=self.embodiment_tag,\n        )\n",
      "            embodiment=self.embodiment_tag,\n            metadata={\"r1pro_geometry\": observation[\"r1pro_geometry\"]}\n            if self.processor.geometry_provider is not None else {},\n        )\n"
    ]
  ],
  "gr00t/model/gr00t_n1d7/setup.py": [
    [
      "        logging.debug(f\"Model Config: {model.config}\")\n",
      "        if self.model_config.kinematic_geometry_spec is not None:\n            from benchmarks.b1k2026.kinematic_geometry_inputs import attach_fresh_adapter, load_reference\n            reference = self.model_config.kinematic_geometry_spec\n            if model.action_head.kinematic_spatial is None:\n                if skip_weight_loading:\n                    raise ValueError(\"kinematic candidate requires original pretrained model\")\n                attach_fresh_adapter(model, reference)\n            else:\n                provider = load_reference(reference)\n                if (model.config.kinematic_geometry_spec != reference or\n                        model.config.kinematic_spatial_config != provider.model_spec()):\n                    raise ValueError(\"candidate checkpoint geometry schema changed\")\n        logging.debug(f\"Model Config: {model.config}\")\n"
    ],
    [
      "                state_dropout_prob=self.model_config.state_dropout_prob,\n                use_mean_std=self.model_config.use_mean_std,\n                **self.transformers_loading_kwargs,",
      "                state_dropout_prob=self.model_config.state_dropout_prob,\n                use_mean_std=self.model_config.use_mean_std,\n                kinematic_geometry_spec=self.model_config.kinematic_geometry_spec,\n                **self.transformers_loading_kwargs,"
    ],
    [
      "                state_dropout_prob=self.model_config.state_dropout_prob,\n                use_mean_std=self.model_config.use_mean_std,\n                transformers_loading_kwargs=self.transformers_loading_kwargs,",
      "                state_dropout_prob=self.model_config.state_dropout_prob,\n                use_mean_std=self.model_config.use_mean_std,\n                kinematic_geometry_spec=self.model_config.kinematic_geometry_spec,\n                transformers_loading_kwargs=self.transformers_loading_kwargs,"
    ]
  ]
}

# Resolve the exact local HF snapshot before Transformers' tokenizer loader
# sees a hub repo ID. This prevents its optional model_info probe in offline
# mode without changing the native tokenizer or image processor.
PATCHES["gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py"].append((
    "    return Qwen3VLProcessor.from_pretrained(model_name, **transformers_loading_kwargs)\n",
    "    from benchmarks.b1k2026.offline_processor import local_processor_source\n"
    "    source, loading = local_processor_source(model_name, transformers_loading_kwargs)\n"
    "    return Qwen3VLProcessor.from_pretrained(source, **loading)\n",
))

CONFIG = "gr00t/configs/model/gr00t_n1d7.py"
MODEL = "gr00t/model/gr00t_n1d7/gr00t_n1d7.py"


def render(source_root):
    root = Path(source_root)
    files = render_model(root)
    for name, expected in PINS.items():
        data = (root / name).read_bytes()
        blob = hashlib.sha1(("blob %d\0" % len(data)).encode() + data).hexdigest()
        if blob != expected:
            raise ValueError("unverified native data path file: " + name)
        src = data.decode("utf-8")
        for old, new in PATCHES.get(name, []):
            src = replace(src, old, new)
        # qwen3_backbone is pinned but intentionally not rewritten: the native
        # actual image_mask is checked against the independently packed mask.
        if name in PATCHES:
            files[name] = src
    files[CONFIG] = replace(files[CONFIG], "    kinematic_spatial_config: dict | None = None\n",
        "    kinematic_spatial_config: dict | None = None\n"
        "    kinematic_geometry_spec: dict | None = None\n")
    src = files[MODEL]
    src = replace(src, "        geometry = dict(action_input['kinematic_geometry'])\n",
        "        geometry = dict(action_input['kinematic_geometry'])\n"
        "        if 'kinematic_image_mask' not in action_input or not torch.equal(\n"
        "                action_input['kinematic_image_mask'].bool(), backbone_output.image_mask.bool()):\n"
        "            raise ValueError('packed geometry image mask differs from native backbone image mask')\n")
    src = replace(src, "        backbone_inputs = self.backbone.prepare_input(inputs)\n",
        "        inputs = dict(inputs)\n"
        "        geometry = inputs.pop('kinematic_geometry', None)\n"
        "        geometry_image_mask = inputs.pop('kinematic_image_mask', None)\n"
        "        backbone_inputs = self.backbone.prepare_input(inputs)\n")
    src = replace(src,
        "        geometry = action_inputs.pop('kinematic_geometry', None)\n"
        "        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)\n"
        "        if geometry is not None:\n"
        "            # Keep calibrated physical geometry in its original float precision.\n"
        "            action_inputs['kinematic_geometry'] = tree.map_structure(\n"
        "                lambda x: x.to(self.device), geometry)\n",
        "        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)\n"
        "        if geometry is not None:\n"
        "            if geometry_image_mask is None:\n"
        "                raise ValueError('geometry needs the exact packed image mask')\n"
        "            action_inputs['kinematic_geometry'] = tree.map_structure(\n"
        "                lambda x: x.to(self.device), geometry)\n"
        "            action_inputs['kinematic_image_mask'] = geometry_image_mask.to(self.device)\n")
    files[MODEL] = src
    for name, source in files.items():
        ast.parse(source, filename=name)
    return files


def materialize(source_root, output):
    """Copy only source package and example config into a brand-new directory."""
    root, dst = Path(source_root).resolve(), Path(output).resolve()
    if dst.exists() or root == dst or root in dst.parents:
        raise ValueError("geometry overlay destination must be new and isolated")
    files = render(root)
    dst.mkdir(parents=True)
    shutil.copytree(root / "gr00t", dst / "gr00t",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(root / "examples" / "b1k", dst / "examples" / "b1k",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, src in files.items():
        target = dst / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise ValueError("refuse writing through symlink")
        target.write_text(src)
    marker = {name: hashlib.sha256((dst / name).read_bytes()).hexdigest() for name in files}
    (dst / "kinematic_geometry_overlay.json").write_text(json.dumps(marker, sort_keys=True, indent=2))
    return marker


def verify_materialized(source_root, output):
    root, dst = Path(source_root).resolve(), Path(output).resolve()
    if root == dst or root in dst.parents:
        raise ValueError("canonical checkout is not a geometry overlay")
    files = render(root)
    expected = {name: hashlib.sha256(src.encode()).hexdigest() for name, src in files.items()}
    marker = json.loads((dst / "kinematic_geometry_overlay.json").read_text())
    if marker != expected:
        raise ValueError("isolated geometry overlay manifest mismatch")
    for name, digest in expected.items():
        p = dst / name
        if not p.is_file() or p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("isolated geometry overlay modified: " + name)
    for name in PINS:
        if name not in files and (dst / name).read_bytes() != (root / name).read_bytes():
            raise ValueError("isolated pinned native file differs: " + name)
    return dst


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    print(json.dumps(materialize(args.source_root, args.output), indent=2))
