"""Thin runtime adapter around the pinned HuggingFace LeRobot ACT policy."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from benchmarks.b1k2026.act import CHUNK_SIZE, N_ACTION_STEPS
from benchmarks.b1k2026.data.act_view import (
    CAMERA_MAP,
    STATE_COMPONENTS,
)

POLICY_ACTION = "action"
OBS_STATE = "observation.state"
OBS_IMAGES = (
    "observation.images.head",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
)
EVALUATOR_CAMERAS = {
    "head": "robot_r1::robot_r1:zed_link:Camera:0::rgb",
    "left_wrist": "robot_r1::robot_r1:left_realsense_link:Camera:0::rgb",
    "right_wrist": "robot_r1::robot_r1:right_realsense_link:Camera:0::rgb",
}
EVALUATOR_PROPRIO = "robot_r1::proprio"
ACTION_CHUNK_REQUEST_KEY = "__action_chunk_size__"
IMAGE_SHAPES = {
    "head": (224, 224),
    "left_wrist": (224, 224),
    "right_wrist": (224, 224),
}
EVALUATOR_IMAGE_SHAPES = {
    "head": (224, 224),
    "left_wrist": (224, 224),
    "right_wrist": (224, 224),
}
IMAGE_CONTRACT = "official_lerobot_resize224_chw_float01"
EVALUATOR_IMAGE_CONTRACT = "b1k2026_wire_rgb224_rgba_to_chw_float01"


def select_proprio(values: Any) -> Any:
    """Select the verified 25D state without changing units or values."""

    import torch

    tensor = values if isinstance(values, torch.Tensor) else torch.as_tensor(values)
    if tuple(tensor.shape[-1:]) != (61,):
        raise ValueError(f"B1K-2026 proprio must end in 61 values, got {tuple(tensor.shape)}")
    indices = [index for _, start, end in STATE_COMPONENTS for index in range(start, end)]
    return tensor[..., indices].to(dtype=torch.float32)


def evaluator_observation(obs: dict[str, Any]) -> dict[str, Any]:
    """Convert one evaluator observation to the unbatched ACT dataset schema.

    The evaluator wire format may include a leading environment batch axis.
    LeRobot's official preprocessor owns adding the policy batch axis, so this
    adapter removes the wire axis and never inserts another one.
    """

    import torch

    if EVALUATOR_PROPRIO not in obs:
        raise ValueError(f"missing evaluator proprio key: {EVALUATOR_PROPRIO}")
    state = select_proprio(obs[EVALUATOR_PROPRIO])
    if state.ndim == 2 and state.shape[0] == 1:
        state = state[0]
    if state.ndim != 1:
        raise ValueError(f"ACT requires one 25D state vector, got {tuple(state.shape)}")
    result = {OBS_STATE: state}
    for camera, evaluator_key in EVALUATOR_CAMERAS.items():
        if evaluator_key not in obs:
            raise ValueError(f"missing evaluator camera key: {evaluator_key}")
        image = obs[evaluator_key]
        tensor = image if isinstance(image, torch.Tensor) else torch.as_tensor(image)
        if tensor.ndim == 4 and tensor.shape[0] == 1:
            tensor = tensor[0]
        if tensor.ndim != 3:
            raise ValueError(f"{evaluator_key} must be one HWC or CHW image, got {tuple(tensor.shape)}")
        if tensor.shape[-1] in (1, 3, 4):
            tensor = tensor[..., :3].permute(2, 0, 1)
        elif tensor.shape[0] not in (1, 3, 4):
            raise ValueError(f"cannot identify camera channels: {tuple(tensor.shape)}")
        tensor = tensor[:3]
        scale_bytes = tensor.dtype == torch.uint8
        tensor = tensor.to(dtype=torch.float32)
        if scale_bytes or (tensor.numel() and float(tensor.max()) > 1.0):
            tensor = tensor / 255.0
        expected_shape = EVALUATOR_IMAGE_SHAPES[camera]
        if tuple(tensor.shape[-2:]) != expected_shape:
            raise ValueError(
                f"{evaluator_key} must be the verified B1K-2026 wire size "
                f"{expected_shape[0]}x{expected_shape[1]}, "
                f"got {tuple(tensor.shape[-2:])}"
            )
        result[f"observation.images.{camera}"] = tensor.contiguous()
    return result


class OfficialACTRuntime:
    """Load and execute only the official ACT policy and processors."""

    def __init__(self, policy: Any, preprocessor: Any, postprocessor: Any, *, checkpoint: Path, device: str):
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.checkpoint = checkpoint
        self.device = device

    @classmethod
    def load(cls, checkpoint: str | Path, *, device: str = "cpu") -> "OfficialACTRuntime":
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        checkpoint = Path(checkpoint).resolve(strict=True)
        policy = ACTPolicy.from_pretrained(checkpoint, strict=True)
        policy.to(device)
        policy.eval()
        if (policy.config.chunk_size, policy.config.n_action_steps) != (CHUNK_SIZE, N_ACTION_STEPS):
            raise ValueError(
                f"ACT checkpoint must use chunk_size={CHUNK_SIZE}, "
                f"n_action_steps={N_ACTION_STEPS}"
            )
        if policy.config.temporal_ensemble_coeff is not None:
            raise ValueError("ACT comparison requires temporal ensemble disabled")
        preprocessor, postprocessor = make_pre_post_processors(
            policy.config,
            pretrained_path=str(checkpoint),
        )
        return cls(policy, preprocessor, postprocessor, checkpoint=checkpoint, device=device)

    def predict_chunk(self, obs: dict[str, Any]) -> Any:
        """Run official preprocess -> predict_action_chunk -> postprocess."""

        import torch

        prepared = evaluator_observation(obs)
        # The official pipeline starts with AddBatchDimensionObservationStep.
        # Passing an already batched frame would produce a (1, 1, ...) batch.
        batch = self.preprocessor(prepared)
        with torch.inference_mode():
            normalized = self.policy.predict_action_chunk(batch)
            if not isinstance(normalized, torch.Tensor) or normalized.ndim != 3:
                raise ValueError(f"official ACT chunk must be (B,T,A), got {type(normalized).__name__}")
            actions = self.postprocessor(normalized)
            if not isinstance(actions, torch.Tensor):
                raise ValueError("official ACT postprocessor did not return a tensor")
        expected = (CHUNK_SIZE, 23)
        if tuple(actions.shape[-2:]) != expected:
            raise ValueError(f"ACT postprocessor returned {tuple(actions.shape)}, expected ending in {expected}")
        if actions.ndim != 3 or actions.shape[0] != 1:
            raise ValueError(f"official ACT postprocessor must return (1,{CHUNK_SIZE},23), got {tuple(actions.shape)}")
        if not torch.isfinite(actions).all():
            raise ValueError("ACT produced non-finite actions")
        return actions.detach().to(device="cpu", dtype=torch.float32)

    def reset(self) -> None:
        self.policy.reset()

