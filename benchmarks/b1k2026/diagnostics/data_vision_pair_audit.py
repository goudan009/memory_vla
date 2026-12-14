"""Read-only Task40 stage-pair data audit.

The audit deliberately separates observed robot state/action evidence from
object-goal labels.  It never treats end-effector motion, pixels, or a stage
name as an object pose label.  CPU-only state baselines and FK diagnostics are
included because they remain meaningful when such labels are absent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

from benchmarks.b1k2026.kinematic_geometry_inputs import CAMERA_KEYS, R1ProGeometry
from benchmarks.b1k2026.stages.registry import StageRegistry


HORIZONS = (8, 16)
MAX_ANCHORS_PER_STAGE = 4
MODEL_SEED = 42

STATE_GROUPS = {
    "base_qvel": (0, 3),
    "torso": (53, 57),
    "left_arm": (3, 10),
    "left_gripper": (24, 26),
    "right_arm": (28, 35),
    "right_gripper": (49, 51),
}
ACTION_GROUPS = {
    "base": (0, 3),
    "torso": (3, 7),
    "left_arm": (7, 14),
    "left_gripper": (14, 15),
    "right_arm": (15, 22),
    "right_gripper": (22, 23),
}
RAW_ACTION_STATE_INDICES = {
    "torso": (3, 7, 53, 57),
    "left_arm": (7, 14, 3, 10),
    "right_arm": (15, 22, 28, 35),
}
THRESHOLD_LEVELS = {
    "strict": {
        "base_qvel_rms": 0.05,
        "torso_rms_rad": 0.15,
        "arm_rms_rad": 0.10,
        "gripper_max_abs": 0.10,
    },
    "medium": {
        "base_qvel_rms": 0.08,
        "torso_rms_rad": 0.25,
        "arm_rms_rad": 0.15,
        "gripper_max_abs": 0.18,
    },
    "relaxed": {
        "base_qvel_rms": 0.12,
        "torso_rms_rad": 0.40,
        "arm_rms_rad": 0.25,
        "gripper_max_abs": 0.30,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path, remote_host: str) -> tuple[dict, bytes, str]:
    """Read the A100-only manifest without publishing credentials or a copy."""
    if path.is_file():
        raw = path.read_bytes()
        source = str(path)
    else:
        raw = subprocess.check_output(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                remote_host,
                "cat",
                str(path),
            ],
            stderr=subprocess.PIPE,
        )
        source = f"ssh://{remote_host}:{path}"
    return json.loads(raw), raw, source


def stage_ids(payload: dict) -> dict[str, str]:
    found = {}
    for stage in payload["stages"]:
        signature = stage["signature"]
        if isinstance(signature, str):
            signature = json.loads(signature)
        description = signature.get("skill_description")
        object_ids = signature.get("object_id") or []
        objects = {name for group in object_ids for name in group}
        if not any(name.startswith("popcorn_bag_") for name in objects):
            continue
        if description == ["move to"]:
            found["move_to_popcorn"] = stage["stage_id"]
        elif description == ["pick up from"]:
            found["pick_up_popcorn"] = stage["stage_id"]
    if set(found) != {"move_to_popcorn", "pick_up_popcorn"}:
        raise ValueError(f"expected exactly two popcorn stages, found {found}")
    return found


def load_episode_metadata(root: Path) -> dict[int, dict]:
    path = root / "meta/episodes/chunk-040/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    return {
        int(row["episode_index"]): row
        for row in rows
        if 8000 <= int(row["episode_index"]) < 8200
    }


def _flatten_list_column(table, name: str, width: int, dtype) -> np.ndarray:
    values = table[name].combine_chunks().flatten().to_numpy(zero_copy_only=False)
    if len(values) % width:
        raise ValueError(f"{name} does not contain fixed width {width}")
    return values.reshape(len(table), width).astype(dtype, copy=False)


def load_episode_arrays(root: Path, episode_ids: set[int]) -> dict[int, dict]:
    arrays = {}
    for path in sorted((root / "data/chunk-040").glob("*.parquet")):
        table = pq.read_table(
            path,
            columns=["episode_index", "frame_index", "observation.state", "action"],
        )
        episodes = table["episode_index"].combine_chunks().to_numpy()
        frames = table["frame_index"].combine_chunks().to_numpy()
        states = _flatten_list_column(table, "observation.state", 61, np.float32)
        actions = _flatten_list_column(table, "action", 23, np.float32)
        for episode_id in np.unique(episodes):
            episode_id = int(episode_id)
            if episode_id not in episode_ids:
                continue
            rows = np.flatnonzero(episodes == episode_id)
            if len(rows) and rows[-1] - rows[0] + 1 != len(rows):
                raise ValueError(f"episode {episode_id} is not contiguous in {path}")
            arrays[episode_id] = {
                "state": states[rows],
                "action": actions[rows],
                "frame_index": frames[rows],
                "parquet": str(path),
            }
    if set(arrays) != episode_ids:
        raise ValueError(f"missing episodes: {sorted(episode_ids - set(arrays))}")
    return arrays


def selected_state(raw: np.ndarray) -> np.ndarray:
    return np.concatenate([raw[..., a:b] for a, b in STATE_GROUPS.values()], axis=-1)


def normalize_state(raw: np.ndarray, statistics: dict) -> tuple[np.ndarray, float]:
    source = statistics["new_embodiment"]["state"]
    pieces = []
    for key, (a, b) in STATE_GROUPS.items():
        low = np.asarray(source[key]["q01"], dtype=np.float32)
        high = np.asarray(source[key]["q99"], dtype=np.float32)
        if low.shape != (b - a,) or high.shape != (b - a,):
            raise ValueError(f"state normalization shape mismatch: {key}")
        width = np.maximum(high - low, 1e-6)
        pieces.append((raw[..., a:b] - low) / width * 2.0 - 1.0)
    normalized = np.concatenate(pieces, axis=-1)
    outside = float(np.mean((normalized < -1.0) | (normalized > 1.0)))
    return np.clip(normalized, -1.0, 1.0), outside


def occurrence_map(registry: StageRegistry, episode_id: int) -> dict[str, dict]:
    return {item.stage_id: item.__dict__ for item in registry.episodes[episode_id]}


def gripper_window(actions: np.ndarray, move_start: int, pick_start: int, pick_end: int):
    """Find a conservative pre-close pick window from action commands.

    The command transition is not a contact sensor.  The returned interval ends
    before the active gripper command crosses 0.9 open fraction, which is a
    conservative proxy for excluding post-closure data.
    """
    stage = actions[pick_start:pick_end]
    if not len(stage):
        return None
    left = stage[:, ACTION_GROUPS["left_gripper"][0]]
    right = stage[:, ACTION_GROUPS["right_gripper"][0]]
    # The popcorn demonstrations use the right hand, but select from the
    # observed transition instead of hard-coding that fact.
    left_delta = abs(float(np.median(left[: min(10, len(left))]) - np.median(left)))
    right_delta = abs(float(np.median(right[: min(10, len(right))]) - np.median(right)))
    active = "right_gripper" if right_delta >= left_delta else "left_gripper"
    values = stage[:, ACTION_GROUPS[active][0]]

    def first_below(threshold):
        hits = np.flatnonzero(values < threshold)
        return int(hits[0]) if len(hits) else None

    start_09 = first_below(0.9)
    start_05 = first_below(0.5)
    conservative_end = pick_start + start_09 if start_09 is not None else None
    return {
        "active_gripper": active,
        "close_start_lt_0_9_offset": start_09,
        "half_close_lt_0_5_offset": start_05,
        "preclose_start": pick_start,
        "preclose_end_exclusive": conservative_end,
        "contact_verified": False,
        "boundary_source": "active gripper action command crossing, conservative proxy",
    }


def stage_samples(
    registry: StageRegistry,
    ids: dict[str, str],
    arrays: dict[int, dict],
    split_by_episode: dict[int, str],
) -> tuple[list[dict], dict[str, list[dict]]]:
    samples = []
    boundaries = {"move_to_popcorn": [], "pick_up_popcorn": []}
    for episode_id in sorted(arrays):
        episode = arrays[episode_id]
        by_stage = occurrence_map(registry, episode_id)
        move = by_stage.get(ids["move_to_popcorn"])
        pick = by_stage.get(ids["pick_up_popcorn"])
        move_start = move["start"] if move else None
        pick_start = pick["start"] if pick else None
        pick_end = pick["end"] if pick else None
        window = None
        if pick is not None:
            window = gripper_window(
                episode["action"], move_start or 0, pick_start, pick_end
            )
            boundaries["pick_up_popcorn"].append(
                dict(episode_id=episode_id, split=split_by_episode[episode_id], **window)
            )
        for name in ("move_to_popcorn", "pick_up_popcorn"):
            occurrence = by_stage.get(ids[name])
            if occurrence is None:
                continue
            start, end = occurrence["start"], occurrence["end"]
            if name == "move_to_popcorn":
                analysis_start, analysis_end = start, end
                boundaries["move_to_popcorn"].append(
                    {
                        "episode_id": episode_id,
                        "split": split_by_episode[episode_id],
                        "start": start,
                        "end": end,
                    }
                )
            else:
                if window is None or window["preclose_end_exclusive"] is None:
                    continue
                analysis_start, analysis_end = (
                    window["preclose_start"],
                    window["preclose_end_exclusive"],
                )
            last_anchor = analysis_end - HORIZONS[-1]
            if last_anchor < analysis_start:
                continue
            chosen = np.unique(
                np.linspace(
                    analysis_start,
                    last_anchor,
                    min(MAX_ANCHORS_PER_STAGE, last_anchor - analysis_start + 1),
                ).astype(int)
            )
            for anchor_rank, index in enumerate(chosen):
                samples.append(
                    {
                        "episode_id": episode_id,
                        "split": split_by_episode[episode_id],
                        "stage": name,
                        "anchor_rank": anchor_rank,
                        "index": int(index),
                        "local_frame": int(episode["frame_index"][index]),
                        "raw_state": episode["state"][index].copy(),
                        "future_actions": episode["action"][
                            index : index + HORIZONS[-1]
                        ].copy(),
                    }
                )
    return samples, boundaries


def quantile_summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {"count": 0}
    return {
        "count": int(values.shape[0]),
        "min": np.quantile(values, 0.0, axis=0).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q50": np.quantile(values, 0.50, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
        "max": np.quantile(values, 1.0, axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
    }


def state_distributions(samples: list[dict]) -> dict:
    output = {}
    for stage in ("move_to_popcorn", "pick_up_popcorn"):
        output[stage] = {}
        for split in ("train", "validation"):
            chosen = [row for row in samples if row["stage"] == stage and row["split"] == split]
            raw = np.stack([row["raw_state"] for row in chosen]) if chosen else np.empty((0, 61))
            output[stage][split] = {
                "samples": len(chosen),
                "episodes": len({row["episode_id"] for row in chosen}),
                "groups": {
                    key: quantile_summary(raw[:, a:b]) for key, (a, b) in STATE_GROUPS.items()
                },
            }
    return output


def physical_deltas(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    def rms(values):
        return float(np.sqrt(np.mean(np.square(values), dtype=np.float64)))

    return {
        "base_qvel_rms": rms(a[0:3] - b[0:3]),
        "torso_rms_rad": rms(a[53:57] - b[53:57]),
        "left_arm_rms_rad": rms(a[3:10] - b[3:10]),
        "right_arm_rms_rad": rms(a[28:35] - b[28:35]),
        "gripper_max_abs": float(
            max(np.max(np.abs(a[24:26] - b[24:26])), np.max(np.abs(a[49:51] - b[49:51])))
        ),
    }


def pair_audit(samples: list[dict], normalized_by_sample: list[np.ndarray]) -> dict:
    first_by_stage_episode = {}
    for sample, normalized in zip(samples, normalized_by_sample):
        key = (sample["stage"], sample["episode_id"])
        first_by_stage_episode.setdefault(key, (sample, normalized))
    output = {}
    for stage in ("move_to_popcorn", "pick_up_popcorn"):
        rows = [
            (episode, sample, normalized)
            for (name, episode), (sample, normalized) in first_by_stage_episode.items()
            if name == stage
        ]
        pairs = []
        for episode, sample, normalized in rows:
            candidates = [row for row in rows if row[0] != episode]
            if not candidates:
                continue
            other_episode, other_sample, other_normalized = min(
                candidates, key=lambda row: float(np.linalg.norm(normalized - row[2]))
            )
            deltas = physical_deltas(sample["raw_state"], other_sample["raw_state"])
            pairs.append(
                {
                    "episode_a": episode,
                    "episode_b": other_episode,
                    "split_a": sample["split"],
                    "split_b": other_sample["split"],
                    "same_split": sample["split"] == other_sample["split"],
                    "normalized_state_l2": float(np.linalg.norm(normalized - other_normalized)),
                    "physical_delta": deltas,
                }
            )
        sensitivity = {}
        for level, thresholds in THRESHOLD_LEVELS.items():
            passing = [
                pair
                for pair in pairs
                if pair["physical_delta"]["base_qvel_rms"] <= thresholds["base_qvel_rms"]
                and pair["physical_delta"]["torso_rms_rad"] <= thresholds["torso_rms_rad"]
                and pair["physical_delta"]["left_arm_rms_rad"] <= thresholds["arm_rms_rad"]
                and pair["physical_delta"]["right_arm_rms_rad"] <= thresholds["arm_rms_rad"]
                and pair["physical_delta"]["gripper_max_abs"] <= thresholds["gripper_max_abs"]
            ]
            sensitivity[level] = {
                "thresholds": thresholds,
                "episodes_with_pair": len(pairs),
                "passing_pairs": len(passing),
                "coverage": len(passing) / len(pairs) if pairs else 0.0,
            }
        output[stage] = {
            "base_pose_available": False,
            "base_qvel_used_as_proxy": True,
            "pairs": pairs,
            "threshold_sensitivity": sensitivity,
        }
    return output


def fk_position_orientation(geometry: R1ProGeometry, raw_state: np.ndarray, link: str):
    pose, _ = geometry.fk(raw_state)
    transform = pose[geometry.link_indices[link]]
    return transform[:3, 3].copy(), transform[:3, :3].copy()


def eef_series(
    geometry: R1ProGeometry, raw_state: np.ndarray, commands: np.ndarray
) -> dict[str, dict]:
    result = {}
    links = {
        "left": "left_gripper_link",
        "right": "right_gripper_link",
    }
    initial = {
        hand: fk_position_orientation(geometry, raw_state, link)
        for hand, link in links.items()
    }
    for hand, link in links.items():
        positions = []
        rotations = []
        for command in commands:
            state = raw_state.copy()
            for action_key, state_key in (
                ("torso", "torso"),
                ("left_arm", "left_arm"),
                ("right_arm", "right_arm"),
            ):
                aa, bb = ACTION_GROUPS[action_key]
                sa, sb = STATE_GROUPS[state_key]
                state[sa:sb] = command[aa:bb]
            position, rotation = fk_position_orientation(geometry, state, link)
            positions.append(position)
            rotations.append(rotation)
        result[hand] = {
            "initial_position": initial[hand][0],
            "initial_rotation": initial[hand][1],
            "positions": np.stack(positions),
            "rotations": np.stack(rotations),
        }
    return result


def rotation_angle(a: np.ndarray, b: np.ndarray) -> float:
    cos_value = np.clip((np.trace(a.T @ b) - 1.0) / 2.0, -1.0, 1.0)
    return float(math.degrees(math.acos(cos_value)))


def vector_angle_deg(a: np.ndarray, b: np.ndarray) -> float | None:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 0.01 or nb < 0.01:
        return None
    return float(
        math.degrees(
            math.acos(float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)))
        )
    )


def hold_commands(raw_state: np.ndarray, horizon: int) -> np.ndarray:
    command = np.zeros((horizon, 23), dtype=np.float32)
    command[:, ACTION_GROUPS["torso"][0] : ACTION_GROUPS["torso"][1]] = raw_state[53:57]
    command[:, ACTION_GROUPS["left_arm"][0] : ACTION_GROUPS["left_arm"][1]] = raw_state[3:10]
    command[:, ACTION_GROUPS["right_arm"][0] : ACTION_GROUPS["right_arm"][1]] = raw_state[28:35]
    command[:, ACTION_GROUPS["left_gripper"][0]] = float(np.mean(raw_state[24:26]))
    command[:, ACTION_GROUPS["right_gripper"][0]] = float(np.mean(raw_state[49:51]))
    return command


def action_group_errors(prediction: np.ndarray, target: np.ndarray) -> dict[str, dict]:
    output = {}
    for name, (a, b) in ACTION_GROUPS.items():
        delta = np.asarray(prediction[..., a:b], dtype=np.float64) - np.asarray(
            target[..., a:b], dtype=np.float64
        )
        output[name] = {
            "mae": float(np.mean(np.abs(delta))),
            "rmse": float(np.sqrt(np.mean(np.square(delta)))),
        }
    return output


def fk_errors(
    geometry: R1ProGeometry,
    samples: list[dict],
    predictions: list[np.ndarray],
) -> dict:
    sums = {
        hand: {
            horizon: {
                "position_l2": [],
                "orientation_deg": [],
                "direction_deg": [],
                "displacement_m_error": [],
            }
            for horizon in HORIZONS
        }
        for hand in ("left", "right")
    }
    expert_motion = {
        hand: {horizon: {"displacement_m": [], "orientation_change_deg": []} for horizon in HORIZONS}
        for hand in ("left", "right")
    }
    for sample, prediction in zip(samples, predictions):
        expert_actions = sample["future_actions"]
        expert = eef_series(geometry, sample["raw_state"], expert_actions)
        predicted = eef_series(geometry, sample["raw_state"], prediction)
        for hand in ("left", "right"):
            expert_hand = expert[hand]
            predicted_hand = predicted[hand]
            initial_position = expert_hand["initial_position"]
            initial_rotation = expert_hand["initial_rotation"]
            for horizon in HORIZONS:
                step = horizon - 1
                expert_position = expert_hand["positions"][step]
                predicted_position = predicted_hand["positions"][step]
                expert_displacement = expert_position - initial_position
                predicted_displacement = predicted_position - initial_position
                angle = vector_angle_deg(expert_displacement, predicted_displacement)
                values = sums[hand][horizon]
                values["position_l2"].append(
                    float(np.linalg.norm(predicted_position - expert_position))
                )
                values["orientation_deg"].append(
                    rotation_angle(
                        predicted_hand["rotations"][step], expert_hand["rotations"][step]
                    )
                )
                if angle is not None:
                    values["direction_deg"].append(angle)
                values["displacement_m_error"].append(
                    float(
                        abs(
                            np.linalg.norm(predicted_displacement)
                            - np.linalg.norm(expert_displacement)
                        )
                    )
                )
                expert_motion[hand][horizon]["displacement_m"].append(
                    float(np.linalg.norm(expert_displacement))
                )
                expert_motion[hand][horizon]["orientation_change_deg"].append(
                    rotation_angle(expert_hand["rotations"][step], initial_rotation)
                )
    metrics = {}
    for hand in ("left", "right"):
        metrics[hand] = {}
        for horizon in HORIZONS:
            values = sums[hand][horizon]
            metrics[hand][str(horizon)] = {
                key: {
                    "count": len(items),
                    "mean": float(np.mean(items)) if items else None,
                    "q50": float(np.quantile(items, 0.5)) if items else None,
                    "q95": float(np.quantile(items, 0.95)) if items else None,
                }
                for key, items in values.items()
            }
    expert = {}
    for hand in ("left", "right"):
        expert[hand] = {}
        for horizon in HORIZONS:
            expert[hand][str(horizon)] = {
                key: {
                    "count": len(items),
                    "mean": float(np.mean(items)) if items else None,
                    "q50": float(np.quantile(items, 0.5)) if items else None,
                    "q95": float(np.quantile(items, 0.95)) if items else None,
                }
                for key, items in expert_motion[hand][horizon].items()
            }
    return {"prediction_error": metrics, "expert_motion": expert}


def run_baselines(
    geometry: R1ProGeometry,
    samples: list[dict],
    normalized_by_sample: list[np.ndarray],
) -> dict:
    import torch

    torch.set_num_threads(1)
    output = {}
    for stage in ("move_to_popcorn", "pick_up_popcorn"):
        train_indices = [
            i for i, row in enumerate(samples) if row["split"] == "train" and row["stage"] == stage
        ]
        validation_indices = [
            i
            for i, row in enumerate(samples)
            if row["split"] == "validation" and row["stage"] == stage
        ]
        if not train_indices or not validation_indices:
            output[stage] = {"available": False}
            continue
        train_x = np.stack([normalized_by_sample[i] for i in train_indices]).astype(np.float32)
        validation_x = np.stack([normalized_by_sample[i] for i in validation_indices]).astype(
            np.float32
        )
        train_y = np.stack([samples[i]["future_actions"] for i in train_indices]).astype(
            np.float32
        )
        validation_y = np.stack(
            [samples[i]["future_actions"] for i in validation_indices]
        ).astype(np.float32)
        mean_target = train_y.mean(axis=0)
        scale_target = np.maximum(train_y.std(axis=0), 1e-3)
        train_y_norm = (train_y - mean_target) / scale_target
        validation_y_norm = (validation_y - mean_target) / scale_target

        predictions = {
            "hold_current_physical": np.stack(
                [
                    hold_commands(samples[i]["raw_state"], HORIZONS[-1])
                    for i in validation_indices
                ]
            ),
            "stage_mean_physical": np.repeat(
                mean_target[None], len(validation_indices), axis=0
            ),
        }
        knn = []
        for row_index in validation_indices:
            query = normalized_by_sample[row_index]
            nearest = min(
                train_indices,
                key=lambda i: (
                    float(np.linalg.norm(query - normalized_by_sample[i])),
                    samples[i]["episode_id"],
                ),
            )
            knn.append(samples[nearest]["future_actions"])
        predictions["cross_episode_knn"] = np.stack(knn)

        torch.manual_seed(MODEL_SEED)
        model = torch.nn.Sequential(
            torch.nn.Linear(train_x.shape[1], 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, HORIZONS[-1] * 23),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
        tx = torch.from_numpy(train_x)
        ty = torch.from_numpy(train_y_norm.reshape(len(train_y_norm), -1))
        model.train()
        for _ in range(300):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(tx), ty)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            predicted_norm = (
                model(torch.from_numpy(validation_x)).numpy().reshape(-1, HORIZONS[-1], 23)
            )
        predictions["state_mlp"] = (
            predicted_norm * scale_target[None] + mean_target[None]
        ).astype(np.float32)

        evaluation_samples = [samples[i] for i in validation_indices]
        model_metrics = {}
        for name, predicted in predictions.items():
            fk = fk_errors(geometry, evaluation_samples, list(predicted))
            model_metrics[name] = {
                "action_group_errors": action_group_errors(predicted, validation_y),
                "fk": fk,
            }
        output[stage] = {
            "available": True,
            "train_samples": len(train_indices),
            "train_episodes": len({samples[i]["episode_id"] for i in train_indices}),
            "validation_samples": len(validation_indices),
            "validation_episodes": len(
                {samples[i]["episode_id"] for i in validation_indices}
            ),
            "input": "normalized state-only 25D from actual processor statistics",
            "target": "raw absolute 23D physical action, 16 steps",
            "deployment_inputs_exclude_target_pose_and_stage_label": True,
            "metrics": model_metrics,
        }
    return output


def visual_index(
    samples: list[dict],
    pairs: dict,
    episode_metadata: dict[int, dict],
    dataset_root: Path,
) -> list[dict]:
    first = {}
    for sample in samples:
        first.setdefault((sample["stage"], sample["episode_id"]), sample)
    selected = {}
    for stage, payload in pairs.items():
        ordered = sorted(payload["pairs"], key=lambda row: row["normalized_state_l2"])
        for role, pair in (("nearest", ordered[0] if ordered else None), ("farthest", ordered[-1] if ordered else None)):
            if pair is None:
                continue
            for side in ("a", "b"):
                episode = pair[f"episode_{side}"]
                selected[(stage, episode, role)] = first[(stage, episode)]
    result = []
    for (stage, episode_id, role), sample in sorted(selected.items()):
        meta = episode_metadata[episode_id]
        cameras = {}
        for role_name, key in (
            ("head", "observation.rgb.zed_link_camera_0"),
            ("left_wrist", "observation.rgb.left_realsense_link_camera_0"),
            ("right_wrist", "observation.rgb.right_realsense_link_camera_0"),
        ):
            chunk = int(meta[f"videos/{key}/chunk_index"])
            file_index = int(meta[f"videos/{key}/file_index"])
            from_timestamp = float(meta[f"videos/{key}/from_timestamp"])
            path = (
                dataset_root
                / "videos"
                / key
                / f"chunk-{chunk:03d}"
                / f"file-{file_index:03d}.mp4"
            )
            cameras[role_name] = {
                "path": str(path),
                "exists": path.is_file(),
                "timestamp_s": from_timestamp + sample["local_frame"] / 30.0,
            }
        result.append(
            {
                "stage": stage,
                "pair_role": role,
                "episode_id": episode_id,
                "split": sample["split"],
                "local_frame": sample["local_frame"],
                "cameras": cameras,
            }
        )
    return result


def scan_raw_fields(raw_root: Path, audit: dict, registry_payload: dict) -> dict:
    field_counts = {}
    action_widths = []
    state_widths = []
    episode_lengths = []
    missing = []
    for row in audit["episode_checks"]:
        path = raw_root / f"episode_{int(row['raw_episode_id']):08d}.hdf5"
        if not path.is_file():
            missing.append(str(path))
            continue
        with h5py.File(path, "r") as stream:
            demo = stream["data"][row["hdf5_group"]]
            fields = sorted(demo.keys())
            for name in fields:
                field_counts[name] = field_counts.get(name, 0) + 1
            action_widths.append(int(demo["action"].shape[1]))
            state_widths.append(int(demo["state"].shape[1]))
            episode_lengths.append(int(demo["action"].shape[0]))
    annotation_keys = set()
    pose_like_keys = set()
    for episode in registry_payload["episodes"]:
        for occurrence in episode["occurrences"]:
            raw_annotation = occurrence["raw_annotation"]
            annotation_keys.update(raw_annotation.keys())
            for key in raw_annotation:
                if any(word in key.lower() for word in ("pose", "position", "target", "goal", "centroid")):
                    pose_like_keys.add(key)
    return {
        "raw_episode_files": len(audit["episode_checks"]),
        "missing_files": missing,
        "demo_fields": sorted(field_counts),
        "demo_field_episode_counts": field_counts,
        "action_width_values": sorted(set(action_widths)),
        "state_width_range": [min(state_widths), max(state_widths)],
        "episode_action_length_range": [min(episode_lengths), max(episode_lengths)],
        "annotation_keys": sorted(annotation_keys),
        "annotation_pose_like_keys": sorted(pose_like_keys),
        "serialized_state_is_opaque_float_buffer": True,
        "explicit_popcorn_bag_pose_dataset_present": False,
        "explicit_popcorn_goal_dataset_present": False,
    }


def summarize_contact_boundaries(boundaries: list[dict]) -> dict:
    offsets = [
        row["close_start_lt_0_9_offset"]
        for row in boundaries
        if row["close_start_lt_0_9_offset"] is not None
    ]
    return {
        "pick_stage_episodes": len(boundaries),
        "right_gripper_active": sum(row["active_gripper"] == "right_gripper" for row in boundaries),
        "left_gripper_active": sum(row["active_gripper"] == "left_gripper" for row in boundaries),
        "no_0_9_crossing": sum(
            row["close_start_lt_0_9_offset"] is None for row in boundaries
        ),
        "preclose_length_frames": {
            "count": len(offsets),
            "q01": float(np.quantile(offsets, 0.01)) if offsets else None,
            "q50": float(np.quantile(offsets, 0.5)) if offsets else None,
            "q99": float(np.quantile(offsets, 0.99)) if offsets else None,
        },
        "contact_verified": False,
        "limitation": "gripper command transition is a conservative pre-close proxy, not physical contact truth",
    }


def build_markdown(report: dict) -> str:
    stage = report["stage_counts"]
    lines = [
        "# Task40 popcorn stage pairing data audit",
        "",
        f"Request: `{report['request_id']}`",
        f"Registry canonical SHA: `{report['inputs']['registry_canonical_sha256']}`",
        f"Data manifest SHA: `{report['inputs']['data_manifest_sha256']}`",
        "",
        "## Data conclusion",
        "",
        f"- Official split: {stage['train_episodes']} train / {stage['validation_episodes']} validation episodes.",
        f"- Move stage: {stage['move_episodes']} episodes; pick stage: {stage['pick_episodes']} episodes.",
        f"- Missing pick occurrence: {stage['missing_episode_ids']['pick_up_popcorn']}.",
        "- The training parquet has state, action, robot-to-camera pose, and three RGB/depth cameras.",
        "- The source HDF5 and annotations expose no per-episode `popcorn_bag` pose/goal field. Therefore target-position distributions and 5/10 cm target-distance strata are unavailable.",
        "- EEF trajectories are not substituted for object goals. The pick pre-contact window is explicitly a pre-close action-command proxy, not verified physical contact.",
        (
            f"- Pick boundary: right gripper active in "
            f"{report['contact_boundaries']['right_gripper_active']}/"
            f"{report['contact_boundaries']['pick_stage_episodes']} episodes; median pre-close "
            f"window is {report['contact_boundaries']['preclose_length_frames']['q50']:.0f} frames."
        ),
        "",
        "## State-only pairing and modelling",
        "",
    ]
    for name, payload in report["pairing"].items():
        sensitivity = payload["threshold_sensitivity"]
        lines.append(
            f"- `{name}`: {len(payload['pairs'])} cross-episode nearest pairs; "
            f"strict/medium/relaxed threshold coverage = "
            f"{sensitivity['strict']['coverage']:.1%} / "
            f"{sensitivity['medium']['coverage']:.1%} / "
            f"{sensitivity['relaxed']['coverage']:.1%}."
        )
    lines += [
        "",
        "Validation action MAE (lower is better):",
        "",
        "| stage | model | torso | left arm | right arm | right EEF@8 (m) | right EEF@16 (m) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for stage_name, stage_result in report["state_only_models"].items():
        if not stage_result.get("available"):
            continue
        for model_name, model_result in stage_result["metrics"].items():
            groups = model_result["action_group_errors"]
            lines.append(
                f"| {stage_name} | {model_name} | {groups['torso']['mae']:.5f} | "
                f"{groups['left_arm']['mae']:.5f} | {groups['right_arm']['mae']:.5f} | "
                f"{model_result['fk']['prediction_error']['right']['8']['position_l2']['mean']:.5f} | "
                f"{model_result['fk']['prediction_error']['right']['16']['position_l2']['mean']:.5f} |"
            )
    lines += [
        "",
        "State-MLP FK diagnostics are secondary: because the expert commands are mostly "
        "absolute joint targets, a hold-current baseline is already strong in raw action "
        "space. The model result does not by itself establish closed-loop benefit.",
        "",
        "Expert right-gripper-link future motion and state-MLP direction error:",
        "",
        "| stage | horizon | expert displacement mean m | expert orientation change mean deg | "
        "MLP direction error mean deg (valid n) |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage_name, stage_result in report["state_only_models"].items():
        if not stage_result.get("available"):
            continue
        fk = stage_result["metrics"]["state_mlp"]["fk"]
        for horizon in ("8", "16"):
            expert = fk["expert_motion"]["right"][horizon]
            predicted = fk["prediction_error"]["right"][horizon]
            lines.append(
                f"| {stage_name} | {horizon} | {expert['displacement_m']['mean']:.5f} | "
                f"{expert['orientation_change_deg']['mean']:.3f} | "
                f"{predicted['direction_deg']['mean']:.3f} "
                f"({predicted['direction_deg']['count']}) |"
            )
    lines += [
        "",
        "## Outputs",
        "",
        f"- Full JSON: `{report['outputs']['json']}`",
        f"- Pair list: `{report['outputs']['pairs']}`",
        f"- Visual index: `{report['outputs']['visual_index']}`",
        f"- Input manifest: `{report['outputs']['input_manifest']}`",
        "",
        "## Decision",
        "",
        report["training_sufficiency"]["summary"],
        "",
    ]
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("/nvme3/datasets/b1k2026-task0-task40")
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("outputs/b1k2026-stage-audit-task040/task040.registry.json"),
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path("outputs/b1k2026-stage-audit-task040/audit.json"),
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("/nvme3/datasets/b1k2025_raw_task40_v2_audit/task-0040"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json"),
    )
    parser.add_argument("--remote-host", default="172.28.62.17")
    parser.add_argument(
        "--processor",
        type=Path,
        default=Path(
            "Output/B1k2026/v0/v00/train001/step006000/checkpoint"
        ),
    )
    parser.add_argument(
        "--geometry",
        type=Path,
        default=Path("Output/B1k2026/v0/v00/workflow/geometry-manifest-v083.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "Output/B1k2026/engineering/behavior-diagnostics/"
            "pairing-data-audit-20261211"
        ),
    )
    parser.add_argument("--request-id", default="data-vision-pair-audit-20261211-1120")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace only the five known generated files in an existing output directory",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    generated_names = {
        "input-manifest.json",
        "pairs.json",
        "visual-index.json",
        "pairing-data-audit.json",
        "summary.md",
    }
    if args.output.exists() and any(args.output.iterdir()):
        existing = {path.name for path in args.output.iterdir()}
        if not args.overwrite or not existing <= generated_names:
            raise ValueError(f"output directory is not a replaceable generated report: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    registry_payload = json.loads(args.registry.read_text())
    registry = StageRegistry(registry_payload)
    ids = stage_ids(registry_payload)
    manifest, manifest_raw, manifest_source = read_manifest(args.manifest, args.remote_host)
    train = {int(value) for value in manifest["views"]["train"]["episodes"]}
    validation = {int(value) for value in manifest["views"]["validation"]["episodes"]}
    if train & validation or len(train) != 180 or len(validation) != 20:
        raise ValueError("manifest split is not the expected disjoint 180/20 Task40 split")
    split_by_episode = {episode: "train" for episode in train}
    split_by_episode.update({episode: "validation" for episode in validation})

    episode_metadata = load_episode_metadata(args.dataset_root)
    if set(episode_metadata) != train | validation:
        raise ValueError("episode metadata does not match manifest split")
    arrays = load_episode_arrays(args.dataset_root, set(episode_metadata))
    for episode_id, episode in arrays.items():
        if len(episode["state"]) != registry.lengths[episode_id]:
            raise ValueError(f"state/registry length mismatch: {episode_id}")
        if len(episode["action"]) != registry.lengths[episode_id]:
            raise ValueError(f"action/registry length mismatch: {episode_id}")

    samples, boundaries = stage_samples(registry, ids, arrays, split_by_episode)
    statistics_path = args.processor / "statistics.json"
    processor_path = args.processor / "processor_config.json"
    statistics = json.loads(statistics_path.read_text())
    processor_config = json.loads(processor_path.read_text())
    modalities = processor_config["processor_kwargs"]["modality_configs"]["new_embodiment"]
    expected_state_keys = list(STATE_GROUPS)
    if modalities["state"]["modality_keys"] != expected_state_keys:
        raise ValueError("processor state modality order differs from audited raw slices")
    normalized = []
    outside = []
    for sample in samples:
        norm, fraction = normalize_state(sample["raw_state"], statistics)
        normalized.append(norm)
        outside.append(fraction)
    geometry = R1ProGeometry(args.geometry)
    pairing = pair_audit(samples, normalized)
    models = run_baselines(geometry, samples, normalized)
    visual = visual_index(samples, pairing, episode_metadata, args.dataset_root)
    raw_audit = json.loads(args.audit.read_text())
    raw_fields = scan_raw_fields(args.raw_root, raw_audit, registry_payload)

    expected_inputs = {
        "data/chunk-040/file-000.parquet": sha256_file(
            args.dataset_root / "data/chunk-040/file-000.parquet"
        ),
        "data/chunk-040/file-001.parquet": sha256_file(
            args.dataset_root / "data/chunk-040/file-001.parquet"
        ),
        "data/chunk-040/file-002.parquet": sha256_file(
            args.dataset_root / "data/chunk-040/file-002.parquet"
        ),
    }
    if expected_inputs != manifest["source_files"]:
        raise ValueError("local parquet source hashes differ from the A100 manifest")
    input_manifest = {
        "schema_version": 1,
        "request_id": args.request_id,
        "generated_at": "2026-12-11T11:20:00+08:00",
        "dataset_root": str(args.dataset_root),
        "data_manifest_source": manifest_source,
        "data_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "registry_file_sha256": sha256_file(args.registry),
        "registry_canonical_sha256": registry.sha256,
        "audit_file_sha256": sha256_file(args.audit),
        "processor_config_sha256": sha256_file(processor_path),
        "processor_statistics_sha256": sha256_file(statistics_path),
        "geometry_manifest_sha256": sha256_file(args.geometry),
        "source_parquet_sha256": expected_inputs,
        "split": {
            "train_episodes": sorted(train),
            "validation_episodes": sorted(validation),
        },
        "code_sha256": sha256_file(Path(__file__).resolve()),
    }

    output_paths = {
        "json": str(args.output / "pairing-data-audit.json"),
        "pairs": str(args.output / "pairs.json"),
        "visual_index": str(args.output / "visual-index.json"),
        "report": str(args.output / "summary.md"),
        "input_manifest": str(args.output / "input-manifest.json"),
    }
    stage_counts = {
        "train_episodes": len(train),
        "validation_episodes": len(validation),
        "move_episodes": sum(
            any(item.stage_id == ids["move_to_popcorn"] for item in episode)
            for episode in registry.episodes.values()
        ),
        "pick_episodes": sum(
            any(item.stage_id == ids["pick_up_popcorn"] for item in episode)
            for episode in registry.episodes.values()
        ),
        "move_samples": sum(row["stage"] == "move_to_popcorn" for row in samples),
        "pick_preclose_samples": sum(row["stage"] == "pick_up_popcorn" for row in samples),
        "missing_episode_ids": {
            "move_to_popcorn": sorted(
                episode_id
                for episode_id, episode in registry.episodes.items()
                if not any(item.stage_id == ids["move_to_popcorn"] for item in episode)
            ),
            "pick_up_popcorn": sorted(
                episode_id
                for episode_id, episode in registry.episodes.items()
                if not any(item.stage_id == ids["pick_up_popcorn"] for item in episode)
            ),
        },
    }
    report = {
        "schema_version": 1,
        "request_id": args.request_id,
        "classification": {
            "category": "engineering",
            "topic": "Task40 stage-pair data availability",
            "plan": "real registry and raw-data pairing audit",
            "research_graph": ["rg-eng-eval", "rg-eng-behavior"],
        },
        "inputs": input_manifest,
        "stage_ids": ids,
        "stage_counts": stage_counts,
        "raw_data_fields": raw_fields,
        "contact_boundaries": summarize_contact_boundaries(
            boundaries["pick_up_popcorn"]
        ),
        "state_normalization": {
            "source": str(statistics_path),
            "mode": "actual processor modality q01/q99, clipped to [-1,1]",
            "selected_state_dim": 25,
            "state_groups": STATE_GROUPS,
            "fraction_values_outside_q01_q99": {
                "mean": float(np.mean(outside)),
                "max": float(np.max(outside)),
            },
        },
        "state_distributions": state_distributions(samples),
        "pairing": pairing,
        "expert_future": {
            "horizons_steps": list(HORIZONS),
            "frame_definition": "offset 7 for 8 future actions; offset 15 for 16",
            "coordinate_frame": "R1Pro base_link",
            "eef_link": {
                "left": "left_gripper_link",
                "right": "right_gripper_link",
                "tcp_offset_applied": False,
            },
            "target_position_gap": {
                "available": False,
                "reason": "no explicit popcorn_bag pose or goal field in source annotations/HDF5",
                "distance_strata_5cm_10cm_computed": False,
                "eef_not_used_as_object_target_truth": True,
            },
        },
        "state_only_models": models,
        "visual_index": visual,
        "training_sufficiency": {},
        "outputs": output_paths,
    }
    minimum_validation_episodes = min(
        result.get("validation_episodes", 0)
        for result in models.values()
        if result.get("available")
    )
    report["training_sufficiency"] = {
        "sufficient_for_state_only_action_baseline": minimum_validation_episodes >= 10,
        "sufficient_for_target_conditioned_pair_training": False,
        "missing_for_target_conditioned_pair_training": [
            "per-episode popcorn_bag pose or goal in a declared frame",
            "time-aligned object pose provenance",
            "verified contact/grasp boundary",
            "5 cm and 10 cm target-distance labels",
        ],
        "summary": (
            "The 180/20 split and episode-level state/action/FK evidence support an "
            "episode-isolated state-only baseline, but not target-conditioned visual "
            "pair training. Popcorn target poses and 5/10 cm distance strata are absent."
        ),
    }

    args.output.joinpath("input-manifest.json").write_text(
        json.dumps(input_manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    args.output.joinpath("pairs.json").write_text(
        json.dumps(pairing, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    args.output.joinpath("visual-index.json").write_text(
        json.dumps(visual, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    args.output.joinpath("pairing-data-audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    args.output.joinpath("summary.md").write_text(build_markdown(report))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "samples": len(samples),
                "move_samples": stage_counts["move_samples"],
                "pick_preclose_samples": stage_counts["pick_preclose_samples"],
                "target_pose_available": False,
                "training_sufficiency": report["training_sufficiency"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
