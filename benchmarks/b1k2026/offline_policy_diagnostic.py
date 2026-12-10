"""Offline R1Pro expert-conditioned diagnostic (native GR00T N1.7).

Worker only: invoke from the trusted Workbench job runner with a resolved
dataset, checkpoint and pinned GR00T environment. This is not a network API.
Never execute simulator steps, modify checkpoints, or use CloudCLI. A future
native job registration must resolve paths from registered IDs, validate
checkpoint/source identity and GPU placement, and persist the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np

GROUPS = {"left_arm": 7, "right_arm": 7, "torso": 4}
MAX_ANCHORS = 200
MAX_REPEATS = 16
SCHEMA = "b1k2026-offline-policy-diagnostic-v1"


def finite(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name}: expected finite {shape}, got {array.shape}")
    return array


def summarize(values, deadband_deg=0.01):
    """Values are radians [anchors,repeats,horizon,joints], not normalized."""
    v = np.rad2deg(np.asarray(values, dtype=np.float64))
    if v.ndim != 4 or not v.size or not np.isfinite(v).all():
        raise ValueError("invalid diagnostic samples")
    if not 0 <= deadband_deg <= 1:
        raise ValueError("invalid deadband")
    # Samples at different horizons have different semantics. Never pool them.
    return {
        "mean_deg": v.mean(axis=(0, 1)).tolist(),
        "std_deg": v.std(axis=(0, 1)).tolist(),
        "mean_abs_deg": np.abs(v).mean(axis=(0, 1)).tolist(),
        "positive_fraction": (v > deadband_deg).mean(axis=(0, 1)).tolist(),
        "negative_fraction": (v < -deadband_deg).mean(axis=(0, 1)).tolist(),
        "near_zero_fraction": (np.abs(v) <= deadband_deg).mean(axis=(0, 1)).tolist(),
        "sample_count_per_horizon": int(v.shape[0] * v.shape[1]),
        "anchor_count": int(v.shape[0]),
        "repeat_count": int(v.shape[1]),
    }


def analyze_group(state, expert, prediction, deadband_deg=0.01, static_deg=0.1):
    """Separate expert residual, model residual and prediction error.

    state [N,D]; expert [N,H,D] absolute target; prediction [N,R,H,D]
    absolute decoded target. Use the same observed anchor for the whole chunk.
    """
    p = np.asarray(prediction, dtype=np.float64)
    if p.ndim != 4 or not p.size or not np.isfinite(p).all():
        raise ValueError("prediction must be finite [N,R,H,D]")
    n, r, h, d = p.shape
    q = finite(state, (n, d), "state")
    a = finite(expert, (n, h, d), "expert")
    if not 0 <= static_deg <= 5:
        raise ValueError("invalid static threshold")
    label = a[:, None] - q[:, None, None]
    residual = p - q[:, None, None]
    error = p - a[:, None]
    # Static here means expert commanded target stays nearly constant across
    # the chunk; it does NOT mean target minus feedback must be zero.
    static = np.ptp(np.rad2deg(a), axis=1) <= static_deg
    per_joint = []
    for j in range(d):
        keep = static[:, j]
        per_joint.append({
            "joint": j + 1,
            "static_anchor_count": int(keep.sum()),
            "expert_residual": summarize(label[keep, :, :, j:j+1], deadband_deg) if keep.any() else None,
            "predicted_residual": summarize(residual[keep, :, :, j:j+1], deadband_deg) if keep.any() else None,
            "prediction_error": summarize(error[keep, :, :, j:j+1], deadband_deg) if keep.any() else None,
        })
    return {
        "expert_residual": summarize(label, deadband_deg),
        "predicted_residual": summarize(residual, deadband_deg),
        "prediction_error": summarize(error, deadband_deg),
        "static_target_range_threshold_deg": static_deg,
        "static_target_per_joint": per_joint,
    }


def batched_observation(step, configs):
    from gr00t.eval.eval_b1k_wrapper import resize_with_pad
    obs = {
        "video": {key: resize_with_pad(np.asarray(step.images[key]), 224, 224)[None].astype(np.uint8)
                  for key in configs["video"].modality_keys},
        "state": {key: np.asarray(step.states[key], dtype=np.float32)[None]
                  for key in configs["state"].modality_keys},
        "language": {configs["language"].modality_keys[0]: [[step.text]]},
    }
    return obs


def set_seed(seed, torch):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def decode(policy, obs, seed, torch, horizon):
    set_seed(seed, torch)
    policy.reset()
    action, _ = policy.get_action(obs)
    return {g: finite(action[g], (1, horizon, d), g)[0]
            for g, d in GROUPS.items()}


def run(args):
    import torch
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.eval.eval_b1k_wrapper import load_modality_config
    from benchmarks.b1k2026.contracts import checkpoint_digest
    upstream = Path("/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9")
    load_modality_config(str(upstream / "examples/b1k/r1pro.py"))

    if not 1 <= args.count <= MAX_ANCHORS or not 1 <= args.repeats <= MAX_REPEATS:
        raise ValueError("anchor/repeat budget exceeded")
    if args.count * args.repeats > 400 or args.start < 0 or args.stride < 1:
        raise ValueError("inference budget or frame range invalid")
    if args.perturb_deg and (abs(args.perturb_deg) > 10 or args.count * args.repeats > 200):
        raise ValueError("perturbation budget invalid")
    if not 0 <= args.seed < 2**31 - 1000:
        raise ValueError("invalid seed")
    checkpoint = Path(args.checkpoint).resolve(strict=True)
    dataset = Path(args.dataset).resolve(strict=True)
    manifest_path = checkpoint / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    checkpoint_sha = manifest.get("checkpoint_sha256")
    if not isinstance(checkpoint_sha, str) or len(checkpoint_sha) != 64:
        raise ValueError("registered checkpoint manifest required")
    if args.checkpoint_sha != checkpoint_sha or checkpoint_digest(str(checkpoint)) != checkpoint_sha:
        raise ValueError("checkpoint identity mismatch")
    set_seed(args.seed, torch)
    policy = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, str(checkpoint),
                        device=args.device, strict=True)
    configs = dict(policy.get_modality_config())
    # Match the trained checkpoint rather than the currently installed default
    # modality representation. This is essential for absolute Train010.
    configs.pop("rl_info", None)
    if list(configs["state"].delta_indices) != [0] or list(configs["action"].delta_indices) != list(range(16)):
        raise ValueError("unexpected R1Pro temporal contract")
    if len(configs["language"].modality_keys) != 1:
        raise ValueError("unexpected language contract")
    loader = LeRobotEpisodeLoader(dataset, configs)
    episode_matches = [i for i, m in enumerate(loader.episodes_metadata)
                       if int(m["episode_index"]) == args.episode]
    if len(episode_matches) != 1:
        raise ValueError("episode id not uniquely present in registered dataset")
    idx = episode_matches[0]
    frames = list(range(args.start, args.start + args.count * args.stride, args.stride))
    if frames[-1] + 15 >= loader.get_episode_length(idx):
        raise ValueError("full action chunk is unavailable; no padded labels allowed")
    needed = {f + offset for f in frames for offset in configs["video"].delta_indices}
    if min(needed) < 0 or max(needed) >= loader.get_episode_length(idx):
        raise ValueError("video context unavailable")
    df = loader.load_episode(idx, needed_video_indices=needed)
    if frames[-1] + 15 >= len(df):
        raise ValueError("actual episode shorter than metadata")
    states, labels, predictions = ({g: [] for g in GROUPS} for _ in range(3))
    perturb_results = []
    for i, f in enumerate(frames):
        step = extract_step_data(df, f, configs, EmbodimentTag.NEW_EMBODIMENT,
                                 allow_padding=False)
        obs = batched_observation(step, configs)
        for g, d in GROUPS.items():
            states[g].append(finite(step.states[g], (1, d), g)[0])
            labels[g].append(finite(step.actions[g], (16, d), g))
        draws = {g: [] for g in GROUPS}
        for r in range(args.repeats):
            seed = args.seed + i * args.repeats + r
            baseline = decode(policy, obs, seed, torch, 16)
            for g in GROUPS:
                draws[g].append(baseline[g])
            if args.perturb_deg:
                # Counterfactual state-only perturbation, not a physics rollout.
                altered = {**obs, "state": {g: a.copy() for g, a in obs["state"].items()}}
                joint = args.joint - 1
                altered["state"][args.group][0, 0, joint] += np.deg2rad(args.perturb_deg)
                changed = decode(policy, altered, seed, torch, 16)
                delta_target = np.rad2deg(changed[args.group][:, joint] -
                                         baseline[args.group][:, joint])
                perturb_results.append({
                    "frame": f, "seed": seed,
                    "absolute_target_change_deg": delta_target.tolist(),
                    "relative_command_change_deg": (delta_target - args.perturb_deg).tolist(),
                })
        for g in GROUPS:
            predictions[g].append(draws[g])
        print(json.dumps({"event": "anchor_complete", "step": i+1,
                          "steps": len(frames)}, ensure_ascii=False), flush=True)
    report = {
        "schema": SCHEMA,
        "passed": True,
        "checkpoint_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "checkpoint_sha256": checkpoint_sha,
        "run_id": manifest.get("run_id"),
        "optimizer_step": manifest.get("optimizer_step"),
        "dataset": str(dataset),
        "episode": args.episode,
        "frames": frames,
        "repeats": args.repeats,
        "seed": args.seed,
        "device": args.device,
        "deadband_deg": args.deadband_deg,
        "semantics": "native decoded physical joint targets; no temporal ensemble or simulation",
        "groups": {g: analyze_group(states[g], labels[g], predictions[g],
                                     args.deadband_deg, args.static_deg) for g in GROUPS},
        "raw": {g: {"anchor_state_rad": np.asarray(states[g]).tolist(),
                    "expert_target_rad": np.asarray(labels[g]).tolist(),
                    "model_target_rad": np.asarray(predictions[g]).tolist()} for g in GROUPS},
        "state_perturbation": {
            "group": args.group, "joint": args.joint, "delta_deg": args.perturb_deg,
            "paired_draws": perturb_results,
            "limitation": "fixed image, altered joint state; counterfactual, not a physical trajectory",
        } if args.perturb_deg else None,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, destination)
    if args.summary:
        compact = {
            "schema": SCHEMA, "passed": True, "episode": args.episode,
            "checkpoint_sha256": checkpoint_sha, "run_id": manifest.get("run_id"),
            "anchor_count": len(frames), "repeats": args.repeats,
            "group": args.group, "joint": args.joint,
            "first_step": {g: {key: {metric: v[metric][0] for metric in
                ("mean_deg", "std_deg", "positive_fraction", "negative_fraction")}
                for key, v in report["groups"][g].items()
                if key in ("expert_residual", "predicted_residual", "prediction_error")}
                for g in GROUPS},
            "static_selected_joint": {key: (None if v is None else
                {metric: v[metric][0] for metric in ("mean_deg", "std_deg", "positive_fraction", "negative_fraction")})
                for key, v in report["groups"][args.group]["static_target_per_joint"][args.joint-1].items()
                if key in ("expert_residual", "predicted_residual", "prediction_error")},
            "static_anchor_count": report["groups"][args.group]["static_target_per_joint"][args.joint-1]["static_anchor_count"],
            "perturbation": None if not perturb_results else {
                "delta_deg": args.perturb_deg,
                "mean_first_absolute_target_change_deg": float(np.mean([r["absolute_target_change_deg"][0] for r in perturb_results])),
                "mean_first_relative_command_change_deg": float(np.mean([r["relative_command_change_deg"][0] for r in perturb_results])),
                "state_only_counterfactual": True,
            },
            "evidence_file": destination.name,
        }
        Path(args.summary).write_text(json.dumps(compact, ensure_ascii=False, allow_nan=False) + "\n")


def self_test():
    q = np.deg2rad([[30.], [31.]])
    a = np.deg2rad([[[30.1], [30.1]], [[31.1], [31.1]]])
    p = a[:, None] + np.deg2rad(0.2)
    r = analyze_group(q, a, p)
    np.testing.assert_allclose(r["expert_residual"]["mean_deg"], [[.1], [.1]])
    np.testing.assert_allclose(r["prediction_error"]["mean_deg"], [[.2], [.2]])
    np.testing.assert_allclose(r["predicted_residual"]["mean_deg"], [[.3], [.3]])
    assert r["static_target_per_joint"][0]["static_anchor_count"] == 2
    assert r["predicted_residual"]["positive_fraction"] == [[1.0], [1.0]]
    np.testing.assert_allclose(r["expert_residual"]["negative_fraction"], 0.)
    # Nonconstant expert target must not be counted as static.
    a[0, 1, 0] += np.deg2rad(2)
    assert analyze_group(q, a, p)["static_target_per_joint"][0]["static_anchor_count"] == 1
    try:
        analyze_group(q, a, p * np.nan)
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite input accepted")
    print("offline diagnostic metrics self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--checkpoint-sha")
    parser.add_argument("--dataset")
    parser.add_argument("--episode", type=int)
    parser.add_argument("--start", type=int)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--deadband-deg", type=float, default=.01)
    parser.add_argument("--static-deg", type=float, default=.1)
    parser.add_argument("--perturb-deg", type=float, default=0)
    parser.add_argument("--group", choices=GROUPS, default="left_arm")
    parser.add_argument("--joint", type=int, default=6)
    parser.add_argument("--output")
    parser.add_argument("--summary")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if any(getattr(args, k) is None for k in
           ("checkpoint", "checkpoint_sha", "dataset", "episode", "start", "output")):
        parser.error("checkpoint, checkpoint-sha, dataset, episode, start, output required")
    if not 1 <= args.joint <= GROUPS[args.group]:
        parser.error("invalid joint index")
    if not np.isfinite([args.perturb_deg, args.deadband_deg, args.static_deg]).all():
        parser.error("nonfinite parameter")
    run(args)


if __name__ == "__main__":
    main()
