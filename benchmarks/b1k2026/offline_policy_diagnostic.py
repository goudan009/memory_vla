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


def load_r1pro_serving_config(upstream, processor_identity):
    """Use the exact serving-side JSON (not model ModalityConfig objects)."""
    from benchmarks.b1k2026.contracts import UPSTREAM_FILES
    relative = 'examples/b1k/r1pro.json'
    declared = (processor_identity or {}).get(relative)
    path = Path(upstream) / relative
    if not isinstance(declared,str) or not path.is_file() or path.is_symlink():
        raise ValueError('pinned R1Pro serving JSON identity unavailable')
    raw = path.read_bytes()
    blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    if (blob != UPSTREAM_FILES[relative] or declared not in (blob,hashlib.sha256(raw).hexdigest())):
        raise ValueError('pinned R1Pro serving JSON identity mismatch')
    return json.loads(raw)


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


def run_grouped_failure_anchor(spec, output, *, fake_model=False):
    """Run one fresh-reset native anchor decode, never a rollout or score."""
    from benchmarks.b1k2026.evaluation.decision_binding import fingerprint
    from workbench.artifacts.grouped_offline_screen import (
        registered_anchor, screen_episode, validate_decoder_contract,
        r1pro_action_contract, validate_r1pro_action_contract,
    )

    root = Path(spec.get("repository_root", Path(__file__).resolve().parents[2])).resolve(strict=True)
    r = spec
    anchor = registered_anchor(root, r["evaluation_job_id"], r["episode_key"],
                              r["observation_tick"], r["observation_request_sha256"])
    manifest = r.get("anchor_manifest") or {}
    for key in ("evaluation_job_id", "episode_key", "observation_tick", "observation_request_sha256",
                "target_checkpoint_sha256"):
        expected = r["checkpoint_sha256"] if key == "target_checkpoint_sha256" else r[key]
        if manifest.get(key) != expected:
            raise ValueError("frozen grouped anchor manifest changed")
    fields = anchor["replay_fields"]
    request = anchor["request"]
    if fingerprint(fields) != {k: request[k] for k in ("fields", "observation_sha256")}:
        raise ValueError("native observation fingerprint mismatch")
    upstream = Path("/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9")
    for relative, expected_sha in (anchor["source_processor"] or {}).items():
        # Evaluation identities pin the official GR00T wrapper files by their
        # repository-relative names.  Resolve only against the pinned upstream
        # checkout (or this repository for explicitly local files); never accept
        # an arbitrary path supplied by a request.
        rel = Path(relative)
        processor_path = (upstream / rel if (upstream / rel).is_file()
                          else root / rel)
        if not processor_path.is_file():
            raise ValueError("source native processor identity mismatch")
        payload = processor_path.read_bytes()
        # Registered policy identities use Git blob SHA-1 (40 hex chars), while
        # newer receipts may carry a raw SHA-256.  Verify the declared scheme;
        # never silently compare a different digest or accept an untyped path.
        if len(expected_sha) == 40:
            header = f"blob {len(payload)}\0".encode()
            actual_sha = hashlib.sha1(header + payload).hexdigest()
        elif len(expected_sha) == 64:
            actual_sha = hashlib.sha256(payload).hexdigest()
        else:
            actual_sha = ""
        if actual_sha != expected_sha:
            raise ValueError("source native processor identity mismatch")
    target_checkpoint = Path(manifest.get("target_checkpoint", ""))
    if not fake_model:
        if not target_checkpoint.is_dir():
            raise ValueError("target checkpoint is not locally registered")
        checkpoint_manifest = target_checkpoint / "checkpoint_manifest.json"
        if not checkpoint_manifest.is_file() or json.loads(checkpoint_manifest.read_text()).get("checkpoint_sha256") != r["checkpoint_sha256"]:
            raise ValueError("target checkpoint manifest identity mismatch")
    contract = {
        "schema": "gr00t-n1.7-r1pro-native-v1",
        "checkpoint_sha256": r["checkpoint_sha256"],
        "process_input_verified": True,
        "processor_verified": True,
        "state_delta_indices": [0],
        "action_delta_indices": list(range(16)),
        "language_key_count": 1,
        "model_identity_verified": True,
        "action_shape": [1, 16, 23],
        "action_decode": "official_processor_decode_action",
        "relative_reference": "last_observed_state_frame",
        "fresh_reset": True,
        "temporal_ensemble": "disabled",
        "memory": "disabled",
    }
    contract.update(r1pro_action_contract(anchor["source_processor"]))

    def decode(receipt):
        from workbench.artifacts.grouped_offline_screen import load_verified_replay
        fields, _ = load_verified_replay(
            Path(receipt["replay_root"]), receipt["request"], receipt["exact_observation"])
        if fake_model:
            value = float(np.asarray(fields["robot_r1::proprio"]).reshape(-1)[0])
            groups = {"left_arm": np.full((16, 7), value, dtype=np.float32),
                      "right_arm": np.full((16, 7), value + .1, dtype=np.float32),
                      "torso": np.full((16, 4), value + .2, dtype=np.float32)}
            validate_r1pro_action_contract(contract, anchor["source_processor"])
            return {"groups": groups, "contract": contract}
        import sys
        if not upstream.is_dir():
            raise ValueError("pinned GR00T N1.7 source unavailable")
        sys.path.insert(0, str(upstream))
        import torch
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.eval.eval_b1k_wrapper import B1KPolicyWrapper, load_modality_config
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        config_path = upstream / "examples/b1k/r1pro.py"
        load_modality_config(str(config_path))
        torch.manual_seed(receipt["execution_seed"])
        np.random.seed(receipt["execution_seed"])
        policy = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, manifest["target_checkpoint"],
                             device="cuda:0", strict=True)
        configs = policy.get_modality_config()
        if list(configs["state"].delta_indices) != [0] or list(configs["action"].delta_indices) != list(range(16)):
            raise ValueError("unexpected target checkpoint temporal contract")
        prompt = anchor["source_language"]["text_prompt"]
        if not prompt:
            raise ValueError("source prompt missing for native processor")
        obs = {key: value for key, value in fields.items() if key != "task_id"}
        wrapper = B1KPolicyWrapper(policy, EmbodimentTag.NEW_EMBODIMENT,
                                   load_r1pro_serving_config(upstream, anchor["source_processor"]), text_prompt=prompt,
                                   control_mode="receeding_horizon", action_horizon=16)
        wrapper.reset()
        processed, _ = wrapper.process_input(obs)
        action, _ = policy.get_action(processed)
        keys = list(wrapper.robot["action"].modality_keys)
        if keys != ["base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"]:
            raise ValueError("unexpected R1Pro physical action key order")
        physical = np.concatenate([np.asarray(action[key]) for key in keys], axis=-1)
        if physical.shape != (1, 16, 23) or not np.isfinite(physical).all():
            raise ValueError("official decoded physical action must be finite 1x16x23")
        groups = {key: np.asarray(value)[0] for key, value in action.items()
                  if key in ("left_arm", "right_arm", "torso")}
        contract["action_type"] = "R1Pro ActionType.NON_EEF / ActionFormat.DEFAULT"
        contract["relative_groups"] = ["torso", "left_arm", "right_arm"]
        contract["absolute_groups"] = ["base", "left_gripper", "right_gripper"]
        validate_decoder_contract(contract, checkpoint_sha256=r["checkpoint_sha256"])
        validate_r1pro_action_contract(contract, anchor["source_processor"])
        return {"groups": groups, "contract": contract}

    failure = __import__("workbench.artifacts.episode_diagnostics", fromlist=["read_failure"]).read_failure(
        anchor["output"], anchor["row"])
    if not failure.get("available") or not failure.get("timeline"):
        raise ValueError("source failure timeline unavailable")
    result = screen_episode(job_id=r["evaluation_job_id"], episode_key=r["episode_key"],
                            row=anchor["row"], timeline=failure["timeline"],
                            output=anchor["output"], job={**anchor["job"], "job_id": r["evaluation_job_id"]},
                            decoder=decode)
    result["historical_observation"] = {
        "control_tick": r["observation_tick"],
        "request_id": request["request_id"],
        "observation_sha256": request["observation_sha256"],
        "fields": request["fields"],
        "source_language": anchor["source_language"],
    }
    result["prediction_semantics"] = "fresh reset native decode only; no rollout, TE, memory or task score"
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    return result


def run_grouped_remote_payload(spec, output):
    """A100-side exact-NPZ verification and independent native decode worker."""
    import hashlib
    from benchmarks.b1k2026.evaluation.decision_binding import fingerprint
    from benchmarks.b1k2026.grouped_offline_remote import verify_remote_inputs
    from benchmarks.b1k2026.grouped_offline_remote import iter_anchor_repeats
    from workbench.artifacts.grouped_offline_screen import (
        r1pro_action_contract, validate_r1pro_action_contract,
    )

    # The native manager freezes this experiment/artifact root in the spec;
    # the Python package itself lives in a separate immutable code snapshot.
    root = Path(spec["repository_root"]).resolve(strict=True)
    class RemoteTraining:
        experiment_root = root
    request = {**spec, "source_job_id": spec["evaluation_job_id"],
               "grouped_input_snapshot": spec["grouped_input_snapshot"],
               "grouped_input_manifest_sha256": spec["grouped_input_manifest_sha256"]}
    request["repeats"] = spec.get("repeats", 1)
    snapshot, manifest = verify_remote_inputs(RemoteTraining(), request)
    source_identity = manifest.get("source_model_identity") or {}
    source_training = manifest.get("source_training_identity") or {}
    source_contract = manifest.get("source_checkpoint_contract") or {}
    if (source_identity.get("checkpoint_sha256") != manifest.get("source_checkpoint_sha256")
            or not source_identity.get("version") or not source_identity.get("method_family")
            or source_identity.get("protocol") != "b1k2026_websocket"
            or source_identity.get("control_mode") not in ("temporal_ensemble", "receeding_horizon")
            or type(source_identity.get("rtc")) is not bool
            or not source_training.get("run_id") or type(source_training.get("optimizer_step")) is not int
            or source_contract.get("physical_action_dim") != 23
            or source_contract.get("valid_action_steps") != 16):
        raise ValueError("registered source model/control identity is incomplete")
    checkpoint = Path(spec["target_checkpoint"]).resolve(strict=True)
    checkpoint_manifest = checkpoint / "checkpoint_manifest.json"
    meta = json.loads(checkpoint_manifest.read_text())
    if (meta.get("run_id") != spec["run_id"] or meta.get("optimizer_step") != spec["step"]
            or meta.get("checkpoint_sha256") != spec["checkpoint_sha256"]):
        raise ValueError("registered A100 checkpoint identity changed")
    upstream = Path("/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9")
    for relative, expected in manifest["source_processor"].items():
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("invalid pinned processor path")
        path = upstream / rel
        payload = path.read_bytes()
        if len(expected) == 40:
            actual = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        elif len(expected) == 64:
            actual = hashlib.sha256(payload).hexdigest()
        else:
            actual = ""
        if actual != expected:
            raise ValueError("pinned N1.7 processor source hash mismatch")

    import sys
    sys.path.insert(0, str(upstream))
    import torch
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.eval.eval_b1k_wrapper import B1KPolicyWrapper, load_modality_config
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    load_modality_config(str(upstream / "examples/b1k/r1pro.py"))
    policy = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, str(checkpoint), device="cuda:0", strict=True)
    configs = policy.get_modality_config()
    if list(configs["state"].delta_indices) != [0] or list(configs["action"].delta_indices) != list(range(16)):
        raise ValueError("target checkpoint does not implement the registered 1x16 temporal contract")
    prompt = manifest["source_language"].get("text_prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("source language.text_prompt unavailable")
    wrapper = B1KPolicyWrapper(policy, EmbodimentTag.NEW_EMBODIMENT,
        load_r1pro_serving_config(upstream, manifest["source_processor"]),
        text_prompt=prompt, control_mode="receeding_horizon", action_horizon=16)
    repeats = manifest.get("repeats", request["repeats"])
    if type(repeats) is not int or not 1 <= repeats <= 2 or repeats != request["repeats"]:
        raise ValueError("grouped repeats missing or inconsistent")
    action_contract = r1pro_action_contract(manifest["source_processor"])
    anchors = []
    keys = ["base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"]
    for item, repeat, execution_seed in iter_anchor_repeats(manifest):
        path = snapshot / item["npz"]
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != item["npz_sha256"]:
            raise ValueError("NPZ changed immediately before native decode")
        with np.load(path, allow_pickle=False) as archive:
            fields = {name: np.asarray(archive[name]) for name in archive.files}
        if fingerprint(fields) != {key: item["request"][key] for key in ("fields", "observation_sha256")}:
            raise ValueError("transferred NPZ differs from exact native observation fingerprint")
        # Every yielded pair gets a fresh reset and the exact paired seed.
        if repeat < 0:
            raise ValueError("invalid grouped repeat")
        torch.manual_seed(execution_seed)
        np.random.seed(execution_seed)
        wrapper.reset()
        policy.reset()
        obs = {key: value for key, value in fields.items() if key != "task_id"}
        processed, _ = wrapper.process_input(obs)
        action, _ = policy.get_action(processed)
        if list(action) != keys:
            raise ValueError("official native decoder returned incomplete action groups")
        physical = np.concatenate([np.asarray(action[key]) for key in keys], axis=-1)
        if physical.shape != (1, 16, 23) or not np.isfinite(physical).all():
            raise ValueError("official native decoder returned invalid physical action interface")
        for key, width in action_contract["action_widths"].items():
            value = np.asarray(action[key])
            if value.shape != (1, 16, width) or not np.isfinite(value).all():
                raise ValueError("official native decoder action group shape/finite contract failed")
        validate_r1pro_action_contract(action_contract, manifest["source_processor"])
        anchors.append(dict(control_tick=item["control_tick"], request_id=item["request_id"],
            observation_sha256=item["observation_sha256"], repeat=repeat,
            execution_seed=execution_seed,
            input_fingerprint=item["request"],
            prediction={key: np.asarray(action[key])[0].tolist() for key in keys}))
    result = dict(schema="b1k2026-grouped-offline-screen-v1", status="candidate", passed=True,
        source_job_id=manifest["source_job_id"], episode_key=manifest["episode_key"],
        source_model_identity=source_identity, source_training_identity=source_training,
        source_checkpoint_contract=source_contract,
        paired_instance_id=manifest["paired_instance_id"], paired_source_seed=manifest["paired_source_seed"],
        target_run_id=spec["run_id"], target_checkpoint_sha256=spec["checkpoint_sha256"],
        historical_observation=manifest["historical_observation"],
        failure_categories=manifest["failure_categories"], native_reset_decode=dict(
            status="candidate", anchors=anchors, temporal_ensemble="disabled", memory="disabled",
            action_shape=[1, 16, 23], action_decode="official_processor_decode_action",
            relative_reference="last_observed_state_frame", action_type="R1Pro NON_EEF/DEFAULT",
            action_keys=keys, action_widths=action_contract["action_widths"],
            absolute_groups=action_contract["absolute_groups"],
            relative_groups=action_contract["relative_groups"],
            action_units=action_contract["action_units"],
            processor_identity=action_contract["processor_identity"],
            process_input_verified=True, processor_verified=True,
            completion_semantics="worker-complete only; not a model-success or rollout score"),
        limitations=["no simulator step or rollout", "no task score or model success claim",
                     "observed/candidate/unknown remain historical categories"])
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    return result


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
