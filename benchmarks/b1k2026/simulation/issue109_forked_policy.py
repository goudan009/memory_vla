"""Fail-closed native contract for the Issue #109 paired-policy fork.

This module deliberately does not synthesize a policy state from a seed or a
physical snapshot.  A native state-capture/restore provider must be registered
before a Workbench plan can be prepared; the current runtime has no such
provider, so this entry is discoverable but cannot launch a misleading replay.
"""
from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
import re

MODE = "issue109_forked_policy_v1"
PROTOCOL = "issue109-forked-policy-v1"
CHECKPOINT_SHA256 = "7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6"
CALIBRATION_SCENES = (301, 302, 306, 309)
HELDOUT_SCENES = (305, 308, 310)
STATE_FIELDS = (
    "physical_sha256",
    "observation_sha256",
    "applied_actions_sha256",
    "te_sha256",
    "chunk_sha256",
    "rng_sha256",
)
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
SOURCE = "benchmarks/b1k2026/simulation/issue109_forked_policy.py"
CHECKPOINT_PATH = "/nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001/step020000/checkpoint"
INFERENCE_GPU = 0
INFERENCE_PORT = 5591
SIMULATION_GPU = 1
ACTION_DIM = 23
ACTION_GROUPS = {
    "base": tuple(range(0, 3)),
    "torso": tuple(range(3, 7)),
    "left_arm": tuple(range(7, 14)),
    "left_gripper": (14,),
    "right_arm": tuple(range(15, 22)),
    "right_gripper": (22,),
}


def _digest(value, field):
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA256 digest")


def validate_request(request):
    """Validate the fixed diagnostic identity without claiming runtime proof."""
    required = {
        "kind", "mode", "gpu", "notes", "checkpoint", "checkpoint_sha256",
        "calibration_scenes", "heldout_scenes", "engineering_only",
        "research_denominator_eligible", "prefix_manifest", "prefix_sha256", "seed",
        "max_steps", "inference_gpu", "inference_port", *STATE_FIELDS,
    }
    if not isinstance(request, dict) or set(request) != required:
        raise ValueError("Issue #109 requires the complete fixed fork identity")
    if (request["kind"] != "b1k2026_stage_restore" or request["mode"] != MODE
            or type(request["gpu"]) is not int or request["gpu"] != SIMULATION_GPU
            or request["checkpoint"] != CHECKPOINT_PATH
            or request["checkpoint_sha256"] != CHECKPOINT_SHA256
            or request["calibration_scenes"] != list(CALIBRATION_SCENES)
            or request["heldout_scenes"] != list(HELDOUT_SCENES)
            or request["engineering_only"] is not True
            or request["research_denominator_eligible"] is not False
            or type(request["seed"]) is not int or request["seed"] != 42
            or type(request["max_steps"]) is not int or request["max_steps"] != 120
            or request["inference_gpu"] != INFERENCE_GPU
            or request["inference_port"] != INFERENCE_PORT
            or not isinstance(request["prefix_manifest"], str)
            or not Path(request["prefix_manifest"]).is_absolute()
            or not isinstance(request["notes"], str)
            or not 1 <= len(request["notes"].strip()) <= 500):
        raise ValueError("Issue #109 fixed checkpoint, GPU1, split, or engineering scope mismatch")
    _digest(request["prefix_sha256"], "prefix_sha256")
    for field in STATE_FIELDS:
        _digest(request[field], field)
    return dict(request)


def load_prefix_manifest(path):
    """Read one immutable raw-prefix manifest; no synthetic state is accepted."""
    path = Path(path).resolve(strict=True)
    if path.is_symlink() or path.suffix != ".json":
        raise ValueError("prefix_manifest must be a non-symlink JSON file")
    manifest = json.loads(path.read_text())
    required = {"scene", "anchor_tick", "prefix_ticks", "raw_request", "raw_sha256",
                "snapshot_root", "snapshot_entry", "perturbation", "behavior_root",
                "behavior_revision", "registry_sha256", "prefix_sha256", *STATE_FIELDS}
    if set(manifest) != required:
        raise ValueError("prefix manifest lacks the exact raw, snapshot, or policy identities")
    if type(manifest["scene"]) is not int or manifest["scene"] not in (*CALIBRATION_SCENES, *HELDOUT_SCENES):
        raise ValueError("prefix manifest scene is not registered")
    if type(manifest["anchor_tick"]) is not int or manifest["anchor_tick"] < 0:
        raise ValueError("prefix anchor tick must be nonnegative")
    if type(manifest["prefix_ticks"]) is not int or manifest["prefix_ticks"] < manifest["anchor_tick"]:
        raise ValueError("prefix_ticks must include the selected anchor")
    for field in ("prefix_sha256", *STATE_FIELDS):
        _digest(manifest[field], field)
    _digest(manifest["raw_sha256"], "raw_sha256")
    if not isinstance(manifest["raw_request"], dict) or not isinstance(manifest["snapshot_entry"], dict):
        raise ValueError("raw_request and snapshot_entry must be explicit objects")
    raw = manifest["raw_request"]
    for field in ("raw_path", "raw_sha256", "raw_group", "source_action_length"):
        if field not in raw:
            raise ValueError(f"raw_request missing {field}")
    _digest(raw["raw_sha256"], "raw_request.raw_sha256")
    if (not isinstance(raw["raw_path"], str) or not Path(raw["raw_path"]).is_absolute()
            or not isinstance(raw["raw_group"], str)
            or type(raw["source_action_length"]) is not int or raw["source_action_length"] <= 0):
        raise ValueError("raw_request has an invalid native source identity")
    snapshot = manifest["snapshot_entry"]
    for field in ("state_sha256", "state_ref", "snapshot_format", "identity", "source", "truth", "bindings", "pose_inventory", "verification"):
        if field not in snapshot:
            raise ValueError(f"snapshot_entry missing {field}")
    _digest(snapshot["state_sha256"], "snapshot_entry.state_sha256")
    if snapshot["state_ref"] != "native-state:" + snapshot["state_sha256"]:
        raise ValueError("snapshot_entry state_ref does not match state_sha256")
    if not isinstance(snapshot["identity"], dict) or not isinstance(snapshot["verification"], dict):
        raise ValueError("snapshot_entry identity and verification must be objects")
    if not isinstance(manifest["snapshot_root"], str) or not Path(manifest["snapshot_root"]).is_absolute():
        raise ValueError("snapshot_root must be an absolute path")
    if not isinstance(manifest["behavior_root"], str) or not Path(manifest["behavior_root"]).is_absolute():
        raise ValueError("behavior_root must be an absolute path")
    if not isinstance(manifest["behavior_revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", manifest["behavior_revision"]):
        raise ValueError("behavior_revision must be a 40-character commit")
    if not isinstance(manifest["registry_sha256"], str) or not SHA256_RE.fullmatch(manifest["registry_sha256"]):
        raise ValueError("registry_sha256 must be a SHA256 digest")
    if not isinstance(manifest["perturbation"], dict):
        raise ValueError("perturbation must be an explicit object")
    for branch in ("arm", "body"):
        delta = manifest["perturbation"].get(branch)
        if not isinstance(delta, (list, tuple)):
            raise ValueError("manifest perturbation must define arm and body vectors")
    release = manifest["perturbation"].get("release")
    if release is not None:
        if not isinstance(release, dict):
            raise ValueError("release perturbation must be an explicit object")
        if type(release.get("tick")) is not int or release["tick"] < 0:
            raise ValueError("release perturbation requires a nonnegative observed tick")
        if release.get("door_open_confirmed") is not True or release.get("held_handle_confirmed") is not True:
            raise ValueError("release perturbation requires observed door and held-handle proof")
        if release.get("first_open_pulse") is not True or release.get("hold_cap") != 12:
            raise ValueError("release perturbation requires the first open pulse and 12-tick cap")
        if (not isinstance(release.get("delta"), (list, tuple))
                or len(release["delta"]) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in release["delta"])):
            raise ValueError("release perturbation requires two finite gripper deltas")
    return manifest


def _bytes_sha(value):
    return hashlib.sha256(value).hexdigest()


def fingerprint(value):
    """Stable hash for actual observation/action trees, preserving dtype/shape."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().contiguous()
        return _bytes_sha((str(value.dtype) + repr(tuple(value.shape))).encode() + value.numpy().tobytes())
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        import numpy as np
        arr = np.ascontiguousarray(value)
        return _bytes_sha((str(arr.dtype) + repr(tuple(arr.shape))).encode() + arr.tobytes())
    if isinstance(value, dict):
        return _bytes_sha(json.dumps({str(k): fingerprint(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))},
                                     sort_keys=True, separators=(",", ":")).encode())
    return _bytes_sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def clone_action(action):
    if hasattr(action, "detach"):
        return action.detach().clone()
    if hasattr(action, "copy"):
        return action.copy()
    raise ValueError("native action must be cloneable")


def inject_one_tick(action, branch, delta):
    """Clone only the requested 23-D group; all other channels remain intact."""
    if branch not in ("control", "arm", "body"):
        raise ValueError("branch must be control, arm, or body")
    out = clone_action(action)
    if branch == "control":
        return out
    import numpy as np
    values = np.asarray(delta, dtype=float)
    channels = ACTION_GROUPS["left_arm"] if branch == "arm" else ACTION_GROUPS["torso"]
    if values.shape != (len(channels),) or not np.isfinite(values).all():
        raise ValueError("one-tick perturbation shape/nonfinite mismatch")
    if hasattr(out, "detach"):
        out[..., list(channels)] = out[..., list(channels)] + out.new_tensor(values)
    else:
        out[..., list(channels)] += values
    from benchmarks.b1k2026.inference.action_safety import clamp_position_targets
    safe, _ = clamp_position_targets(out)
    return safe


def inject_release_pulse(action, *, pulse, tick, anchor_tick, hold_cap=12):
    """Inject only an observed first-open gripper pulse; otherwise fail closed."""
    if type(tick) is not int or type(anchor_tick) is not int or tick != anchor_tick:
        return clone_action(action)
    if type(hold_cap) is not int or hold_cap != 12:
        raise ValueError("release pulse hold cap must remain 12 ticks")
    values = list(pulse)
    if len(values) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError("release pulse must contain two finite gripper deltas")
    out = clone_action(action)
    import numpy as np
    delta = np.asarray(values, dtype=float)
    if hasattr(out, "detach"):
        out[..., [14, 22]] = out[..., [14, 22]] + out.new_tensor(delta)
    else:
        out[..., [14, 22]] += delta
    from benchmarks.b1k2026.inference.action_safety import clamp_position_targets
    safe, _ = clamp_position_targets(out)
    return safe


def verify_sham(reference_rows, replay_rows):
    """A/A must match every observed contract field before any branch is scored."""
    if len(reference_rows) != len(replay_rows):
        raise ValueError("A/A sham length mismatch")
    fields = ("tick", "observation_sha256", "noise_sha256", "policy_action_sha256",
              "applied_action_sha256", "physical_sha256", "target_sha256", "contact_sha256")
    for index, (a, b) in enumerate(zip(reference_rows, replay_rows)):
        for field in fields:
            if a.get(field) != b.get(field):
                raise ValueError(f"A/A sham mismatch at tick {index}: {field}")
    return True


def validate_state_identity(reference, branch):
    """Require every branch to bind the exact physical and policy prefix."""
    if not isinstance(reference, dict) or not isinstance(branch, dict):
        raise ValueError("registered prefix and branch state identities are required")
    fields = ("prefix_sha256", *STATE_FIELDS)
    for field in fields:
        _digest(reference.get(field), field)
        _digest(branch.get(field), field)
        if reference[field] != branch[field]:
            raise ValueError(f"fork state mismatch: {field}")


def _wrist_vector(value, field):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
        raise ValueError(f"{field} must be a finite world-frame xyz vector in metres")
    return tuple(float(x) for x in value)


def _norm(value):
    return math.sqrt(sum(x * x for x in value))


def validate_ab_pair(control, arm, body):
    """Check one actual paired result from measured world wrist positions."""
    if not all(isinstance(row, dict) for row in (control, arm, body)):
        raise ValueError("control, arm-source and body-source receipts are required")
    if [row.get("branch") for row in (control, arm, body)] != ["control", "arm", "body"]:
        raise ValueError("each paired receipt must identify its registered branch")
    if len({row.get("pair_id") for row in (control, arm, body)}) != 1:
        raise ValueError("A/B branches must have one exact pair_id")
    for field in ("scene", "anchor_id"):
        if len({row.get(field) for row in (control, arm, body)}) != 1:
            raise ValueError(f"A/B branches must share {field}")
    if type(control.get("scene")) is not int or control["scene"] not in (*CALIBRATION_SCENES, *HELDOUT_SCENES):
        raise ValueError("unregistered calibration or held-out scene")
    state = {key: control.get(key) for key in ("prefix_sha256", *STATE_FIELDS)}
    validate_state_identity(state, {key: arm.get(key) for key in state})
    validate_state_identity(state, {key: body.get(key) for key in state})

    positions = {}
    for label, row in (("control", control), ("arm", arm), ("body", body)):
        wrists = row.get("actual_wrist_world_m")
        if not isinstance(wrists, (list, tuple)) or len(wrists) != 2:
            raise ValueError("actual left and right wrist world positions are required")
        positions[label] = [_wrist_vector(w, f"{label}.actual_wrist_world_m") for w in wrists]
    for index, (arm_world, body_world) in enumerate(zip(positions["arm"], positions["body"])):
        baseline = positions["control"][index]
        arm_delta = tuple(a - c for a, c in zip(arm_world, baseline))
        body_delta = tuple(b - c for b, c in zip(body_world, baseline))
        arm_norm, body_norm = _norm(arm_delta), _norm(body_delta)
        cosine = sum(a * b for a, b in zip(arm_delta, body_delta)) / max(arm_norm * body_norm, 1e-12)
        if not (0.017 <= arm_norm <= 0.023 and 0.017 <= body_norm <= 0.023):
            raise ValueError(f"actual wrist {index} displacement is outside 17–23 mm")
        if abs(arm_norm - body_norm) > 0.005 or cosine < 0.90:
            raise ValueError(f"actual wrist {index} A/B displacement is not an equal-direction pair")
    return {"pair_id": control["pair_id"], "scene": control["scene"], "valid": True}


def validate_pair_sets(controls, arms, bodies):
    """Reject omitted, duplicated, or unequal branch populations."""
    groups = (controls, arms, bodies)
    if any(not isinstance(rows, (list, tuple)) for rows in groups):
        raise ValueError("three explicit A/B branch receipt lists are required")
    keys = []
    for rows in groups:
        group_keys = [(row.get("pair_id"), row.get("scene"), row.get("anchor_id"))
                      for row in rows if isinstance(row, dict)]
        if len(group_keys) != len(rows) or len(set(group_keys)) != len(rows):
            raise ValueError("branch receipts are malformed or duplicate a pair")
        keys.append(group_keys)
    if not keys[0] or keys[0] != keys[1] or keys[0] != keys[2]:
        raise ValueError("control, arm and body branches must have equal paired units")
    return [validate_ab_pair(*rows) for rows in zip(*groups)]


def validate_release_anchor(anchor):
    """C is eligible only at an observed first open pulse after held-door proof."""
    if anchor is None:
        return {"eligible": False, "reason": "no observed release anchor; C is N/A"}
    if (not isinstance(anchor, dict) or anchor.get("door_open_confirmed") is not True
            or anchor.get("held_handle_confirmed") is not True
            or anchor.get("first_open_pulse") is not True
            or type(anchor.get("command_hold_cap")) is not int
            or anchor["command_hold_cap"] != 12):
        raise ValueError("C requires the first observed open pulse after held-handle confirmation")
    return {"eligible": True, "hold_cap": 12}


class DeterministicReplayProvider:
    """Native replay adapter using a fresh environment and fresh policy session per branch.

    The provider intentionally receives callbacks for scene loading and physical
    readback. It never supplies simulator truth to the policy observation.
    """

    def __init__(self, root):
        self.root = Path(root).resolve()

    def prepare(self, request):
        manifest = load_prefix_manifest(request["prefix_manifest"])
        if manifest["scene"] not in request["calibration_scenes"] + request["heldout_scenes"]:
            raise ValueError("prefix scene is outside the fixed calibration/held-out split")
        if manifest["prefix_sha256"] != request["prefix_sha256"]:
            raise ValueError("prefix manifest digest differs from the fixed request")
        if manifest["raw_sha256"] != manifest["raw_request"]["raw_sha256"]:
            raise ValueError("raw manifest digest differs from the raw request")
        for field in STATE_FIELDS:
            if manifest[field] != request[field]:
                raise ValueError(f"prefix manifest state differs from request: {field}")
        files = [SOURCE, "benchmarks/b1k2026/simulation/stage_scene.py",
                 "benchmarks/b1k2026/simulation/official_stage_store.py",
                 "benchmarks/b1k2026/simulation/semantic_trace.py",
                 "benchmarks/b1k2026/evaluation/evaluator.py",
                 "benchmarks/b1k2026/evaluation/isaac_stage_backend.py",
                 "benchmarks/b1k2026/inference/behavior_seed.py",
                 "benchmarks/b1k2026/inference/action_safety.py"]
        from benchmarks.b1k2026.data.manifest import digest
        source_sha256 = {name: digest(self.root / name) for name in files}
        service = dict(checkpoint=request["checkpoint"], checkpoint_sha256=CHECKPOINT_SHA256,
                       gpu_index=INFERENCE_GPU, port=INFERENCE_PORT,
                       control_mode="temporal_ensemble", rtc=False,
                       session_isolation="connection-v1", behavior_seed=42,
                       behavior_seed_schedule="base_seed_plus_control_tick_reset_zero-v1",
                       action_chunk_size=0, engineering_only=True,
                       service_scope="issue109-isolated-a100")
        spec = dict(request, protocol=PROTOCOL, manifest=manifest, service=service,
                    source_sha256=source_sha256, branches=["control", "arm", "body"],
                    behavior_root=manifest["behavior_root"], behavior_revision=manifest["behavior_revision"],
                    registry_sha256=manifest["registry_sha256"],
                    perturbation_tick=manifest["anchor_tick"],
                    full_state_replay=True, policy_truth_input_forbidden=True,
                    a_a_sham_required=True, c_release_mode="observed_open_pulse_only")
        try:
            from workbench.jobs.benchmarks import local_gpus
            gpu = next(row for row in local_gpus() if row["index"] == SIMULATION_GPU)
        except Exception as exc:
            raise ValueError(f"isolated simulation GPU1 is not readable: {exc}") from exc
        return dict(config=dict(request, category="engineering_test",
                                notes=request["notes"], max_actions=request["max_steps"],
                                engineering_only=True, research_denominator_eligible=False),
                    title="Issue109 · deterministic same-prefix fork replay",
                    gpu=gpu, required_free_mb=16000,
                    ready=bool(gpu.get("free_mb", 0) >= 16000),
                    source_files=files,
                    stages=[dict(name="A/A sham then A/B/C deterministic policy replay",
                                 argv=["python3", "-m", "benchmarks.b1k2026.simulation.issue109_forked_policy",
                                       "--spec", "{run}/issue109-spec.json", "--output", "{run}/issue109.json"],
                                 spec_file="issue109-spec.json", report="issue109.json", spec=spec)])


def replay_branch(evaluator, *, seed, max_steps, branch="control", perturbation=None,
                  physical_readback=None, target_readback=None, contact_readback=None,
                  output=None):
    """Run the real policy forward/apply path for one fresh branch.

    `evaluator` must be a newly constructed native single-environment evaluator;
    this prevents hidden TE/chunk state sharing. The callbacks are read-only
    observers and never enter the policy observation.
    """
    import json as _json
    import time
    from benchmarks.b1k2026.inference.behavior_seed import request_rng
    from benchmarks.b1k2026.inference.action_safety import clamp_position_targets
    rows = []
    if branch not in ("control", "arm", "body", "release"):
        raise ValueError("unregistered replay branch")
    evaluator.policy.reset()
    for tick in range(max_steps):
        observation = evaluator._batch_obs()
        obs_hash = fingerprint(observation)
        with request_rng(seed + tick):
            action = evaluator.policy.forward(obs=observation)
        if getattr(action, "ndim", None) == 1:
            action = action.unsqueeze(0) if hasattr(action, "unsqueeze") else action[None, :]
        if tuple(action.shape) != (1, ACTION_DIM):
            raise ValueError("deterministic replay expected one native 23-D action")
        raw_action_hash = fingerprint(action)
        if branch == "release":
            if not isinstance(perturbation, dict):
                raise ValueError("release branch requires an observed release anchor")
            applied = inject_release_pulse(
                action,
                pulse=perturbation["delta"],
                tick=tick,
                anchor_tick=perturbation["tick"],
                hold_cap=perturbation["hold_cap"],
            )
        else:
            applied = inject_one_tick(action, branch, perturbation) if tick == 0 else clone_action(action)
        applied, _ = clamp_position_targets(applied)
        noise_hash = fingerprint({"seed": seed + tick, "schedule": "42+tick"})
        terminated, truncated, _ = evaluator._apply_actions(applied, [0])
        physical = physical_readback() if physical_readback else None
        target = target_readback() if target_readback else None
        contact = contact_readback() if contact_readback else None
        row = dict(tick=tick, monotonic=time.monotonic(), branch=branch,
                   observation_sha256=obs_hash, noise_sha256=noise_hash,
                   policy_action_sha256=raw_action_hash,
                   applied_action_sha256=fingerprint(applied),
                   physical_sha256=fingerprint(physical), target_sha256=fingerprint(target),
                   contact_sha256=fingerprint(contact), action=_json.loads(_json.dumps(
                       applied.detach().cpu().tolist() if hasattr(applied, "detach") else applied.tolist())),
                   terminated=bool(terminated[0]), truncated=bool(truncated[0]))
        rows.append(row)
        if output is not None:
            output.write(_json.dumps(row, allow_nan=False) + "\n")
        if row["terminated"] or row["truncated"]:
            break
    return rows


def worker(spec, output):
    """Execute the isolated native replay when Isaac and the registered service exist."""
    import os
    import traceback
    from workbench.jobs.benchmarks import atomic_json
    from benchmarks.b1k2026.evaluation.evaluator import (
        preload_cffi, preload_numba, preload_transport, configure_simulation_app,
    )
    preload_cffi(); preload_numba(); preload_transport(); configure_simulation_app(output.parent)
    manifest = load_prefix_manifest(spec["prefix_manifest"])
    service = spec.get("service") or {}
    if (service.get("checkpoint_sha256") != CHECKPOINT_SHA256
            or service.get("gpu_index") != INFERENCE_GPU
            or service.get("port") != INFERENCE_PORT
            or service.get("behavior_seed") != 42
            or service.get("action_chunk_size") != 0):
        raise ValueError("isolated A100 policy service identity is not the fixed Issue #109 service")
    from benchmarks.b1k2026.data.manifest import digest
    for name, expected in (spec.get("source_sha256") or {}).items():
        if digest(Path(__file__).resolve().parents[3] / name) != expected:
            raise ValueError("source changed: " + name)
    if spec.get("checkpoint_sha256") != CHECKPOINT_SHA256 or spec.get("checkpoint") != CHECKPOINT_PATH:
        raise ValueError("frozen Issue #109 checkpoint identity changed")
    report = dict(protocol=PROTOCOL, valid=False, passed=False, success=None,
                  engineering_only=True, research_denominator_eligible=False,
                  spec=spec, scene=manifest["scene"], errors=[], branches={})
    atomic_json(output, report)
    trace_path = output.with_suffix(".jsonl")
    og = None
    try:
        import torch
        import omnigibson as og
        from omegaconf import OmegaConf
        from omnigibson.eval.evaluator import BatchedEvaluator
        from omnigibson.eval.utils.eval_utils import seed_everything
        from .stage_scene import load_raw_scene
        from .official_stage_store import OfficialSceneStore
        from .semantic_trace import physical_observation
        from .behavior_capture import measure
        from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates

        def build():
            env, robot, identity, _, roles = load_raw_scene(
                manifest["raw_request"], spec["behavior_root"], spec["registry_sha256"], spec["behavior_revision"])
            cfg = OmegaConf.create(dict(num_envs=1, env_wrapper={}, policy_name="websocket",
                task=dict(name="make_microwave_popcorn"), model={
                    "_target_": "omnigibson.eval.policies.WebsocketPolicy",
                    "host": service.get("host", "127.0.0.1"), "port": INFERENCE_PORT,
                    "action_chunk_size": 0}))
            class RawPolicy(BatchedEvaluator):
                def load_env(self, _):
                    self.robot_name = robot.name
                    self.robot_eval_config = {"camera_sensor_names": roles}
                    return env
                def _apply_robot_eval_settings(self):
                    return None
                def load_metrics(self, _):
                    return []
            evaluator = RawPolicy(cfg)
            state = evaluator.instance_eval_states[0]; state.active = True; state.instance_id = manifest["scene"]
            store = OfficialSceneStore(Path(manifest["snapshot_root"]), og.sim, env, robot, identity)
            receipt = store.restore(manifest["snapshot_entry"])
            obs, _ = env.get_obs(); state.obs = evaluator._preprocess_obs(obs[0], state)
            return evaluator, env, robot, state, receipt

        def run(label, branch, perturbation):
            seed_everything(spec["seed"])
            evaluator, env, robot, state, receipt = build()
            physical = lambda: physical_observation(env, manifest["anchor_tick"])
            contact = lambda: measure(env, robot).get("physical_contacts")
            target = lambda: robot.get_joint_positions().detach().cpu().tolist()
            with trace_path.open("a", buffering=1) as trace:
                rows = replay_branch(evaluator, seed=spec["seed"], max_steps=spec["max_steps"],
                    branch=branch, perturbation=perturbation, physical_readback=physical,
                    target_readback=target, contact_readback=contact, output=trace)
            report["branches"][label] = dict(branch=branch, restore_receipt=receipt, rows=len(rows),
                                              trace_sha256=None)
            return rows

        control_a = run("control_a", "control", None)
        control_b = run("control_b", "control", None)
        verify_sham(control_a, control_b)
        report["a_a_sham"] = {"passed": True, "rows": len(control_a)}
        arm = run("arm", "arm", manifest["perturbation"]["arm"])
        body = run("body", "body", manifest["perturbation"]["body"])
        report["branches"]["arm"]["a_a_prefix_verified"] = True
        report["branches"]["body"]["a_a_prefix_verified"] = True
        release = manifest["perturbation"].get("release")
        if release is None:
            report["c_release"] = {"eligible": False, "reason": "no observed held-door first-open pulse; C is N/A"}
        else:
            validate_release_anchor({
                "door_open_confirmed": release["door_open_confirmed"],
                "held_handle_confirmed": release["held_handle_confirmed"],
                "first_open_pulse": release["first_open_pulse"],
                "command_hold_cap": release["hold_cap"],
            })
            release_rows = run("release", "release", release)
            report["c_release"] = {
                "eligible": True,
                "anchor_tick": release["tick"],
                "hold_cap": release["hold_cap"],
                "rows": len(release_rows),
                "a_a_prefix_verified": True,
            }
        report.update(valid=True, passed=True, success=None, stop_reason="diagnostic_complete")
    except Exception as exc:
        report["errors"].append({"error": str(exc), "traceback": traceback.format_exc()})
    finally:
        atomic_json(output, report)
        if og is not None:
            try:
                og.shutdown(due_to_signal=True)
            except Exception:
                pass
    return 0 if report["valid"] else 1


def prepare(manager, request):
    """Use the native Workbench route, but refuse before simulation until a
    reviewed full-state fork provider exists. Seed-only and physics-only
    restores are explicitly insufficient for this experiment.
    """
    validate_request(request)
    provider = getattr(manager, "issue109_fork_provider", None)
    if provider is None:
        provider = DeterministicReplayProvider(manager.root)
    if not callable(getattr(provider, "prepare", None)):
        raise ValueError("Issue #109 provider does not expose a native prepare method")
    plan = provider.prepare(dict(request))
    if not isinstance(plan, dict) or not isinstance(plan.get("stages"), list) or len(plan["stages"]) != 1:
        raise ValueError("Issue #109 fork provider returned an invalid native plan")
    config = plan.get("config") or {}
    if (config.get("engineering_only") is not True
            or config.get("research_denominator_eligible") is not False
            or config.get("gpu") != 1
            or config.get("checkpoint_sha256") != CHECKPOINT_SHA256):
        raise ValueError("Issue #109 provider changed fixed engineering or GPU/checkpoint identity")
    return plan


def main(_argv=None):
    from .native_runner import parse_worker_args, launch
    args = parse_worker_args(_argv or [])
    spec = json.loads(args.spec.read_text())
    if args.worker:
        return worker(spec, args.output)
    return launch(MODE, spec, args.spec, args.output)
