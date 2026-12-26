"""Fail-closed native contract for the Issue #109 paired-policy fork.

This module deliberately does not synthesize a policy state from a seed or a
physical snapshot.  A native state-capture/restore provider must be registered
before a Workbench plan can be prepared; the current runtime has no such
provider, so this entry is discoverable but cannot launch a misleading replay.
"""
from __future__ import annotations

import math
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


def _digest(value, field):
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA256 digest")


def validate_request(request):
    """Validate the fixed diagnostic identity without claiming runtime proof."""
    required = {
        "kind", "mode", "gpu", "notes", "checkpoint_sha256",
        "calibration_scenes", "heldout_scenes", "engineering_only",
        "research_denominator_eligible", "prefix_sha256", *STATE_FIELDS,
    }
    if not isinstance(request, dict) or set(request) != required:
        raise ValueError("Issue #109 requires the complete fixed fork identity")
    if (request["kind"] != "b1k2026_stage_restore" or request["mode"] != MODE
            or type(request["gpu"]) is not int or request["gpu"] != 1
            or request["checkpoint_sha256"] != CHECKPOINT_SHA256
            or request["calibration_scenes"] != list(CALIBRATION_SCENES)
            or request["heldout_scenes"] != list(HELDOUT_SCENES)
            or request["engineering_only"] is not True
            or request["research_denominator_eligible"] is not False
            or not isinstance(request["notes"], str)
            or not 1 <= len(request["notes"].strip()) <= 500):
        raise ValueError("Issue #109 fixed checkpoint, GPU1, split, or engineering scope mismatch")
    _digest(request["prefix_sha256"], "prefix_sha256")
    for field in STATE_FIELDS:
        _digest(request[field], field)
    return dict(request)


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


def prepare(manager, request):
    """Use the native Workbench route, but refuse before simulation until a
    reviewed full-state fork provider exists. Seed-only and physics-only
    restores are explicitly insufficient for this experiment.
    """
    validate_request(request)
    provider = getattr(manager, "issue109_fork_provider", None)
    if provider is None or not callable(getattr(provider, "prepare", None)):
        raise ValueError(
            "Issue #109 blocked: native provider for exact physical/observation/action "
            "plus TE/chunk/RNG snapshot-and-restore is not registered"
        )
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
    raise RuntimeError(
        "Issue #109 cannot launch: prepare must bind a verified full-state fork provider first"
    )
