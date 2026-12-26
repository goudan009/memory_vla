"""CPU-only fail-closed contracts for Issue #109; never launches Isaac/GPU."""
from types import SimpleNamespace

import pytest
import numpy as np

from benchmarks.b1k2026.simulation import issue109_forked_policy as fork
from benchmarks.b1k2026.simulation import native_runner, restore_workbench
from workbench.mcp.job_control import _request_config
from workbench.mcp.workbench_client import WorkbenchError


SHA = "a" * 64
MANIFEST = "/tmp/issue109-prefix.json"
REQUEST = {
    "kind": "b1k2026_stage_restore",
    "mode": fork.MODE,
    "gpu": 1,
    "notes": "Issue109 same-prefix fork engineering contract",
    "checkpoint": fork.CHECKPOINT_PATH,
    "checkpoint_sha256": fork.CHECKPOINT_SHA256,
    "calibration_scenes": list(fork.CALIBRATION_SCENES),
    "heldout_scenes": list(fork.HELDOUT_SCENES),
    "engineering_only": True,
    "research_denominator_eligible": False,
    "prefix_manifest": MANIFEST,
    "prefix_sha256": SHA,
    "seed": 42,
    "max_steps": 120,
    "inference_gpu": 0,
    "inference_port": 5591,
    **{field: SHA for field in fork.STATE_FIELDS},
}


def _row(pair_id="pair-1", source="control", *, scene=301, **updates):
    value = {
        "pair_id": pair_id,
        "branch": source,
        "scene": scene,
        "anchor_id": "anchor-A",
        "prefix_sha256": SHA,
        **{field: SHA for field in fork.STATE_FIELDS},
    }
    if source == "control":
        value["actual_wrist_world_m"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    elif source == "arm":
        value["actual_wrist_world_m"] = [[0.020, 0.0, 0.0], [0.0, 0.020, 0.0]]
    elif source == "body":
        value["actual_wrist_world_m"] = [[0.021, 0.0, 0.0], [0.0, 0.021, 0.0]]
    value.update(updates)
    return value


def test_existing_native_preview_contract_accepts_only_fixed_engineering_identity():
    native = _request_config("benchmark", {**REQUEST, "benchmark": "b1k2026", "device": "local"})
    assert native == REQUEST
    assert native["engineering_only"] is True
    assert native["research_denominator_eligible"] is False
    assert native["calibration_scenes"] == [301, 302, 306, 309]
    assert native["heldout_scenes"] == [305, 308, 310]


@pytest.mark.parametrize("changes", [
    {"gpu": 0},
    {"checkpoint_sha256": "b" * 64},
    {"engineering_only": False},
    {"research_denominator_eligible": True},
    {"calibration_scenes": [301, 302, 305, 309]},
    {"heldout_scenes": [305, 308, 309]},
    {"physical_sha256": "not-a-digest"},
])
def test_native_request_rejects_wrong_weight_gpu_prefix_state_or_scope(changes):
    with pytest.raises(WorkbenchError):
        _request_config("benchmark", {**REQUEST, **changes, "benchmark": "b1k2026", "device": "local"})


def test_missing_full_state_provider_fails_before_native_plan_or_gpu_allocation():
    manager = SimpleNamespace(root="/tmp/issue109-test-root")
    with pytest.raises((ValueError, FileNotFoundError)):
        restore_workbench.prepare(manager, REQUEST)


def test_provider_plan_cannot_promote_scientific_denominator_or_change_fixed_identity():
    class Provider:
        def __init__(self, config):
            self.config = config

        def prepare(self, _request):
            return {"config": self.config, "stages": [{"spec": {}}]}

    good = SimpleNamespace(issue109_fork_provider=Provider({
        "engineering_only": True, "research_denominator_eligible": False,
        "gpu": 1, "checkpoint_sha256": fork.CHECKPOINT_SHA256,
    }))
    assert fork.prepare(good, REQUEST)["stages"]
    bad = SimpleNamespace(issue109_fork_provider=Provider({
        "engineering_only": False, "research_denominator_eligible": True,
        "gpu": 1, "checkpoint_sha256": fork.CHECKPOINT_SHA256,
    }))
    with pytest.raises(ValueError, match="changed fixed engineering"):
        fork.prepare(bad, REQUEST)


def test_native_runner_registration_pins_isaac_child_to_gpu1():
    assert native_runner._adapter(fork.MODE) == (1800, "valid", None, 1)
    assert restore_workbench._PREPARERS[fork.MODE] == ("issue109_forked_policy", "prepare", ())


def test_prefix_and_policy_state_must_match_exactly():
    reference = {"prefix_sha256": SHA, **{field: SHA for field in fork.STATE_FIELDS}}
    branch = dict(reference, te_sha256="c" * 64)
    with pytest.raises(ValueError, match="te_sha256"):
        fork.validate_state_identity(reference, branch)


def test_valid_actual_two_wrist_pair_passes_only_with_registered_same_prefix():
    result = fork.validate_ab_pair(_row(), _row(source="arm"), _row(source="body"))
    assert result == {"pair_id": "pair-1", "scene": 301, "valid": True}


def test_unequal_pair_counts_and_duplicate_units_are_rejected():
    control, arm, body = [_row()], [_row(source="arm")], []
    with pytest.raises(ValueError, match="equal paired units"):
        fork.validate_pair_sets(control, arm, body)
    with pytest.raises(ValueError, match="duplicate a pair"):
        fork.validate_pair_sets([_row(), _row()], [_row(source="arm")], [_row(source="body")])


@pytest.mark.parametrize("arm_delta,body_delta", [
    ([[0.016, 0, 0], [0, 0.020, 0]], [[0.020, 0, 0], [0, 0.020, 0]]),
    ([[0.020, 0, 0], [0, 0.020, 0]], [[-0.020, 0, 0], [0, -0.020, 0]]),
])
def test_pair_gate_uses_actual_per_wrist_magnitude_and_direction(arm_delta, body_delta):
    with pytest.raises(ValueError, match="17–23 mm|equal-direction"):
        fork.validate_ab_pair(_row(), _row(source="arm", actual_wrist_world_m=arm_delta),
                              _row(source="body", actual_wrist_world_m=body_delta))


@pytest.mark.parametrize("field", ["prefix_sha256", "physical_sha256", "observation_sha256",
                                   "applied_actions_sha256", "te_sha256", "chunk_sha256", "rng_sha256"])
def test_each_branch_must_bind_every_physical_observation_action_and_policy_state_digest(field):
    control = _row()
    arm = _row(source="arm", **{field: "b" * 64})
    body = _row(source="body")
    with pytest.raises(ValueError, match=field):
        fork.validate_ab_pair(control, arm, body)


def test_c_is_na_without_observed_anchor_and_rejects_synthetic_release_claims():
    assert fork.validate_release_anchor(None) == {
        "eligible": False, "reason": "no observed release anchor; C is N/A"}
    with pytest.raises(ValueError, match="first observed open pulse"):
        fork.validate_release_anchor({"door_open_confirmed": True, "first_open_pulse": True,
                                      "held_handle_confirmed": False, "command_hold_cap": 12})
    assert fork.validate_release_anchor({"door_open_confirmed": True, "held_handle_confirmed": True,
                                         "first_open_pulse": True, "command_hold_cap": 12})["eligible"]


def test_one_tick_injection_clones_only_registered_group_and_applies_canonical_safety():
    action = np.zeros(23, dtype=np.float32)
    action[3:7] = 0.25
    arm = fork.inject_one_tick(action, "arm", np.ones(7, dtype=np.float32) * 0.1)
    assert arm is not action
    np.testing.assert_array_equal(arm[:7], action[:7])
    np.testing.assert_array_equal(arm[14:], action[14:])
    np.testing.assert_array_equal(arm[7:14], np.ones(7, dtype=np.float32) * 0.1)


def test_release_pulse_is_two_grippers_only_and_not_available_without_observed_anchor():
    action = np.zeros(23, dtype=np.float32)
    pulse = fork.inject_release_pulse(action, pulse=[0.2, -0.1], tick=7, anchor_tick=7)
    assert pulse is not action
    np.testing.assert_array_equal(pulse[:14], action[:14])
    np.testing.assert_array_equal(pulse[15:22], action[15:22])
    np.testing.assert_array_equal(pulse[[14, 22]], np.asarray([0.2, -0.1], dtype=np.float32))
    unchanged = fork.inject_release_pulse(action, pulse=[0.2, -0.1], tick=6, anchor_tick=7)
    np.testing.assert_array_equal(unchanged, action)


def test_sham_rejects_observation_noise_action_or_physical_mismatch():
    rows = [{field: "same" for field in ("tick", "observation_sha256", "noise_sha256",
            "policy_action_sha256", "applied_action_sha256", "physical_sha256",
            "target_sha256", "contact_sha256")}]
    assert fork.verify_sham(rows, [dict(rows[0])])
    bad = [dict(rows[0], observation_sha256="different")]
    with pytest.raises(ValueError, match="observation_sha256"):
        fork.verify_sham(rows, bad)


def test_prefix_manifest_is_immutable_and_requires_runtime_identity(tmp_path):
    path = tmp_path / "prefix.json"
    manifest = {
        "scene": 301, "anchor_tick": 10, "prefix_ticks": 10,
        "raw_request": {"raw_path": "/tmp/raw.h5", "raw_sha256": SHA,
                         "raw_group": "data/demo0", "source_action_length": 120},
        "raw_sha256": SHA, "snapshot_root": str(tmp_path),
        "snapshot_entry": {"state_sha256": SHA, "state_ref": "native-state:" + SHA,
                            "snapshot_format": "native-scene-json-v1", "identity": {},
                            "source": {}, "truth": {}, "bindings": {}, "pose_inventory": {},
                            "verification": {}},
        "perturbation": {"arm": [0.1] * 7, "body": [0.1] * 4},
        "behavior_root": str(tmp_path), "behavior_revision": "a" * 40,
        "registry_sha256": SHA, "prefix_sha256": SHA,
        **{field: SHA for field in fork.STATE_FIELDS},
    }
    path.write_text(__import__("json").dumps(manifest))
    assert fork.load_prefix_manifest(path)["scene"] == 301
    path2 = tmp_path / "bad.json"
    path2.write_text(__import__("json").dumps(dict(manifest, behavior_revision="bad")))
    with pytest.raises(ValueError, match="behavior_revision"):
        fork.load_prefix_manifest(path2)


def test_replay_branch_uses_native_forward_and_apply_without_truth_in_observation():
    class Policy:
        def reset(self): self.ticks = 0
        def forward(self, obs):
            self.ticks += 1
            return np.zeros((1, 23), dtype=np.float32)
    class Eval:
        def __init__(self):
            self.policy = Policy(); self.applied = []
        def _batch_obs(self): return {"rgb": np.zeros((1, 2, 2, 3), dtype=np.uint8), "proprio": np.zeros(61)}
        def _apply_actions(self, action, active):
            self.applied.append((action.copy(), list(active)))
            return [False], [False], None
    evaluator = Eval()
    rows = fork.replay_branch(evaluator, seed=42, max_steps=2, branch="control")
    assert len(rows) == 2 and len(evaluator.applied) == 2
    assert all(item[1] == [0] for item in evaluator.applied)
    assert all(row["observation_sha256"] for row in rows)
