import numpy as np
import pytest

from workbench.artifacts.grouped_offline_screen import (
    decode_groups, dedupe, group_timeline, paired_execution_seed,
    validate_decoder_contract,
)


def timeline(events, coverage=None):
    return {"events": events, "coverage": coverage or {}, "first_observed_event_id": "E0001"}


def event(kind, confidence="observed", severity="error", start=5, end=8):
    return dict(event_id="E0001", kind=kind, category="motion", confidence=confidence,
                severity=severity, start_tick=start, end_tick=end, evidence={})


def test_groups_preserve_observed_candidate_and_anchor_indices():
    result = group_timeline(timeline([
        event("tracking_stall", start=5, end=8),
        event("tracking_lag", confidence="candidate", start=10, end=12),
    ], {"joint_limit": 1}), range(0, 20))
    assert [x["kind"] for x in result["observed"]] == ["tracking_stall"]
    assert result["observed"][0]["before_tick"] == 4
    assert result["observed"][0]["after_tick"] == 9
    assert result["candidate"][0]["confidence"] == "candidate"
    assert any(x["kind"] == "joint_command_limit" for x in result["unknown"])


def test_decode_groups_rejects_nan_but_allows_saturation():
    decoded = {name: np.zeros((16, width), dtype=np.float32) for name, width in {
        "left_arm": 7, "right_arm": 7, "torso": 4}.items()}
    decoded["left_arm"][0, 0] = 1.0
    result = decode_groups(decoded)
    assert result["left_arm"]["saturated_channels"] is None
    assert result["left_arm"]["risk_hints"] == ["saturation_not_measured_from_physical_decode"]
    decoded["torso"][0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid decoded action interface"):
        decode_groups(decoded)


def test_dedupe_is_by_job_and_episode_not_instance_or_seed():
    a = {"dedupe_key": ["job", "native:env01/json/a.json"], "value": 1}
    b = {"dedupe_key": ["job", "native:env01/json/a.json"], "value": 2}
    c = {"dedupe_key": ["job", "native:env02/json/a.json"], "value": 3}
    assert dedupe([a, b, c]) == [a, c]


def test_native_decoder_contract_is_fail_closed_on_identity_or_processor_gap():
    contract = {
        "schema": "gr00t-n1.7-r1pro-native-v1",
        "checkpoint_sha256": "a" * 64,
        "process_input_verified": True,
        "processor_verified": True,
        "state_delta_indices": [0],
        "action_delta_indices": list(range(16)),
        "language_key_count": 1,
        "model_identity_verified": True,
        "action_shape": [1, 16, 23],
        "action_decode": "official_processor_decode_action",
        "relative_reference": "last_observed_state_frame",
    }
    assert validate_decoder_contract(contract, checkpoint_sha256="a" * 64)["schema"].startswith("gr00t")
    with pytest.raises(ValueError, match="checkpoint identity"):
        validate_decoder_contract(contract, checkpoint_sha256="b" * 64)
    with pytest.raises(ValueError, match="processor contract"):
        validate_decoder_contract({**contract, "processor_verified": False}, checkpoint_sha256="a" * 64)


def test_paired_execution_seed_is_stable_and_anchor_specific():
    first = paired_execution_seed("job", "native:episode-a", 10, 0)
    assert first == paired_execution_seed("job", "native:episode-a", 10, 0)
    assert first != paired_execution_seed("job", "native:episode-a", 11, 0)
    assert first != paired_execution_seed("job", "native:episode-b", 10, 0)
