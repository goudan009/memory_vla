import json

import numpy as np

from benchmarks.b1k2026.diagnostics.data_vision_pair_audit import (
    normalize_state,
    pair_audit,
    physical_deltas,
    stage_ids,
    vector_angle_deg,
)


def test_stage_ids_require_exact_move_and_pick_signatures():
    payload = {
        "stages": [
            {
                "stage_id": "move",
                "signature": json.dumps(
                    {
                        "skill_description": ["move to"],
                        "object_id": [["popcorn_bag_73"]],
                    }
                ),
            },
            {
                "stage_id": "pick",
                "signature": {
                    "skill_description": ["pick up from"],
                    "object_id": [["popcorn_bag_73", "bar_byvbuc_0"]],
                },
            },
        ]
    }
    assert stage_ids(payload) == {"move_to_popcorn": "move", "pick_up_popcorn": "pick"}


def test_state_normalization_uses_actual_group_order_and_clips():
    statistics = {"new_embodiment": {"state": {}}}
    raw = np.zeros(61, dtype=np.float32)
    for key, (a, b) in (
        ("base_qvel", (0, 3)),
        ("torso", (53, 57)),
        ("left_arm", (3, 10)),
        ("left_gripper", (24, 26)),
        ("right_arm", (28, 35)),
        ("right_gripper", (49, 51)),
    ):
        statistics["new_embodiment"]["state"][key] = {
            "q01": [0.0] * (b - a),
            "q99": [1.0] * (b - a),
        }
        raw[a:b] = 2.0
    normalized, outside = normalize_state(raw, statistics)
    assert normalized.shape == (25,)
    assert np.all(normalized == 1.0)
    assert outside == 1.0


def test_pairing_never_selects_same_episode():
    def sample(episode, value):
        raw = np.zeros(61, dtype=np.float32)
        raw[:3] = value
        return {"stage": "move_to_popcorn", "episode_id": episode, "split": "train", "raw_state": raw}

    samples = [sample(1, 0.0), sample(2, 0.1), sample(3, 1.0)]
    normalized = [np.array([0.0, 0.0]), np.array([0.1, 0.0]), np.array([1.0, 0.0])]
    result = pair_audit(samples, normalized)["move_to_popcorn"]["pairs"]
    assert {row["episode_a"]: row["episode_b"] for row in result} == {1: 2, 2: 1, 3: 2}
    assert all(row["episode_a"] != row["episode_b"] for row in result)


def test_physical_deltas_and_vector_angle():
    a = np.zeros(61, dtype=np.float32)
    b = np.zeros(61, dtype=np.float32)
    b[53:57] = 0.2
    delta = physical_deltas(a, b)
    assert abs(delta["torso_rms_rad"] - 0.2) < 1e-7
    assert vector_angle_deg(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])) == 90.0
    assert vector_angle_deg(np.zeros(3), np.ones(3)) is None
