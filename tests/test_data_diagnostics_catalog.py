import json
from pathlib import Path

import pytest

from workbench.resources.data_diagnostics import SCHEMA, catalog


def write_report(root: Path, report_id: str, *, task_id: int = 40, ready: bool = True):
    directory = root / "Output/B1k2026/engineering/behavior-diagnostics" / report_id
    directory.mkdir(parents=True)
    value = {
        "schema": SCHEMA,
        "report_id": report_id,
        "generated_at": "2026-12-11T04:00:00+00:00",
        "task_id": task_id,
        "task_name": "make_microwave_popcorn",
        "status": "complete",
        "dataset": {"name": "B1K-2026 Task40", "version": "v0.0"},
        "stages": [{"stage_id": "move", "label": "接近目标"}],
        "target_spatial": {"availability": "verified", "episode_count": 3},
        "robot_state": {"dimension": 61, "groups": []},
        "pairing": {
            "thresholds": [{"threshold_m": 0.05, "pair_count": 2}],
            "candidate_frame_index": [
                {"episode_id": 8000, "frame_index": 12, "stage_id": "move"}
            ],
        },
        "expert_action": {"availability": "missing"},
        "state_only": {"availability": "missing"},
        "training": {"ready": ready, "blockers": []},
        "inputs": [{"path": "manifest.json", "sha256": "a" * 64}],
        "gaps": [{"code": "state_only", "message": "缺少真实对照", "blocking": True}],
    }
    (directory / "summary.json").write_text(json.dumps(value), encoding="utf-8")
    return directory / "summary.json"


def test_empty_uses_path_without_inventing_values(tmp_path):
    result = catalog(tmp_path)
    assert result["available"] is False
    assert result["reports"] == []
    assert "尚无" in result["reason"]
    assert result["execution"]["available"] is False


def test_report_selection_and_training_is_not_authorized(tmp_path):
    write_report(tmp_path, "pairing-data-audit-20261210")
    write_report(tmp_path, "pairing-data-audit-20261211")
    result = catalog(tmp_path, 40)
    assert result["available"] is True
    assert result["report_id"] == "pairing-data-audit-20261211"
    assert result["stages"][0] == {"stage_id": "move", "label": "接近目标"}
    assert result["training"]["reported_ready"] is True
    assert result["training"]["ready"] is False
    assert result["training"]["blockers"] == ["缺少真实对照"]
    assert result["report_sha256"]
    older = catalog(tmp_path, 40, "pairing-data-audit-20261210")
    assert older["report_id"] == "pairing-data-audit-20261210"


def test_task_and_report_identity_are_enforced(tmp_path):
    write_report(tmp_path, "pairing-data-audit-20261211", task_id=39)
    assert catalog(tmp_path, 40)["available"] is False
    assert catalog(tmp_path, 39)["available"] is True
    with pytest.raises(ValueError, match="未知"):
        catalog(tmp_path, 40, "../summary.json")
    with pytest.raises(ValueError, match="找不到"):
        catalog(tmp_path, 39, "pairing-data-audit-20990101")


def test_symlinked_report_directory_and_file_are_rejected(tmp_path):
    real = tmp_path / "outside"
    real.mkdir()
    write_report(real, "pairing-data-audit-20261211")
    root = tmp_path / "Output/B1k2026/engineering/behavior-diagnostics"
    root.mkdir(parents=True)
    (root / "pairing-data-audit-20261211").symlink_to(
        real / "Output/B1k2026/engineering/behavior-diagnostics/pairing-data-audit-20261211",
        target_is_directory=True,
    )
    result = catalog(tmp_path, 40)
    assert result["available"] is False
    assert result["rejected_reports"] == 1


def test_symlinked_registered_root_is_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    registered = tmp_path / "Output/B1k2026/engineering"
    registered.mkdir(parents=True)
    (registered / "behavior-diagnostics").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="软链接"):
        catalog(tmp_path, 40)


def test_malformed_and_oversized_reports_do_not_break_catalog(tmp_path):
    directory = (
        tmp_path
        / "Output/B1k2026/engineering/behavior-diagnostics/pairing-data-audit-20261211"
    )
    directory.mkdir(parents=True)
    (directory / "summary.json").write_text("{", encoding="utf-8")
    result = catalog(tmp_path, 40)
    assert result["available"] is False
    assert result["rejected_reports"] == 1


def test_published_pairing_audit_schema_is_adapted_without_inventing_target(tmp_path):
    report_id = "pairing-data-audit-20261211"
    directory = (
        tmp_path
        / "Output/B1k2026/engineering/behavior-diagnostics"
        / report_id
    )
    directory.mkdir(parents=True)
    value = {
        "schema_version": 1,
        "request_id": "data-vision-pair-audit-20261211-1120",
        "classification": {"category": "engineering"},
        "inputs": {
            "generated_at": "2026-12-11T11:20:00+08:00",
            "dataset_root": "/datasets/task40",
            "data_manifest_source": "manifest.json",
            "data_manifest_sha256": "a" * 64,
            "registry_file_sha256": "b" * 64,
            "registry_canonical_sha256": "c" * 64,
            "audit_file_sha256": "d" * 64,
            "processor_config_sha256": "e" * 64,
            "processor_statistics_sha256": "f" * 64,
            "geometry_manifest_sha256": "1" * 64,
            "source_parquet_sha256": {},
            "code_sha256": "2" * 64,
        },
        "stage_ids": {"move_to_popcorn": "task040_ab4451098817"},
        "stage_counts": {
            "move_episodes": 200,
            "move_samples": 800,
            "pick_episodes": 0,
            "pick_preclose_samples": 0,
            "train_episodes": 180,
            "validation_episodes": 20,
        },
        "state_normalization": {
            "selected_state_dim": 2,
            "state_groups": {"right_arm": [0, 2]},
        },
        "state_distributions": {
            "move_to_popcorn": {
                "train": {
                    "samples": 720,
                    "groups": {
                        "right_arm": {"min": [-1], "q50": [0], "max": [1]}
                    },
                },
                "validation": {"samples": 80, "groups": {}},
            }
        },
        "pairing": {
            "move_to_popcorn": {
                "pairs": [{"episode_a": 1, "episode_b": 2}],
                "threshold_sensitivity": {
                    "strict": {
                        "thresholds": {"arm_rms_rad": 0.1},
                        "episodes_with_pair": 200,
                        "passing_pairs": 1,
                        "coverage": 0.5,
                    }
                },
            }
        },
        "expert_future": {
            "target_position_gap": {
                "available": False,
                "reason": (
                    "no explicit popcorn_bag pose or goal field "
                    "in source annotations/HDF5"
                ),
            }
        },
        "state_only_models": {
            "move_to_popcorn": {
                "available": True,
                "train_episodes": 180,
                "validation_episodes": 20,
                "deployment_inputs_exclude_target_pose_and_stage_label": True,
                "metrics": {
                    "state_mlp": {
                        "action_group_errors": {
                            "right_arm": {"mae": 0.1, "rmse": 0.2}
                        },
                        "fk": {
                            "expert_motion": {
                                "right": {
                                    "16": {
                                        "displacement_m": {"q50": 0.02, "q95": 0.05},
                                        "orientation_change_deg": {"q50": 1.5},
                                    }
                                }
                            }
                        },
                    }
                },
            }
        },
        "visual_index": [
            {
                "stage": "move_to_popcorn",
                "pair_role": "nearest",
                "episode_id": 8000,
                "split": "train",
                "local_frame": 12,
                "cameras": {"head": {}, "left_wrist": {}, "right_wrist": {}},
            }
        ],
        "training_sufficiency": {
            "sufficient_for_state_only_action_baseline": True,
            "sufficient_for_target_conditioned_pair_training": False,
            "missing_for_target_conditioned_pair_training": ["object pose"],
            "summary": "state-only baseline only",
        },
        "contact_boundaries": {
            "limitation": "gripper transition is a proxy"
        },
    }
    path = directory / "pairing-data-audit.json"
    path.write_text(json.dumps(value), encoding="utf-8")

    result = catalog(tmp_path, 40)
    assert result["available"] is True
    assert result["report_id"] == report_id
    assert result["reports"][0]["task_id"] == 40
    assert result["reports"][0]["generated_at"] == "2026-12-11T11:20:00+08:00"
    assert result["stages"][0]["label"] == "接近爆米花袋"
    assert result["target_spatial"]["availability"] == "missing"
    assert result["target_spatial"]["position_distribution"] == {}
    assert result["target_spatial"]["gaps"] == [
        "原始注解和 HDF5 没有 popcorn_bag 位姿或目标字段"
    ]
    assert result["stage_analysis"]["move_to_popcorn"]["robot_state"]["groups"][0]["dimension"] == 2
    assert result["stage_analysis"]["move_to_popcorn"]["pairing"]["thresholds"][0]["pair_count"] == 1
    assert result["stage_analysis"]["move_to_popcorn"]["state_only"]["models"][0]["label"] == "state-only MLP"
    assert result["training"]["reported_ready"] is False
    assert result["training"]["ready"] is False
