import json

from benchmarks.b1k2026.evaluation.paired_visual_audit import audit_many


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(root, checkpoint, *, journal=True, aligned=False):
    unit = "env01-ep8180-f1377-f1840-r001-a01"
    evaluation_root = root / checkpoint / "eval"
    observation_prefix = {"one": "d", "two": "e", "three": "f"}[checkpoint]
    evaluation = {
        "run_id": "run-" + checkpoint,
        "checkpoint_id": "ckpt-" + checkpoint,
        "checkpoint_sha256": "a" * 64,
        "workbench_job_id": "job-" + checkpoint,
        "task_id": 40,
        "task": "make_microwave_popcorn",
        "evaluation_data": {"source_episode_id": 8180, "bundle_sha256": "b" * 64},
        "stage_records": [{
            "unit_id": unit,
            "seed": 42,
            "attempt": 1,
            "state_ref": "native-state:" + "c" * 64,
            "steps": 20,
            "sequence_success": False,
            "stages": [{"status": "failed"}],
        }],
    }
    write(evaluation_root / "evaluation.json", evaluation)
    write(evaluation_root / "job.json", {
        "checkpoint_sha256": "a" * 64,
        "request": {"engineering_only": True},
    })
    if not journal:
        return evaluation_root / "evaluation.json"
    camera = {
        "name": "head",
        "rows": 2,
        "cols": 2,
    }
    mask = {
        "pixels": 2,
        "alignment": "exact" if aligned else None,
        "aligned_pixels": 2 if aligned else None,
        "token_grid_shape": [2, 2] if aligned else None,
        "token_target_coverage": [1, 0, 1, 0] if aligned else None,
    }
    metric = {
        "camera": "head",
        "layer": "dit.02",
        "target_visible": True,
        "target_area": 0.5,
        "target_mass": 0.4,
        "camera_conditioned_mass": 0.4,
        "enrichment": 0.8,
        "peak_hit": 1,
        "peak_target_fraction": 0.5,
    } if aligned else None
    journal_value = {
        "schema": "native-inference-diagnostics-v1",
        "identity": {"checkpoint_sha256": "a" * 64},
        "configuration": {"stride": 1, "max_samples": 2},
        "requested": 2,
        "samples": [
            {
                "control_tick": 0,
                "request_id": str(i) * 64,
                "observation_sha256": (
                    observation_prefix if i == 0 else chr(ord(observation_prefix) + 1)
                ) * 64,
                "capture": {
                    "cameras": [camera],
                    "attention": [{
                        "layer": "dit.02",
                        "query_count": 7,
                        "context_max_error": 0.01,
                        "maps": [{"name": "head", "mass": 0.5, "weights": [.4, .1, .4, .1]}],
                    }],
                    "errors": ["language_attention_unavailable"],
                },
                "target_masks": {
                    "target": "bag",
                    "cameras": {"head": mask},
                    "metrics": [metric] if metric else [],
                },
            }
            for i in range(2)
        ],
    }
    write(
        evaluation_root / "env01" / "diagnostics" / "native" / (unit + ".json"),
        journal_value,
    )
    return evaluation_root / "evaluation.json"


def test_audit_keeps_unaligned_and_missing_native_explicit(tmp_path):
    aligned = fixture(tmp_path / "a", "one", aligned=True)
    unaligned = fixture(tmp_path / "b", "two", aligned=False)
    missing = fixture(tmp_path / "c", "three", journal=False)
    report = audit_many([aligned, unaligned, missing])
    by_id = {row["checkpoint_id"]: row for row in report["checkpoints"]}
    first = by_id["ckpt-one"]["native"]["first_decision"]["layers"][0]
    assert first["enrichment"] == 0.8
    assert by_id["ckpt-two"]["native"]["aggregate_layers"][0]["enrichment_median"] is None
    assert by_id["ckpt-two"]["native"]["aggregate_layers"][0]["unaligned_samples"] == 2
    assert by_id["ckpt-three"]["native"]["status"] == "missing"
    assert by_id["ckpt-one"]["native"]["vlm_attention_status"] == "unavailable_not_recorded"
    assert report["pairings"][0]["first_observations_identical"] is False
