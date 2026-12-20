"""Exercise the real evaluator's CLI without loading Isaac or a policy."""
import json

import pytest

from benchmarks.b1k2026.evaluation.evaluator import parse_wrapper_args
from benchmarks.b1k2026.evaluation.full_scene_protocol import validate_paired_instance_seeds


def test_evaluator_cli_without_paired_seed_table():
    args, upstream = parse_wrapper_args(["--b1k2026-seed", "42", "--mode", "public_test"])
    assert args.b1k2026_seed == 42
    assert args.b1k2026_paired_instance_seeds is None
    assert upstream == ["--mode", "public_test"]


def test_evaluator_cli_with_paired_seed_table():
    mapping = {str(i): i + 100 for i in range(301, 311)}
    args, upstream = parse_wrapper_args(["--b1k2026-seed", "42",
        "--b1k2026-paired-instance-seeds", json.dumps(mapping),
        "--task-name", "make_microwave_popcorn"])
    assert validate_paired_instance_seeds(range(301, 311), args.b1k2026_paired_instance_seeds) == mapping
    assert upstream == ["--task-name", "make_microwave_popcorn"]


def test_evaluator_cli_rejects_malformed_seed_json():
    with pytest.raises(SystemExit):
        parse_wrapper_args(["--b1k2026-seed", "42",
                            "--b1k2026-paired-instance-seeds", "{broken"])
