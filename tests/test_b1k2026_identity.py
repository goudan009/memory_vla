import pytest

from benchmarks.b1k2026.identity import (
    allocate_train_number,
    checkpoint_id,
    parse_checkpoint_id,
    parse_run_id,
    run_id,
)


def test_new_identity_omits_test_and_experiment_fields():
    run = run_id(1)
    assert run == "b1k2026__v0__v00__train001"
    assert parse_run_id(run) == {
        "benchmark": "b1k2026", "model_family": "v0", "model_version": "v00",
        "train_id": "train001", "train_number": 1,
    }
    checkpoint = checkpoint_id(run, 2000)
    assert checkpoint == "b1k2026__v0__v00__train001__step002000"
    assert parse_checkpoint_id(checkpoint)["optimizer_step"] == 2000


def test_train_number_is_allocated_independently_of_legacy_run_ids(tmp_path):
    root = tmp_path / "Output/B1k2026/v0/v00"
    (root / "train001").mkdir(parents=True)
    (root / "train003").mkdir()
    assert allocate_train_number(root) == 2
    with pytest.raises(ValueError, match="trainNNN"):
        parse_run_id("v0_0__test04__exp01__run002")
