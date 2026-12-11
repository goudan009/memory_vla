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
        "train_id": "train001", "train_number": 1, "preflight_id": None,
        "model_version_id": "V_0_0",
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


def test_cleaned_training_and_preflight_receipts_keep_numbers_reserved(tmp_path):
    import json
    from benchmarks.b1k2026.identity import validate_training_slot
    root = tmp_path / 'project/Output/B1k2026/v0/v00'
    (root / 'train001').mkdir(parents=True)
    history = tmp_path / 'project/outputs/workbench_agent_bindings'
    history.mkdir(parents=True)
    for run in (run_id(2), run_id(3) + '__preflight001'):
        (history / (run + '.json')).write_text(json.dumps(dict(run_id=run, status='submitted')))
    assert allocate_train_number(root) == 4
    with pytest.raises(ValueError, match='allocated'):
        validate_training_slot(root, run_id(2) + '__preflight002', engineering=True)
    metadata = tmp_path / 'immutable_metadata/outputs/workbench_agent_bindings'
    metadata.mkdir(parents=True)
    run = run_id(4) + '__preflight001'
    (metadata / (run + '.json')).write_text(json.dumps(dict(run_id=run, status='submitted')))
    assert allocate_train_number(root, identity_root=metadata.parent.parent) == 5


def test_engineering_preflight_is_nested_under_canonical_train_identity():
    from benchmarks.b1k2026.identity import preflight_id
    from benchmarks.b1k2026.artifact_paths import run_directory
    preflight = preflight_id(1, 1)
    assert preflight == "b1k2026__v0__v00__train001__preflight001"
    assert parse_run_id(preflight)["preflight_id"] == "preflight001"
    assert run_directory("/tmp/workbench", preflight) == (
        __import__("pathlib").Path("/tmp/workbench/Output/B1k2026/v0/v00/train001/preflight001")
    )


def test_new_training_reserves_parent_and_binds_formal_to_its_preflight(tmp_path):
    from benchmarks.b1k2026.identity import validate_training_slot
    (tmp_path / 'train001').mkdir()
    validate_training_slot(tmp_path, run_id(2) + '__preflight001', engineering=True)
    with pytest.raises(ValueError, match='allocated'):
        validate_training_slot(tmp_path, run_id(3) + '__preflight001', engineering=True)
    parent = tmp_path / 'train002'
    (parent / 'preflight001').mkdir(parents=True)
    validate_training_slot(tmp_path, run_id(2), engineering=False,
                           accept_preflight=run_id(2) + '__preflight001')
    with pytest.raises(ValueError, match='same training'):
        validate_training_slot(tmp_path, run_id(2), engineering=False,
                               accept_preflight=run_id(1) + '__preflight001')
    (parent / 'job.json').write_text('{}')
    with pytest.raises(ValueError, match='already'):
        validate_training_slot(tmp_path, run_id(2) + '__preflight002', engineering=True)


@pytest.mark.parametrize('version,model_version', [('v00','V_0_0'), ('v01','V_0_1'), ('v02','V_0_2'), ('v03','V_0_3')])
def test_version_scoped_artifact_and_checkpoint_roundtrip(tmp_path, version, model_version):
    from benchmarks.b1k2026.identity import preflight_id
    from benchmarks.b1k2026.artifact_paths import run_directory, artifact_root_from_output
    from train.run_identity import validate_run_identity, MODEL_VERSIONS
    run = run_id(1, version)
    preflight = preflight_id(1, 1, version)
    assert parse_run_id(run)['model_version_id'] == model_version
    assert parse_checkpoint_id(checkpoint_id(run, 50))['model_version_id'] == model_version
    assert validate_run_identity(preflight, model_version, preflight=True)['train_number'] == 1
    root = tmp_path / 'Output/B1k2026/v0' / version
    assert run_directory(tmp_path, preflight) == root / 'train001/preflight001'
    assert artifact_root_from_output(root / 'train001/step000050/checkpoint') == root
    if version == 'v03':
        assert MODEL_VERSIONS[model_version]['launch_ready'] is False
        with pytest.raises(ValueError, match='match'):
            validate_run_identity(run, 'V_0_0')


def test_unregistered_future_version_stays_rejected():
    with pytest.raises(ValueError):
        run_id(1, 'v04')
