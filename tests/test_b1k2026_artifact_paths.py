import json

import pytest

from benchmarks.b1k2026.artifact_paths import (
    checkpoint_directory,
    find_run_directory,
    next_eval_directory,
    next_task_eval_directory,
    run_directory,
    train_directory,
)


RUN = 'v0_0__test04__exp01__run003'
PREFLIGHT = RUN + '__preflight001'


def test_ascii_benchmark_root_and_run_mapping(tmp_path):
    root = train_directory(tmp_path, RUN, training_number=1)
    assert root == tmp_path / 'Output/B1k2026/v0/v00/train001'
    assert run_directory(tmp_path, PREFLIGHT) == tmp_path / 'Output/B1k2026/v0/v00/train003/preflight001'
    assert all(ord(ch) < 128 for ch in str(root))


def test_canonical_run_id_maps_directly_to_train_ordinal(tmp_path):
    run = 'b1k2026__v0__v00__train001'
    assert train_directory(tmp_path, run) == tmp_path / 'Output/B1k2026/v0/v00/train001'
    assert run_directory(tmp_path, run) == tmp_path / 'Output/B1k2026/v0/v00/train001'


def test_checkpoint_and_evaluation_sequence(tmp_path):
    train = train_directory(tmp_path, RUN, training_number=1)
    checkpoint = checkpoint_directory(train, 2000)
    assert checkpoint == train / 'step002000/checkpoint'
    assert next_eval_directory(checkpoint) == train / 'step002000/eval001'
    checkpoint.parent.mkdir(parents=True)
    eval_dir = checkpoint.parent / 'eval001'
    eval_dir.mkdir()
    (eval_dir / 'job.json').write_text('{}')
    assert next_eval_directory(checkpoint) == train / 'step002000/eval002'


def test_official_evaluation_has_separate_ascii_root(tmp_path):
    version = tmp_path / 'Output/B1k2026/v0/v00'
    assert next_eval_directory(version, official=True) == version / 'train_official/step150000/eval001'


def test_task_scoped_evaluation_allocation_is_checkpoint_local(tmp_path):
    checkpoint = train_directory(tmp_path, RUN, training_number=1) / 'step002000/checkpoint'
    first = next_task_eval_directory(checkpoint, 40)
    assert first == checkpoint.parent / 'eval/task040/eval001'
    first.mkdir(parents=True)
    (first / 'job.json').write_text('{}')
    assert next_task_eval_directory(checkpoint, 40) == checkpoint.parent / 'eval/task040/eval002'
    assert next_task_eval_directory(checkpoint, 0) == checkpoint.parent / 'eval/task000/eval001'


def test_official_task_scoped_evaluation_uses_external_training_step(tmp_path):
    version = tmp_path / 'Output/B1k2026/v0/v00'
    assert next_task_eval_directory(version, 0, official=True) == (
        version / 'train_official/step150000/eval/task000/eval001')


def test_find_new_and_legacy_run_without_rewriting_identity(tmp_path):
    legacy = tmp_path / 'training/b1k2026'
    new = run_directory(tmp_path, RUN, training_number=1)
    new.mkdir(parents=True)
    (new / 'job.json').write_text(json.dumps({'run_id': RUN}))
    assert find_run_directory(tmp_path, legacy, RUN) == new
    with pytest.raises(ValueError, match='duplicate'):
        old = legacy / RUN
        old.mkdir(parents=True)
        (old / 'job.json').write_text(json.dumps({'run_id': RUN}))
        find_run_directory(tmp_path, legacy, RUN)


def test_legacy_run_is_read_only_fallback(tmp_path):
    legacy = tmp_path / 'training/b1k2026' / RUN
    legacy.mkdir(parents=True)
    (legacy / 'job.json').write_text(json.dumps({'run_id': RUN}))
    assert find_run_directory(tmp_path, tmp_path / 'training/b1k2026', RUN) == legacy
