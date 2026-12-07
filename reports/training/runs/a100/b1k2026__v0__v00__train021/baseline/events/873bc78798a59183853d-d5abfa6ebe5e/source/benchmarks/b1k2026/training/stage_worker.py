#!/usr/bin/env python3
"""Stage engineering entry over the unchanged native training worker.

Only this process installs stage dataset/cursor factories. Full-task jobs keep
their original worker file, execution hashes and historical cursor format.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))


@contextmanager
def stage_training_factories(plan, manifest):
    from benchmarks.b1k2026.training import sampling, resume, worker
    from benchmarks.b1k2026.training.stage_binding import stage_dataset_factory
    from benchmarks.b1k2026.training.stage_resume import stage_resumable_type
    from benchmarks.b1k2026.training.stage_submission import validate_stage_training_plan
    binding = validate_stage_training_plan(plan, manifest)
    dataset_factory = stage_dataset_factory(plan['request'], manifest,
        plan['data_manifest_sha256'], binding=binding, execution_verified=True)
    original_dataset, original_cursor = sampling.ObservationStrideDataset, resume.resumable_type
    original_write = worker.write_json

    def write_json(path, value):
        if path.name in ('b1k2026_training.json', 'checkpoint_index.json', 'checkpoint_manifest.json'):
            value = dict(value, training_protocol=plan['training_protocol'],
                         stage_binding_sha256=binding['binding_sha256'])
        original_write(path, value)

    sampling.ObservationStrideDataset = dataset_factory
    resume.resumable_type = stage_resumable_type
    worker.write_json = write_json
    try:
        yield
    finally:
        sampling.ObservationStrideDataset = original_dataset
        resume.resumable_type = original_cursor
        worker.write_json = original_write


def train(job, resume_checkpoint=None, *, native_train=None):
    from benchmarks.b1k2026.training import worker
    from benchmarks.b1k2026.training.stage_submission import validate_stage_training_plan
    plan = json.loads((job / 'job.json').read_text())
    manifest = json.loads(Path(plan['request']['data_manifest']).read_text())
    binding = validate_stage_training_plan(plan, manifest)
    if resume_checkpoint is not None:
        from benchmarks.b1k2026.contracts import inspect_training_checkpoint
        identity = inspect_training_checkpoint(resume_checkpoint)
        if (identity.get('training_protocol') != plan['training_protocol']
                or identity.get('stage_binding_sha256') != binding['binding_sha256']):
            raise ValueError('resume checkpoint stage binding changed')
    # The stage factory imports native dataset classes. Candidate source
    # must be selected before that import; V0.0 takes the original path.
    if plan['request'].get('kinematic_geometry') is not None:
        worker.prepare_geometry_worker(plan)
    with stage_training_factories(plan, manifest):
        return (native_train or worker.train)(job, resume_checkpoint)


def main():
    from benchmarks.b1k2026.training import worker
    original = worker.train
    # Reuse native argument parsing, failure status and traceback handling.
    def stage_train(job, resume_checkpoint=None):
        return train(job, resume_checkpoint, native_train=original)
    worker.train = stage_train
    try:
        return worker.main()
    finally:
        worker.train = original


if __name__ == '__main__':
    raise SystemExit(main())
