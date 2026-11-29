"""Engineering cleanup must retain unrelated readers and formal outputs."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
from v12_workbench import V12TrainingManager


def manager_for(tmp_path):
    manager = V12TrainingManager(tmp_path)
    job = manager.training / 'v0_0__test04__exp01__run001'
    job.mkdir(parents=True)
    plan = dict(run_id=job.name, request=dict(engineering_only=True))
    manager._job = lambda request: (job, plan)
    manager.snapshot = lambda: dict(jobs=[dict(run=job.name, state='complete', worker_alive=False)])
    return manager, job, plan


def test_relative_argv_reader_prevents_recycling(tmp_path):
    manager, job, plan = manager_for(tmp_path)
    weights = job / 'weights.bin'
    weights.write_bytes(b'engineering checkpoint')
    reader = subprocess.Popen([sys.executable, '-c',
        "import sys; f=open(sys.stdin.readline().strip()); print('ready',flush=True); sys.stdin.readline()"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        reader.stdin.write(str(weights) + '\n')
        reader.stdin.flush()
        assert reader.stdout.readline().strip() == 'ready'
        with pytest.raises(ValueError, match='still open in active process'):
            manager.delete(dict(preview=True))
        assert weights.exists()
    finally:
        reader.communicate('\n', timeout=10)
    preview = manager.delete(dict(preview=True))
    assert preview['targets'] == [str(job)]
    receipt = manager.delete(dict(confirm=True, expected_output=str(job),
        expected_cleanup_digest=preview['expected_cleanup_digest']))
    assert receipt['recoverable'] is True
    assert not job.exists()
    assert (Path(receipt['moves'][0]['recycled']) / weights.name).read_bytes() == b'engineering checkpoint'
    assert Path(receipt['evidence_archive']).is_file()


def test_formal_training_cannot_use_engineering_cleanup(tmp_path):
    manager, job, plan = manager_for(tmp_path)
    plan['formal_training'] = True
    with pytest.raises(ValueError, match='explicit user authorization'):
        manager.delete(dict(preview=True))
    assert job.is_dir()


def test_formal_training_requires_explicit_benchmark_reset_preview_and_audit(tmp_path):
    manager, job, plan = manager_for(tmp_path)
    plan.update(formal_training=True, formal_training_number=1, benchmark='b1k2026',
                test_id='test04', experiment_id='exp01', version='V_0_0')
    (job / 'weights.bin').write_bytes(b'formal checkpoint')
    with pytest.raises(ValueError, match='explicit user authorization'):
        manager.delete(dict(preview=True, permanent=True))
    assert job.is_dir()

    request = dict(preview=True, permanent=True, reset_scope='b1k2026_all_outputs',
                   user_authorized=True)
    preview = manager.delete(request)
    assert preview['formal_training'] is True
    assert preview['engineering_only'] is False
    assert preview['targets'] == [str(job)]
    confirm = dict(request, preview=False, confirm=True,
                   expected_output=preview['expected_output'],
                   expected_cleanup_digest=preview['expected_cleanup_digest'])
    receipt = manager.delete(confirm)
    assert not job.exists()
    assert receipt['identity_status'] == 'discarded_by_user_authorized_b1k2026_reset'
    assert receipt['legacy_identity'] == dict(run_id=job.name, test_id='test04',
        experiment_id='exp01', version='V_0_0')
    assert Path(receipt['evidence_archive']).is_file()


def test_permanent_cleanup_removes_tensors_but_keeps_small_evidence(tmp_path):
    manager, job, _ = manager_for(tmp_path)
    (job / 'weights.bin').write_bytes(b'disposable tensors')
    preview = manager.delete(dict(preview=True, permanent=True))
    assert preview['recoverable'] is False
    # Changing disposal mode requires a new preview.
    with pytest.raises(ValueError, match='matching preview'):
        manager.delete(dict(confirm=True, expected_output=str(job),
            expected_cleanup_digest=preview['expected_cleanup_digest']))
    result = manager.delete(dict(confirm=True, permanent=True, expected_output=str(job),
        expected_cleanup_digest=preview['expected_cleanup_digest']))
    assert not job.exists()
    assert not (job.parent / '.workbench-trash').exists()
    assert Path(result['evidence_archive']).is_file()
