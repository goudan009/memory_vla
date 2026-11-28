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
    with pytest.raises(ValueError, match='restricted to explicit engineering tests'):
        manager.delete(dict(preview=True))
    assert job.is_dir()
