"""Public experiment records must be stageable without exposing artifacts."""
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repository(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / '.gitignore').write_bytes((ROOT / '.gitignore').read_bytes())
    return tmp_path


@pytest.mark.parametrize('relative', [
    'Output/B1k2026/v0/v00/progress.md',
    'Output/B1k2026/v0/v00/task.md',
    'Output/B1k2026/v0/v00/README.md',
    'Output/B1k2026/v0/v00/report.md',
    'Output/B1k2026/v0/v00/workflow/plan-v029.json',
    'Output/B1k2026/v0/v00/workflow/train003-queue-receipt.json',
    'Output/B1k2026/v1/v10/progress.md',
])
def test_native_experiment_records_can_be_staged(repository, relative):
    path = repository / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{}\n')
    result = subprocess.run(['git', 'add', '--', relative], cwd=repository,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('relative', [
    'Output/B1k2026/v0/v00/train001/step002000/checkpoint/model.safetensors',
    'Output/B1k2026/v0/v00/train001/step002000/eval/video.mp4',
    'Output/B1k2026/v0/v00/train001/worker.log',
    'Output/B1k2026/v0/v00/runtime/state.json',
    'Output/B1k2026/v0/v00/workflow/archive.tar.gz',
    'Output/B1k2026/v0/v00/workflow/nested/private.json',
])
def test_native_experiment_artifacts_remain_ignored(repository, relative):
    result = subprocess.run(['git', 'check-ignore', '--', relative], cwd=repository,
                            capture_output=True, text=True)
    assert result.returncode == 0, relative
