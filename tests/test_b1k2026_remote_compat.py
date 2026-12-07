"""Old immutable B1K-2026 snapshots remain addressable after package migration."""
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'train'), str(ROOT)]
from benchmarks.b1k2026.training.remote_workbench import REMOTE_MANAGER_IMPORT, V12RemoteTrainingManager


class RemoteSnapshotCompatibilityTest(unittest.TestCase):
    def test_deployed_queue_resolves_benchmark_package_before_sibling_module(self):
        manager = V12RemoteTrainingManager.__new__(V12RemoteTrainingManager)
        manager.root = ROOT
        manifest = manager.manifest()
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory)
            for name in manifest['files']:
                target = snapshot / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, target)
            queue = snapshot / 'workbench/jobs/training_queue.py'
            code = ('import sys,runpy,importlib.util; '
                    f'sys.path.insert(0,{str(queue.parent)!r}); '
                    f'runpy.run_path({str(queue)!r},run_name="deployment_probe"); '
                    'assert importlib.util.find_spec("benchmarks.b1k2026") is not None')
            subprocess.run([sys.executable, '-c', code], cwd=directory, check=True,
                           capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': ''})

    def test_complete_remote_payload_compiles_before_ssh_dispatch(self):
        manager = V12RemoteTrainingManager.__new__(V12RemoteTrainingManager)
        manager.device = {'b1k2026': {'project': '/project', 'training': '/training'}}
        manager.live, manager.label = '/live', 'A100'
        manager.sync_state = Mock(return_value={})
        manager._ssh = Mock(return_value='{}')
        for action in ('snapshot', 'detail', 'resume', 'delete_checkpoint'):
            manager._remote(action, {'run': 'b1k2026__v0__v00__train001__append001'})
            compile(manager._ssh.call_args.args[1], '<remote-body>', 'exec')

    def test_pre_migration_snapshot_uses_legacy_entrypoint(self):
        with tempfile.TemporaryDirectory() as directory:
            train = Path(directory) / 'train'
            train.mkdir()
            (train / 'v12_workbench.py').write_text('class V12TrainingManager: pass\n')
            code = (f'import sys; sys.path = [{str(directory)!r}, {str(train)!r}]; '
                    f'ns = {{}}; exec({REMOTE_MANAGER_IMPORT!r}, ns); '
                    'assert ns["V12TrainingManager"].__module__ == "v12_workbench"')
            subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True,
                           env={**os.environ, 'PYTHONPATH': ''})

    def test_internal_missing_dependency_does_not_fall_back(self):
        namespace = {}
        code = REMOTE_MANAGER_IMPORT.replace(
            'from benchmarks.b1k2026.training.workbench import V12TrainingManager',
            "raise ModuleNotFoundError('dependency missing', name='missing_dependency')")
        with self.assertRaisesRegex(ModuleNotFoundError, 'dependency missing'):
            exec(code, namespace)


if __name__ == '__main__':
    unittest.main()
