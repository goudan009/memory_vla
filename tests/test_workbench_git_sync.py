"""Real disposable Git repositories; no server or GPU actions."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import training_archive as archive
from scripts import workbench_git_sync as sync


class GitSyncTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.origin = base/'origin.git'
        self.local = base/'local'
        self.peer = base/'peer'
        self.git(base, 'init', '--bare', '--initial-branch=main', str(self.origin))
        self.git(base, 'clone', str(self.origin), str(self.local))
        self.configure(self.local)
        self.commit(self.local, 'docs/shared.md', 'initial\n')
        self.git(self.local, 'push', '-u', 'origin', 'main')
        self.git(base, 'clone', str(self.origin), str(self.peer))
        self.configure(self.peer)

    def git(self, root, *args):
        return subprocess.run(['git', '-C', str(root), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    def configure(self, root):
        self.git(root, 'config', 'user.name', 'sync-test')
        self.git(root, 'config', 'user.email', 'sync@example.invalid')

    def commit(self, root, path, value):
        target = root/path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(value)
        self.git(root, 'add', '--', path)
        self.git(root, 'commit', '-m', 'fixture '+path)
        return self.git(root, 'rev-parse', 'HEAD')

    def push_peer(self, path, value):
        head = self.commit(self.peer, path, value)
        self.git(self.peer, 'push', 'origin', 'main')
        return head

    def status(self):
        return json.loads(sync.git_path(self.local, 'workbench-sync-status.json').read_text())

    def test_safe_fast_forward_while_runtime_is_busy(self):
        remote = self.push_peer('workbench/ui/test.js', '// updated\n')
        with patch.object(sync, 'runtime_idle', return_value=False) as idle:
            self.assertEqual(sync.sync(self.local, 'unused'), 0)
            idle.assert_not_called()
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), remote)
        self.assertEqual(self.status()['status'], 'fast_forwarded')

    def test_dirty_checkout_fetches_but_never_overwrites(self):
        remote = self.push_peer('docs/shared.md', 'remote\n')
        (self.local/'docs/shared.md').write_text('uncommitted local\n')
        self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(self.status()['remote'], remote)
        self.assertEqual(self.status()['reason'], 'local_uncommitted_changes')
        self.assertEqual((self.local/'docs/shared.md').read_text(), 'uncommitted local\n')

    def test_unrelated_dirty_paths_survive_fast_forward(self):
        remote = self.push_peer('workbench/ui/test.js', '// updated\n')
        (self.local/'docs/shared.md').write_text('local editing\n')
        (self.local/'local notes.txt').write_text('local-only\n')
        with patch.object(sync, 'runtime_idle', return_value=False) as idle:
            self.assertEqual(sync.sync(self.local, 'unused'), 0)
            idle.assert_not_called()
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), remote)
        self.assertEqual((self.local/'docs/shared.md').read_text(), 'local editing\n')
        self.assertEqual((self.local/'local notes.txt').read_text(), 'local-only\n')

    def test_already_deployed_runtime_files_advance_head_even_when_busy(self):
        self.commit(self.peer, 'benchmarks/runtime.py', 'already deployed\n')
        remote = self.push_peer('docs/shared.md', 'remote same\n')
        (self.local/'benchmarks').mkdir()
        (self.local/'benchmarks/runtime.py').write_text('already deployed\n')
        (self.local/'docs/shared.md').write_text('remote same\n')
        (self.local/'local note').write_text('keep\n')
        with patch.object(sync, 'runtime_idle', return_value=False) as idle:
            self.assertEqual(sync.sync(self.local, 'unused'), 0)
            idle.assert_not_called()
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), remote)
        self.assertEqual(self.git(self.local, 'status', '--porcelain'), '?? "local note"')

    def test_existing_staged_edits_not_touched(self):
        self.push_peer('workbench/ui/test.js', '// remote\n')
        (self.local/'docs/shared.md').write_text('staged edit\n')
        self.git(self.local, 'add', 'docs/shared.md')
        before = self.git(self.local, 'diff', '--cached')
        self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(self.status()['reason'], 'local_staged_changes')
        self.assertEqual(self.git(self.local, 'diff', '--cached'), before)

    def test_real_overlap_reports_exact_file(self):
        self.push_peer('docs/shared.md', 'different remote\n')
        (self.local/'docs/shared.md').write_text('different local\n')
        self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(self.status()['paths'], ['docs/shared.md'])
        self.assertEqual(self.git(self.local, 'diff', '--cached'), '')

    def test_ignored_collision_does_not_overwrite_or_leave_staged_files(self):
        self.commit(self.local, '.gitignore', '/private.txt\n')
        self.git(self.local, 'push', 'origin', 'main')
        self.git(self.peer, 'pull', '--ff-only')
        self.commit(self.peer, 'docs/shared.md', 'remote same\n')
        (self.peer/'private.txt').write_text('remote\n')
        self.git(self.peer, 'add', '-f', 'private.txt')
        self.git(self.peer, 'commit', '-m', 'incoming ignored path')
        self.git(self.peer, 'push', 'origin', 'main')
        (self.local/'docs/shared.md').write_text('remote same\n')
        (self.local/'private.txt').write_text('local secret\n')
        head = self.git(self.local, 'rev-parse', 'HEAD')
        with patch.object(sync, 'runtime_idle', return_value=True):
            self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), head)
        self.assertEqual((self.local/'private.txt').read_text(), 'local secret\n')
        self.assertEqual((self.local/'docs/shared.md').read_text(), 'remote same\n')
        self.assertEqual(self.git(self.local, 'diff', '--cached'), '')

    def test_up_to_date_dirty_is_not_a_sync_failure(self):
        (self.local/'docs/shared.md').write_text('local edit\n')
        self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(self.status()['status'], 'up_to_date')

    def test_clean_divergence_merges_without_pushing(self):
        self.commit(self.local, 'docs/local.md', 'local\n')
        remote = self.push_peer('docs/peer.md', 'remote\n')
        self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(self.status()['status'], 'merged')
        self.assertEqual((self.local/'docs/local.md').read_text(), 'local\n')
        self.assertEqual((self.local/'docs/peer.md').read_text(), 'remote\n')
        self.assertEqual(self.git(self.origin, 'rev-parse', 'main'), remote)

    def test_conflict_keeps_both_histories_and_clean_worktree(self):
        head = self.commit(self.local, 'docs/shared.md', 'local\n')
        remote = self.push_peer('docs/shared.md', 'remote\n')
        self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(self.status()['reason'], 'merge_conflict_agent_required')
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), head)
        self.assertEqual(self.status()['remote'], remote)
        self.assertEqual(self.git(self.local, 'status', '--porcelain'), '')
        self.assertFalse(sync.git_path(self.local, 'MERGE_HEAD').exists())

    def test_busy_runtime_defers_checkout_but_report_publication_survives(self):
        remote = self.push_peer('benchmarks/runtime.py', 'new_source = True\n')
        self.commit(self.local, 'reports/training/example.md', 'evidence\n')
        head = self.git(self.local, 'rev-parse', 'HEAD')
        with patch.object(sync, 'runtime_idle', return_value=False):
            self.assertEqual(sync.sync(self.local, 'unused'), 0)
            self.assertEqual(self.status()['reason'], 'runtime_update_waiting_for_idle')
            self.assertEqual(archive.publish(self.local)['checkout'], 'deferred_runtime_update')
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), head)
        self.assertFalse((self.local/'benchmarks/runtime.py').exists())
        published = self.git(self.origin, 'rev-parse', 'main')
        self.assertNotEqual(published, remote)
        self.assertEqual(self.git(self.origin, 'show', 'main:reports/training/example.md'), 'evidence')
        self.assertEqual(self.git(self.origin, 'show', 'main:benchmarks/runtime.py'), 'new_source = True')
        with patch.object(sync, 'runtime_idle', return_value=True):
            self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), published)

    def test_report_only_bridge_never_publishes_local_development(self):
        self.push_peer('benchmarks/runtime.py', 'remote = True\n')
        self.commit(self.local, 'benchmarks/local.py', 'local = True\n')
        self.commit(self.local, 'reports/training/example.md', 'evidence\n')
        remote = self.git(self.origin, 'rev-parse', 'main')
        with patch.object(sync, 'runtime_idle', return_value=False):
            result = archive.publish(self.local)
        self.assertEqual(result['reason'], 'local_development_requires_agent')
        self.assertEqual(self.git(self.origin, 'rev-parse', 'main'), remote)

    def test_idle_requires_complete_telemetry(self):
        with patch.object(sync, 'api', return_value={'local': {'ok': True}}):
            self.assertFalse(sync.runtime_idle('unused'))


if __name__ == '__main__':
    unittest.main()
