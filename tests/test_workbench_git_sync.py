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
        self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), remote)
        self.assertEqual(self.status()['status'], 'fast_forwarded')

    def test_fetch_does_not_start_background_gc_while_holding_lock(self):
        remote = self.push_peer('workbench/ui/test.js', '// updated\n')
        real_run = subprocess.run
        fetch_commands = []

        def inspect_fetch(argv, *args, **kwargs):
            if 'fetch' in argv:
                fetch_commands.append(argv)
            return real_run(argv, *args, **kwargs)

        with patch.object(sync.subprocess, 'run', side_effect=inspect_fetch):
            self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), remote)
        self.assertTrue(fetch_commands)
        self.assertIn('--no-auto-gc', fetch_commands[0])

    def test_transient_fetch_failure_retries_and_verifies_head(self):
        remote = self.push_peer('src/model.py', 'remote\n')
        real_git = sync.git
        attempts = []
        def flaky(root, *args, **kwargs):
            if args[0] == 'fetch':
                attempts.append(args)
                if len(attempts) == 1:
                    raise sync.GitCommandError('fetch', 'transient_network', 128)
            return real_git(root, *args, **kwargs)
        with patch.object(sync, 'git', side_effect=flaky), patch.object(sync.time, 'sleep'):
            self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(self.status()['fetch_attempts'], 2)
        self.assertEqual(self.status()['first_fetch_failure'], 'git_fetch_transient_network')
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), remote)

    def test_transient_tls_fetch_failure_retries(self):
        remote = self.push_peer('src/model.py', 'remote\n')
        real_run = subprocess.run
        attempts = []

        def fail_tls_once(argv, *args, **kwargs):
            if 'fetch' in argv:
                attempts.append(argv)
                if len(attempts) == 1:
                    return subprocess.CompletedProcess(
                        argv, 128, '',
                        'fatal: unable to access https://github.com/example/repo.git/: '
                        'gnutls_handshake() failed: The TLS connection was '
                        'non-properly terminated.\n')
            return real_run(argv, *args, **kwargs)

        with patch.object(sync.subprocess, 'run', side_effect=fail_tls_once), \
                patch.object(sync.time, 'sleep'):
            self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(self.status()['fetch_attempts'], 2)
        self.assertEqual(self.status()['first_fetch_failure'], 'git_fetch_transient_network')
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), remote)

    def test_common_tls_and_http_timeouts_are_transient(self):
        messages = (
            'gnutls_handshake() failed: The TLS connection was non-properly terminated.',
            'LibreSSL SSL_connect: SSL_ERROR_SYSCALL in connection to github.com:443',
            'Operation timed out after 30001 milliseconds with 0 bytes received',
        )
        for message in messages:
            with self.subTest(message=message):
                self.assertEqual(sync.failure_code(message), 'transient_network')

    def test_auth_failure_is_not_retried_and_does_not_expose_secret(self):
        self.push_peer('src/model.py', 'remote\n')
        head = self.git(self.local, 'rev-parse', 'HEAD')
        real_run = subprocess.run
        attempts = []
        def fail_fetch(argv, *args, **kwargs):
            if 'fetch' in argv:
                attempts.append(argv)
                return subprocess.CompletedProcess(argv, 128, '',
                    'fatal: Authentication failed for https://token-secret@example.invalid')
            return real_run(argv, *args, **kwargs)
        with patch.object(sync.subprocess, 'run', side_effect=fail_fetch):
            self.assertEqual(sync.sync(self.local, 'unused'), 1)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(self.status()['reason'], 'git_fetch_authentication_or_access')
        self.assertNotIn('token-secret', json.dumps(self.status()))
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), head)

    def test_persistent_fetch_timeout_stops_after_two_attempts(self):
        real_git = sync.git
        def fail(root, *args, **kwargs):
            if args[0] == 'fetch':
                raise sync.GitCommandError('fetch', 'timeout')
            return real_git(root, *args, **kwargs)
        with patch.object(sync, 'git', side_effect=fail), patch.object(sync.time, 'sleep'):
            self.assertEqual(sync.sync(self.local, 'unused'), 1)
        self.assertEqual(self.status()['reason'], 'git_fetch_timeout')
        self.assertEqual(self.status()['fetch_attempts'], 2)

    def test_false_merge_success_is_rejected(self):
        self.push_peer('src/model.py', 'remote\n')
        with patch.object(sync, 'merge_target', return_value='fast_forwarded'):
            self.assertEqual(sync.sync(self.local, 'unused'), 1)
        self.assertEqual(self.status()['reason'], 'git_verify_remote_commit_not_in_head')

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
        self.assertEqual(sync.sync(self.local, 'unused'), 0)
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
        self.assertEqual(sync.sync(self.local, 'unused'), 0)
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

    def test_sync_accepts_all_source_types_without_gpu_or_service_checks(self):
        for path in ('benchmarks/b1k2026/training/absolute_joint.py',
                     'benchmarks/b1k2026/inference/server.py',
                     'src/model.py', 'configs/runtime.json'):
            with self.subTest(path=path):
                remote = self.push_peer(path, 'new source\n')
                # Only Git subprocesses are permitted, even for runtime files.
                real_run = subprocess.run
                def git_only(argv, *args, **kwargs):
                    self.assertEqual(argv[0], 'git')
                    return real_run(argv, *args, **kwargs)
                with patch.object(sync.subprocess, 'run', side_effect=git_only):
                    self.assertEqual(sync.sync(self.local, 'http://127.0.0.1:1'), 0)
                self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), remote)
                self.assertEqual(self.status()['status'], 'fast_forwarded')

    def test_report_only_bridge_never_publishes_local_development(self):
        self.push_peer('benchmarks/runtime.py', 'remote = True\n')
        self.commit(self.local, 'benchmarks/local.py', 'local = True\n')
        self.commit(self.local, 'reports/training/example.md', 'evidence\n')
        remote = self.git(self.origin, 'rev-parse', 'main')
        # Historical explicit archive helper is not the timer. Test its own
        # defensive report-only publication contract, independent of Git sync.
        self.git(self.local, 'fetch', 'origin')
        with self.assertRaisesRegex(sync.Deferred, 'local_development_requires_agent'):
            archive.publish_reports_without_checkout(self.local)
        self.assertEqual(self.git(self.origin, 'rev-parse', 'main'), remote)

    def test_busy_lock_does_not_modify_checkout(self):
        import fcntl
        self.push_peer('src/model.py', 'new source\n')
        head = self.git(self.local, 'rev-parse', 'HEAD')
        lock = sync.git_path(self.local, 'workbench-ui-autosync.lock')
        with lock.open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(sync.sync(self.local, 'unused'), 0)
        self.assertEqual(self.git(self.local, 'rev-parse', 'HEAD'), head)


if __name__ == '__main__':
    unittest.main()
