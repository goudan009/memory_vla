"""Real isolated Git histories; no network, workbench, or GPU operations."""
from pathlib import Path
import fcntl
import subprocess

import pytest

from test_training_archive import archive


def command(root, *args):
    return archive.git(root, *args)


@pytest.fixture
def histories(tmp_path):
    origin, local, peer = (tmp_path / name for name in ('origin.git', 'local', 'peer'))
    subprocess.run(['git', 'init', '--bare', str(origin)], check=True, capture_output=True)
    local.mkdir()
    command(local, 'init', '-b', 'main')
    command(local, 'config', 'user.name', 'archive-test')
    command(local, 'config', 'user.email', 'test@example.com')
    command(local, 'remote', 'add', 'origin', str(origin))
    (local / 'ui.txt').write_text('initial\n')
    archive.write(local / archive.REPORT / 'README.md', b'initial report\n')
    command(local, 'add', '.')
    command(local, 'commit', '-m', 'initial')
    command(local, 'push', '-u', 'origin', 'main')
    subprocess.run(['git', 'clone', '-b', 'main', str(origin), str(peer)],
                   check=True, capture_output=True)
    command(peer, 'config', 'user.name', 'peer-test')
    command(peer, 'config', 'user.email', 'test@example.com')
    return local, peer, origin


def remote_update(peer, path='ui.txt', content='new UI\n'):
    (peer / path).write_text(content)
    command(peer, 'add', path)
    command(peer, 'commit', '-m', 'remote change')
    command(peer, 'push', 'origin', 'main')
    return command(peer, 'rev-parse', 'HEAD')


def test_publish_merges_remote_ui_and_local_report(histories):
    local, peer, origin = histories
    remote_head = remote_update(peer)
    archive.write(local / archive.REPORT / 'README.md', b'new report\n')
    archive.publish(local)
    assert (local / 'ui.txt').read_text() == 'new UI\n'
    assert (local / archive.REPORT / 'README.md').read_bytes() == b'new report\n'
    command(local, 'merge-base', '--is-ancestor', remote_head, 'HEAD')
    assert command(local, 'rev-parse', 'HEAD') == command(origin, 'rev-parse', 'main')
    assert command(local, 'status', '--porcelain') == ''


def test_publish_fast_forwards_without_duplicate_report_commit(histories):
    local, peer, _ = histories
    remote_head = remote_update(peer)
    archive.publish(local)
    assert command(local, 'rev-parse', 'HEAD') == remote_head


def test_remote_merge_preserves_dirty_index_and_worktree(histories):
    local, peer, origin = histories
    remote_head = remote_update(peer)
    (local / 'ui.txt').write_text('staged edit\n')
    command(local, 'add', 'ui.txt')
    (local / 'ui.txt').write_text('unstaged edit\n')
    archive.write(local / archive.REPORT / 'README.md', b'new report\n')
    local_head = command(local, 'rev-parse', 'HEAD')
    assert archive.publish(local)['status'] == 'deferred'
    assert command(local, 'show', ':ui.txt') == 'staged edit'
    assert (local / 'ui.txt').read_text() == 'unstaged edit\n'
    assert command(local, 'rev-parse', 'HEAD') == local_head
    assert command(local, 'show', 'HEAD:reports/training/README.md') == 'initial report'
    assert (local / archive.REPORT / 'README.md').read_bytes() == b'new report\n'
    assert command(origin, 'rev-parse', 'main') == remote_head


def test_untracked_development_file_defers_without_git_writes_then_retries(histories):
    local, peer, origin = histories
    initial_head = command(local, 'rev-parse', 'HEAD')
    (local / 'new code.py').write_text('work in progress\n')
    archive.write(local / archive.REPORT / 'README.md', b'pending report\n')
    assert archive.publish(local)['status'] == 'deferred'
    assert command(local, 'rev-parse', 'HEAD') == initial_head
    assert command(local, 'diff', '--cached') == ''
    assert command(origin, 'rev-parse', 'main') == initial_head
    command(local, 'add', 'new code.py')
    command(local, 'commit', '-m', 'finish development')
    remote_update(peer)
    assert archive.publish(local)['status'] == 'published'
    assert command(local, 'rev-parse', 'HEAD') == command(origin, 'rev-parse', 'main')
    assert command(local, 'status', '--porcelain') == ''


def test_busy_sync_lock_defers_without_changing_head_or_index(histories):
    local, _, _ = histories
    initial_head = command(local, 'rev-parse', 'HEAD')
    archive.write(local / archive.REPORT / 'README.md', b'pending report\n')
    with (local / '.git/workbench-ui-autosync.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = archive.publish(local)
    assert result == {'status': 'deferred', 'reason': 'another Git sync is active'}
    assert command(local, 'rev-parse', 'HEAD') == initial_head
    assert command(local, 'diff', '--cached') == ''


def test_conflicting_merge_keeps_commits_and_restores_clean_checkout(histories):
    local, peer, origin = histories
    remote_head = remote_update(peer)
    (local / 'ui.txt').write_text('local UI\n')
    command(local, 'add', 'ui.txt')
    command(local, 'commit', '-m', 'local change')
    local_head = command(local, 'rev-parse', 'HEAD')
    with pytest.raises(RuntimeError, match='conflict'):
        archive.publish(local)
    assert command(local, 'rev-parse', 'HEAD') == local_head
    assert command(origin, 'rev-parse', 'main') == remote_head
    assert (local / 'ui.txt').read_text() == 'local UI\n'
    assert command(local, 'status', '--porcelain') == ''
    assert not (local / '.git' / 'MERGE_HEAD').exists()


def test_peer_push_between_fetch_and_push_is_reconciled_once(histories, monkeypatch):
    local, peer, origin = histories
    real_git = archive.git
    pushes = []

    def concurrent_git(root, *args):
        if args == ('push', 'origin', 'HEAD:main'):
            pushes.append(args)
            if len(pushes) == 1:
                remote_update(peer)
        return real_git(root, *args)

    monkeypatch.setattr(archive, 'git', concurrent_git)
    archive.write(local / archive.REPORT / 'README.md', b'new report\n')
    archive.publish(local)
    assert len(pushes) == 2
    assert command(local, 'rev-parse', 'HEAD') == command(origin, 'rev-parse', 'main')
    assert (local / 'ui.txt').read_text() == 'new UI\n'


def test_preexisting_merge_is_not_committed_or_aborted(histories):
    local, peer, _ = histories
    remote_update(peer)
    (local / 'ui.txt').write_text('local UI\n')
    command(local, 'add', 'ui.txt')
    command(local, 'commit', '-m', 'local change')
    command(local, 'fetch', 'origin')
    with pytest.raises(RuntimeError):
        command(local, 'merge', '--no-edit', 'origin/main')
    previous_head = command(local, 'rev-parse', 'HEAD')
    conflict_state = command(local, 'ls-files', '--unmerged')
    with pytest.raises(RuntimeError, match='existing Git operation'):
        archive.publish(local)
    assert command(local, 'rev-parse', 'HEAD') == previous_head
    assert command(local, 'ls-files', '--unmerged') == conflict_state
    assert (local / '.git' / 'MERGE_HEAD').exists()
