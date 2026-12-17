"""Git-only main synchronization for the existing Workbench timer.

No GPU/Workbench telemetry, deployment, restart, reset, stash, rebase or
force push. Git protects actual local edits. Launch/deployment must use the
existing frozen-source contract; checkout is not deployment.
"""
from datetime import datetime, timezone
import argparse
import fcntl
import json
import os
import stat
from pathlib import Path
import re
import subprocess
import tempfile
import time

class Deferred(RuntimeError):
    def __init__(self, reason, paths=(), blockers=()):
        super().__init__(reason)
        self.paths = list(paths)
        self.blockers = list(blockers)


def failure_code(stderr):
    """Report useful categories without exposing remote URLs or credentials."""
    message = stderr.lower()
    if any(x in message for x in ('authentication failed', 'permission denied (publickey)',
                                  'could not read username', 'access denied', 'repository not found')) or re.search(r'(?:http|error|returned)[ :]+(?:401|403)\b', message):
        return 'authentication_or_access'
    if any(x in message for x in ('no space left on device', 'disk quota exceeded')):
        return 'storage_full'
    if any(x in message for x in ('unable to create', 'cannot lock ref', 'could not lock')) and (
            '.lock' in message or 'lock ref' in message or 'file exists' in message):
        return 'git_lock_contention'
    if any(x in message for x in ('could not resolve host', 'could not resolve hostname',
                                  'connection timed out', 'connection reset', 'failed to connect',
                                  'connection refused', 'network is unreachable', 'early eof',
                                  'remote end hung up unexpectedly', 'temporary failure in name resolution',
                                  'operation timed out', 'gnutls_handshake', 'gnutls recv error',
                                  'gnutls send error', 'ssl_error_syscall', 'ssl_connect',
                                  'tls connection was non-properly terminated', 'unexpected disconnect',
                                  'connection aborted', 'broken pipe', 'send failure')) or re.search(r'(?:http|error|returned)[ :]+(?:502|503|504)\b', message):
        return 'transient_network'
    if any(x in message for x in ('corrupt', 'bad object', 'invalid object', 'not a git repository')):
        return 'repository_integrity'
    if 'non-fast-forward' in message or 'forced update' in message:
        return 'remote_history_changed'
    if 'permission denied' in message or 'read-only file system' in message:
        return 'filesystem_access'
    if "couldn't find remote ref" in message:
        return 'remote_ref_missing'
    return 'command_failed'


class GitCommandError(RuntimeError):
    def __init__(self, operation, code, returncode=None):
        self.operation, self.code, self.returncode = operation, code, returncode
        super().__init__('git_'+operation+'_'+code)


def git(root, *args, timeout=120):
    # Prevent automatic maintenance during both fetch and merge; do not
    # change the user's permanent Git configuration.
    operation = args[2] if args[0] == '-c' else args[1] if args[0] == '--literal-pathspecs' else args[0]
    try:
        result = subprocess.run(
            ['git', '-C', str(root), '-c', 'gc.auto=0', '-c', 'maintenance.auto=false', *args],
            text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise GitCommandError(operation, 'timeout') from error
    if result.returncode:
        raise GitCommandError(operation, failure_code(result.stderr), result.returncode)
    return result.stdout


def fetch_main(root, metadata):
    # Retry only an idempotent fetch, never a partially applied merge.
    for attempt in (1, 2):
        metadata['fetch_attempts'] = attempt
        try:
            git(root, 'fetch', '--no-auto-gc', '--no-tags', 'origin',
                'refs/heads/main:refs/remotes/origin/main', timeout=35)
            return
        except GitCommandError as error:
            if attempt == 2 or error.code not in (
                    'transient_network', 'git_lock_contention', 'timeout'):
                raise
            metadata['first_fetch_failure'] = str(error)
            time.sleep(2)


def git_path(root, name):
    path = Path(git(root, 'rev-parse', '--git-path', name).strip())
    return path if path.is_absolute() else root/path


def ensure_main(root):
    if git(root, 'symbolic-ref', '--quiet', '--short', 'HEAD').strip() != 'main':
        raise Deferred('not_main')
    if any(git_path(root, marker).exists() for marker in
           ('MERGE_HEAD', 'rebase-merge', 'rebase-apply', 'CHERRY_PICK_HEAD', 'REVERT_HEAD')):
        raise Deferred('git_operation_in_progress')
    if git(root, 'ls-files', '-u').strip():
        raise Deferred('unmerged_index')


def ensure_clean(root):
    ensure_main(root)
    if git(root, 'status', '--porcelain', '--untracked-files=normal').strip():
        raise Deferred('local_uncommitted_changes')


def status_entries(root):
    # NUL delimiters, no rename detection or filename quoting.
    entries = git(root, 'status', '--porcelain=v1', '-z', '--no-renames',
                  '--untracked-files=all').split('\0')
    return {row[3:]:row[:2] for row in entries if row}


def related(a, b):
    return a == b or a.startswith(b+'/') or b.startswith(a+'/')


def tree_entry(root, target, path):
    rows = git(root, '--literal-pathspecs', 'ls-tree', '-z', target, '--', path).split('\0')
    for row in rows:
        if not row:
            continue
        meta, name = row.split('\t', 1)
        if name == path:
            mode, kind, oid = meta.split(' ')
            return mode, kind, oid
    return None


def exact_worktree_entry(root, target, path):
    """Only acknowledge regular file blobs, with mode and exact raw bytes.

    Filtered/LFS, symlink, ignored collision and directory transitions remain
    subject to normal Git checks. Never stage a file just because its name
    appears on both sides.
    """
    entry = tree_entry(root, target, path)
    file = root/path
    for parent in file.parents:
        if parent == root:
            break
        if parent.is_symlink():
            return False
    try:
        info = file.lstat()
    except FileNotFoundError:
        return entry is None
    except OSError:
        return False
    if not entry or entry[0] not in ('100644', '100755') or not stat.S_ISREG(info.st_mode):
        return False
    if bool(info.st_mode & stat.S_IXUSR) != (entry[0] == '100755'):
        return False
    # Explicitly refuse clean filters and working-tree encodings.
    attrs = git(root, 'check-attr', '-z', 'filter', 'working-tree-encoding', '--', path).split('\0')
    if any(attrs[i] not in ('unspecified', 'unset') for i in range(2, len(attrs)-1, 3)):
        return False
    oid = git(root, 'hash-object', '--no-filters', '--', path).strip()
    return oid == entry[2]


def fast_forward_preflight(root, head, target, paths):
    ensure_main(root)
    if git(root, 'rev-parse', 'HEAD').strip() != head:
        raise Deferred('head_changed')
    entries = status_entries(root)
    staged = [p for p, xy in entries.items() if xy != '??' and xy[0] != ' ']
    if staged:
        raise Deferred('local_staged_changes', staged)
    # Never accept assume-unchanged/skip-worktree flags on incoming paths.
    flags = git(root, 'ls-files', '-v', '-z').split('\0')
    hidden = [row[2:] for row in flags if row and (row[0].islower() or row[0]=='S')
              and any(related(row[2:],p) for p in paths)]
    if hidden:
        raise Deferred('hidden_index_paths', hidden)
    exact, conflict = [], []
    for p in entries:
        hits = [q for q in paths if related(p, q)]
        if not hits:
            continue
        if hits == [p] and exact_worktree_entry(root, target, p):
            exact.append(p)
        else:
            conflict.append(p)
    if conflict:
        raise Deferred('local_uncommitted_changes', conflict)
    return sorted(exact)


def acknowledge_exact(root, head, target, paths):
    """Stage only verified incoming matches; callers own the shared lock."""
    if not paths:
        return
    if not all(exact_worktree_entry(root, target, p) for p in paths):
        raise Deferred('local_files_changed', paths)
    git(root, '--literal-pathspecs', 'add', '-A', '--', *paths)
    # Verify both the index and working tree after Git's clean conversion.
    if git(root, '--literal-pathspecs', 'diff', '--cached', '--name-only', '-z',
           target, '--', *paths) or not all(exact_worktree_entry(root, target,p) for p in paths):
        raise Deferred('local_files_changed', paths)
    if git(root, 'rev-parse', 'HEAD').strip() != head:
        raise Deferred('head_changed')



def merge_tree(root, ours, theirs):
    """Build a three-way merge tree with a temporary Git index."""
    base = git(root, 'merge-base', ours, theirs).strip()
    with tempfile.TemporaryDirectory(prefix='workbench-merge-') as temporary:
        env = dict(__import__('os').environ, GIT_INDEX_FILE=str(Path(temporary) / 'index'))
        result = subprocess.run(['git', '-C', str(root), 'read-tree', '-m',
                                 base, ours, theirs], env=env, text=True,
                                capture_output=True, timeout=120)
        if result.returncode:
            raise Deferred('merge_preflight_unavailable')
        unmerged = subprocess.run(['git', '-C', str(root), 'ls-files', '-u'],
                                  env=env, text=True, capture_output=True,
                                  timeout=120)
        if unmerged.returncode:
            raise Deferred('merge_preflight_unavailable')
        if unmerged.stdout.strip():
            raise Deferred('merge_conflict_agent_required')
        tree = subprocess.run(['git', '-C', str(root), 'write-tree'], env=env,
                              text=True, capture_output=True, timeout=120)
        if tree.returncode or not re.fullmatch(r'[0-9a-f]{40,64}', tree.stdout.strip()):
            raise Deferred('merge_preflight_unavailable')
        return tree.stdout.strip()


def merge_target(root, target, base='http://127.0.0.1:8765'):
    """Caller holds the Git lock. Never push or deploy. `base` is legacy CLI compatibility."""
    ensure_main(root)
    head = git(root, 'rev-parse', 'HEAD').strip()
    target = git(root, 'rev-parse', target).strip()
    common = git(root, 'merge-base', head, target).strip()
    if common == target:
        return 'up_to_date' if head == target else 'local_ahead'
    paths = [p for p in git(root, 'diff', '--name-only', '--no-renames', '-z',
                            common, target).split('\0') if p]
    divergent = common != head
    if divergent:
        # True history divergence remains conservative; do not auto-resolve
        # scientific semantics or merge a dirty index.
        ensure_clean(root)
        merge_tree(root, head, target)
        exact = []
    else:
        exact = fast_forward_preflight(root, head, target, paths)
    # Checkout is independent of GPU occupancy and service health.
    if divergent:
        ensure_clean(root)
    elif fast_forward_preflight(root, head, target, paths) != exact:
        raise Deferred('local_files_changed')
    if git(root, 'rev-parse', 'HEAD').strip() != head:
        raise Deferred('head_changed')
    started_staging = False
    try:
        started_staging = bool(exact)
        acknowledge_exact(root, head, target, exact)
        staged = git(root, 'diff', '--cached', '--name-only', '--no-renames', '-z').split('\0')
        if set(filter(None,staged)) != set(exact):
            raise Deferred('local_staged_changes', list(filter(None,staged)))
        git(root, '-c', 'merge.autoStash=false', 'merge', '--no-overwrite-ignore',
            *(['--no-edit', '--no-ff'] if divergent else ['--ff-only']), target)
    except RuntimeError as error:
        if divergent and git_path(root, 'MERGE_HEAD').exists():
            git(root, 'merge', '--abort')
        # Restore only the index entries we temporarily staged, never the
        # working files. Pre-existing staged changes were explicitly refused.
        if started_staging and git(root, 'rev-parse', 'HEAD').strip() == head:
            git(root, '--literal-pathspecs', 'restore', '--staged', '--source='+head, '--', *exact)
        if isinstance(error, Deferred):
            raise
        raise Deferred('merge_failed_agent_required', blockers=[{'kind':'git','reason':str(error)}])
    return 'merged' if divergent else 'fast_forwarded'


def write_status(root, status, **extra):
    path = git_path(root, 'workbench-sync-status.json')
    value = dict(schema=1, checked_at=datetime.now(timezone.utc).isoformat(),
                 status=status, **extra)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)
    print(json.dumps(value, ensure_ascii=False))
    return value


def sync(root, base):
    root = root.resolve()
    lock = git_path(root, 'workbench-ui-autosync.lock')
    with lock.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('SKIP: shared Git lock is busy')
            return 0
        metadata = {}
        try:
            # Refresh the exact tracking ref used by MCP status; do not rely
            # on configured fetch refspecs or another client's FETCH_HEAD.
            fetch_main(root, metadata)
            head = git(root, 'rev-parse', 'HEAD').strip()
            target = git(root, 'rev-parse', 'refs/remotes/origin/main').strip()
            metadata.update(local_before=head, remote=target)
            result = merge_target(root, target, base)
            metadata['local_after'] = git(root, 'rev-parse', 'HEAD').strip()
            if git(root, 'merge-base', metadata['local_after'], target).strip() != target:
                raise GitCommandError('verify', 'remote_commit_not_in_head')
            write_status(root, result, **metadata)
        except Deferred as error:
            metadata['local_after'] = git(root, 'rev-parse', 'HEAD').strip()
            write_status(root, 'deferred', reason=str(error), paths=error.paths[:100], blockers=error.blockers[:50], **metadata)
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
            reason = str(error) if isinstance(error, GitCommandError) else type(error).__name__
            if isinstance(error, GitCommandError) and error.returncode is not None:
                metadata['git_exit_code'] = error.returncode
            write_status(root, 'failed', reason=reason, **metadata)
            return 1
    return 0


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('repo', type=Path, nargs='?', default=Path('/nvme3/projects/memory_vla'))
    parser.add_argument('--workbench', default='http://127.0.0.1:8765',
                        help='Legacy compatibility; Git synchronization does not query Workbench.')
    args = parser.parse_args()
    return sync(args.repo, args.workbench)


if __name__ == '__main__':
    raise SystemExit(main())
