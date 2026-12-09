"""Conservative main synchronization for the existing Workbench timer.

No reset, stash, rebase, force push, deployment, or GPU actions. Fetch even
when application is blocked. The archive uses the same merge policy.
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
from urllib.request import ProxyHandler, build_opener

SAFE_EXACT = {
    'AGENTS.md', 'README.md', '.gitignore', 'scripts/workbench_ui_autosync.sh',
    'scripts/systemd/memory-vla-training-archive.service',
    'scripts/workbench_git_sync.py', 'scripts/training_archive.py',
    'scripts/training_archive_remote.py',
    'scripts/systemd/memory-vla-workbench-ui-sync.service',
    'scripts/systemd/memory-vla-workbench-ui-sync.timer',
    'train/dashboard.html', 'train/dashboard.js',
    'evaluation/scripts/benchmark_workbench.js',
    'evaluation/scripts/workbench_adapters.js',
}
ACTIVE = {'running', 'starting', 'ready', 'queued', 'waiting_for_gpus',
          'stopping', 'pausing', 'pending', 'launching', 'preparing',
          'loading', 'initializing', 'submitted', 'waiting', 'resuming'}


class Deferred(RuntimeError):
    def __init__(self, reason, paths=()):
        super().__init__(reason)
        self.paths = list(paths)


def git(root, *args):
    result = subprocess.run(['git', '-C', str(root), *args],
                            text=True, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError('git '+args[0]+' failed: '+result.stderr.strip())
    return result.stdout


def git_path(root, name):
    path = Path(git(root, 'rev-parse', '--git-path', name).strip())
    return path if path.is_absolute() else root/path


def safe_path(path):
    # Evidence, plans and UI assets are safe to fetch/apply independently
    # of active frozen workers; Python runtime/configuration is not.
    if path in SAFE_EXACT or path.startswith(('reports/training/', 'docs/', 'tests/')):
        return True
    if path.startswith('workbench/ui/') and Path(path).suffix in {
            '.html', '.js', '.css', '.png', '.webmanifest'}:
        return True
    if path.startswith('Output/') and (
            path.endswith(('/task.md', '/progress.md')) or
            ('/workflow/' in path and Path(path).suffix in {'.md', '.json'})):
        return True
    return False


def api(base, route):
    with build_opener(ProxyHandler({})).open(base.rstrip('/')+'/api/'+route,
                                           timeout=8) as response:
        value = json.load(response)
    if not isinstance(value, dict) or value.get('error'):
        raise ValueError('unavailable Workbench route')
    return value


def runtime_idle(base):
    """Fail closed on missing/stale telemetry or any active/queued job.

    This is an idle gate, not a deployment approval. No server restart here.
    """
    try:
        services = api(base, 'services')
        now = datetime.now().astimezone()
        for name in ('local', 'remote', 'a6000'):
            item = services[name]
            if item.get('ok') is not True or not item.get('gpus'):
                return False
            if name == 'local':
                stamp = datetime.strptime(item['checked_at'], '%H:%M:%S')
                age = (now - now.replace(hour=stamp.hour, minute=stamp.minute,
                                         second=stamp.second, microsecond=0)).total_seconds() % 86400
            else:
                stamp = datetime.strptime(item['last_seen'], '%Y-%m-%d %H:%M:%S')
                age = (now.replace(tzinfo=None)-stamp).total_seconds()
            if (not 0 <= age <= 120 or not isinstance(item.get('processes'), list)
                    or item['processes']):
                return False
            # Do not interpret unrecognized occupied memory as idle.
            if any(type(g.get('used_mb')) is not int or g['used_mb'] > 1024 for g in item['gpus']):
                return False
        routes = ('training/jobs?device=a100&benchmark=b1k2026',
                  'training/jobs?device=a100', 'training/jobs?device=a6000',
                  'launch/jobs', 'inference/jobs?device=local&benchmark=b1k2026',
                  'inference/jobs?device=a100&benchmark=b1k2026',
                  'inference/jobs?device=a100&benchmark=b1k',
                  'inference/jobs?device=a6000&benchmark=b1k')
        for route in routes:
            result = api(base, route)
            if result.get('device_errors') or not isinstance(result.get('jobs'), list):
                return False
            if any(j.get('worker_alive') or (j.get('state') or j.get('status')) in ACTIVE
                   for j in result['jobs']):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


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
    """Caller holds the shared Git lock. Never push from this function."""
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
    # Already deployed byte-identical files need no runtime content update.
    risky = [p for p in paths if p not in exact and not safe_path(p)]
    if risky and not runtime_idle(base):
        raise Deferred('runtime_update_waiting_for_idle', risky)
    if divergent:
        ensure_clean(root)
    elif fast_forward_preflight(root, head, target, paths) != exact:
        raise Deferred('local_files_changed')
    if git(root, 'rev-parse', 'HEAD').strip() != head:
        raise Deferred('head_changed')
    if risky and not runtime_idle(base):
        raise Deferred('runtime_update_waiting_for_idle', risky)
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
        raise Deferred('merge_failed_agent_required')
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
            git(root, 'fetch', '--no-tags', 'origin', 'main')
            head = git(root, 'rev-parse', 'HEAD').strip()
            target = git(root, 'rev-parse', 'FETCH_HEAD').strip()
            metadata = dict(local_before=head, remote=target)
            result = merge_target(root, target, base)
            metadata['local_after'] = git(root, 'rev-parse', 'HEAD').strip()
            write_status(root, result, **metadata)
        except Deferred as error:
            metadata['local_after'] = git(root, 'rev-parse', 'HEAD').strip()
            write_status(root, 'deferred', reason=str(error), paths=error.paths[:100], **metadata)
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
            write_status(root, 'failed', reason=type(error).__name__, **metadata)
            return 1
    return 0


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('repo', type=Path, nargs='?', default=Path('/nvme3/projects/memory_vla'))
    parser.add_argument('--workbench', default='http://127.0.0.1:8765')
    args = parser.parse_args()
    return sync(args.repo, args.workbench)


if __name__ == '__main__':
    raise SystemExit(main())
