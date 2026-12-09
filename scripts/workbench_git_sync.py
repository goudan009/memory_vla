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
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode
import re
import subprocess
import tempfile
from urllib.request import ProxyHandler, build_opener

SAFE_EXACT = {
    'AGENTS.md', 'README.md', '.gitignore', 'scripts/workbench_ui_autosync.sh',
    'scripts/systemd/memory-vla-training-archive.service',
    'scripts/workbench_git_sync.py', 'scripts/training_archive.py',
    'workbench/mcp/git_sync.py', 'workbench/mcp/workbench_client.py',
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
    def __init__(self, reason, paths=(), blockers=()):
        super().__init__(reason)
        self.paths = list(paths)
        self.blockers = list(blockers)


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


def active_job(job):
    queue = job.get('queue')
    return (str(job.get('state') or job.get('status') or '').lower() in ACTIVE
            or job.get('worker_alive') is True
            or (isinstance(queue, dict) and queue.get('supervisor_alive') is True))


def block(kind, reason, device=None, job=None):
    out = dict(kind=kind, reason=reason)
    if device:
        out['device'] = device
    if job:
        out['job_id'] = str(job.get('id') or job.get('run') or job.get('job_id') or 'unknown')
        out['state'] = str(job.get('state') or job.get('status') or 'unknown')
    return out


def collect_jobs(base, route):
    value = api(base, route)
    jobs = value.get('jobs')
    if value.get('device_errors') or not isinstance(jobs, list) or any(not isinstance(j, dict) for j in jobs):
        raise ValueError('incomplete job inventory: '+route)
    return jobs


def runtime_idle(base, blockers=None):
    """Conservative fallback for source whose execution ownership is unknown."""
    issues = blockers if blockers is not None else []
    try:
        services = api(base, 'services')
        now = datetime.now().astimezone()
        for name in ('local', 'remote', 'a6000'):
            item = services.get(name) or {}
            if item.get('ok') is not True or not item.get('gpus'):
                issues.append(block('telemetry_unknown', 'device or GPU inventory unavailable', name))
                continue
            try:
                if name == 'local':
                    stamp = datetime.strptime(item['checked_at'], '%H:%M:%S')
                    age = (now - now.replace(hour=stamp.hour, minute=stamp.minute,
                                             second=stamp.second, microsecond=0)).total_seconds() % 86400
                else:
                    stamp = datetime.strptime(item['last_seen'], '%Y-%m-%d %H:%M:%S')
                    age = (now.replace(tzinfo=None)-stamp).total_seconds()
                if not 0 <= age <= 120 or not isinstance(item.get('processes'), list):
                    issues.append(block('telemetry_unknown', 'stale sample or missing process inventory', name))
                    continue
                if item['processes'] or any(type(g.get('used_mb')) is not int or g['used_mb'] > 1024 for g in item['gpus']):
                    issues.append(block('runtime_busy_or_unknown', 'live process or unexplained GPU allocation', name))
            except (ValueError, TypeError, KeyError, AttributeError):
                issues.append(block('telemetry_unknown', 'malformed device sample', name))
        routes = ('training/jobs?device=a100&benchmark=b1k2026',
                  'training/jobs?device=a100', 'training/jobs?device=a6000',
                  'launch/jobs', 'inference/jobs?device=local&benchmark=b1k2026',
                  'inference/jobs?device=a100&benchmark=b1k2026',
                  'inference/jobs?device=a100&benchmark=b1k',
                  'inference/jobs?device=a6000&benchmark=b1k')
        # Avoid additional expensive queries when a physical-device proof
        # already failed. A failed check never implies another device is idle.
        if not issues:
            for route in routes:
                for job in collect_jobs(base, route):
                    if active_job(job):
                        issues.append(block('live_job', 'source dependency not isolated', job.get('device'), job))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        issues.append(block('inventory_unknown', type(error).__name__))
    return not issues


def isolated_remote_training_scope(paths):
    """Only native B1K2026 training modules have the reviewed independent
    A100 deployment contract (b1k2026_live + frozen snapshots). Shared
    inference/evaluation/control-plane or new unknown scopes fail closed.
    """
    return bool(paths) and all(p.startswith('benchmarks/b1k2026/training/')
                               and p.endswith('.py') for p in paths)


def frozen_training_source(configuration):
    if not isinstance(configuration, dict):
        return False
    path = configuration.get('adapter_root')
    if not isinstance(path, str):
        return False
    parts = PurePosixPath(path).parts
    return (len(parts) >= 3 and parts[-3:-1] == ('deployments', 'b1k2026_snapshots')
            and re.fullmatch(r'[0-9a-f]{64}', parts[-1]) is not None
            and PurePosixPath(path).is_absolute() and '..' not in parts
            and isinstance(configuration.get('adapter_source_sha256'), dict)
            and bool(configuration['adapter_source_sha256'])
            and all(isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v)
                    for v in configuration['adapter_source_sha256'].values()))


def isolated_training_blockers(root, base):
    """Git changes the 4090 checkout, not A100 deployment snapshots.

    Do not use GPU memory as a source-dependency proxy. Verify the native
    remote deployment contract, protect live local jobs and unaccounted
    local compute processes. Missing relevant evidence remains a blocker.
    This is not permission to deploy or to allocate any remote GPU.
    """
    issues = []
    try:
        config = json.loads((root/'configs/workbench_devices.json').read_text())
        host = config.get('a100', {}).get('host')
        if not isinstance(host, str) or not host.strip() or host.split('@')[-1].lower() in (
                'localhost', '127.0.0.1', '::1', 'local', os.uname().nodename.lower()):
            return [block('source_isolation_unknown', 'A100 remote deployment not configured', 'a100')]
        # All managed active native training jobs must be bound to frozen
        # sources, including a live queue supervisor with a nonterminal job.
        route = 'training/jobs?device=a100&benchmark=b1k2026'
        for job in collect_jobs(base, route):
            if not active_job(job):
                continue
            run = job.get('run') or job.get('id')
            if not isinstance(run, str) or not run:
                issues.append(block('source_isolation_unknown', 'missing run identity', 'a100', job))
                continue
            detail = api(base, 'training/detail?'+urlencode(dict(device='a100', benchmark='b1k2026', run=run)))
            if not frozen_training_source(detail.get('configuration')):
                issues.append(block('source_isolation_unknown', 'missing verified frozen training source binding', 'a100', job))
        # Local evaluation/inference can import native training helpers;
        # until their own source closure is proven, protect those live jobs.
        for route in ('launch/jobs?benchmark=b1k2026', 'launch/jobs',
                      'inference/jobs?device=local&benchmark=b1k2026',
                      'inference/jobs?device=local&benchmark=b1k'):
            for job in collect_jobs(base, route):
                if active_job(job) and str(job.get('device') or 'local').lower() not in ('a100','a6000','remote'):
                    issues.append(block('local_live_job', 'local job may import changed source', 'local', job))
        if issues:
            return issues
        # Inspect actual local CUDA compute applications; graphics allocation
        # or other machines' VRAM usage are not evidence of local code use.
        query = subprocess.run(['nvidia-smi', '--query-compute-apps=pid',
                                '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=8)
        if query.returncode or any(not re.fullmatch(r'[1-9][0-9]*', line.strip())
                                   for line in query.stdout.splitlines() if line.strip()):
            issues.append(block('local_compute_unknown', 'local compute-process inventory unavailable', 'local'))
        elif query.stdout.strip():
            issues.append(block('local_compute_active', 'local CUDA process may depend on checkout', 'local'))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as error:
        issues.append(block('source_isolation_unknown', type(error).__name__))
    return issues


def protect_runtime(root, base, paths):
    if not paths:
        return
    if isolated_remote_training_scope(paths):
        issues = isolated_training_blockers(root, base)
    else:
        issues = []
        if runtime_idle(base, issues):
            return
        if not issues:
            issues = [block('runtime_unknown', 'source dependency not established')]
    if issues:
        raise Deferred('runtime_update_waiting_for_idle', paths, issues)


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
    protect_runtime(root, base, risky)
    if divergent:
        ensure_clean(root)
    elif fast_forward_preflight(root, head, target, paths) != exact:
        raise Deferred('local_files_changed')
    if git(root, 'rev-parse', 'HEAD').strip() != head:
        raise Deferred('head_changed')
    protect_runtime(root, base, risky)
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
            write_status(root, 'deferred', reason=str(error), paths=error.paths[:100], blockers=error.blockers[:50], **metadata)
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
