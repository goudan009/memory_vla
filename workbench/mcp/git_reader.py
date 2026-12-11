"""Read-only Git snapshots for the fixed MemoryVLA project."""
from __future__ import annotations

import hashlib
import os
import stat
import subprocess
from datetime import datetime
from pathlib import Path, PurePosixPath

REMOTE = 'refs/remotes/origin/main'
MAX_FILES = 500
MAX_PATCH = 60_000
# Explicit handoff of new ACT source only. No arbitrary untracked file read,
# directory expansion, ignored files, symlinks, credentials or artifacts.
ACT_HANDOFF = frozenset(
    ["benchmarks/b1k2026/act/" + name + ".py" for name in (
        "__init__", "inference", "remote", "remote_inference",
        "remote_workbench", "runtime", "server", "workbench")]
    + ["benchmarks/b1k2026/data/act_view.py"]
    + ["tests/test_b1k2026_act_" + name + ".py" for name in (
        "dataset", "evaluation", "remote", "runtime", "server", "view", "workbench")]
)


def _new_act_source(root: Path, path: str) -> dict | None:
    if path not in ACT_HANDOFF:
        return None
    untracked = _git(root, 'ls-files', '--others', '--exclude-standard', '-z', '--', path)
    if untracked != path.encode('utf-8') + b'\0':
        return None
    # Open each path component without following symlinks; even a concurrent
    # directory replacement cannot redirect the read outside this tree.
    parts = PurePosixPath(path).parts
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        child = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(child, 'rb') as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_PATCH:
                raise ValueError('ACT handoff requires a bounded regular source file.')
            raw = stream.read(MAX_PATCH + 1)
            after = os.fstat(stream.fileno())
        if len(raw) > MAX_PATCH or len(raw) != before.st_size or (
                before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('ACT source changed during read; retry exact path.')
        return dict(path=path, content=raw.decode('utf-8', 'strict'),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    git_blob_sha1=hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest(),
                    bytes=len(raw))
    finally:
        os.close(fd)


def _git(root: Path, *args: str, optional: bool = False) -> bytes | None:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_OPTIONAL_LOCKS='0', GIT_TERMINAL_PROMPT='0')
    result = subprocess.run(
        ['git', '--no-optional-locks', '--literal-pathspecs',
         '-c', 'core.fsmonitor=false', '-c', 'core.untrackedCache=false',
         '-c', 'filter.lfs.clean=', '-c', 'filter.lfs.process=',
         '-c', 'filter.lfs.required=false',
         '-C', str(root), *args], env=env, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, timeout=20, check=False,
    )
    if result.returncode:
        if optional:
            return None
        raise RuntimeError(f'Git {args[0]} failed (exit {result.returncode}).')
    return result.stdout


def _text(raw: bytes | None) -> str | None:
    return None if raw is None else raw.decode('utf-8', 'replace').strip()


def _names(raw: bytes) -> dict:
    names = raw.decode('utf-8', 'replace').split('\0')
    names = [name for name in names if name]
    return {'files': names[:MAX_FILES], 'total': len(names),
            'truncated': len(names) > MAX_FILES}


def _root(root: Path) -> Path:
    root = root.resolve(strict=True)
    if _text(_git(root, 'rev-parse', '--show-toplevel')) != str(root):
        raise ValueError('Expected the fixed project repository root.')
    return root


def _head(root: Path) -> str:
    return _text(_git(root, 'rev-parse', '--verify', 'HEAD'))


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def get_status(root: Path) -> dict:
    root = _root(root)
    head = _head(root)
    remote = _text(_git(root, 'rev-parse', '--verify', REMOTE, optional=True))
    branch = _text(_git(root, 'symbolic-ref', '--quiet', '--short', 'HEAD', optional=True))
    raw = _git(root, 'status', '--porcelain=v1', '-z', '--no-renames',
               '--untracked-files=normal')
    rows = [dict(index=x[0], worktree=x[1], path=x[3:])
            for x in raw.decode('utf-8', 'replace').split('\0') if x]
    conflicts = [x['path'] for x in rows if x['index'] + x['worktree'] in
                 {'DD', 'AU', 'UD', 'UA', 'DU', 'AA', 'UU'}]
    markers = ['MERGE_HEAD', 'rebase-merge', 'rebase-apply', 'CHERRY_PICK_HEAD',
               'REVERT_HEAD', 'sequencer', 'index.lock']
    states = [m for m in markers if Path(_text(_git(root, 'rev-parse',
              '--path-format=absolute', '--git-path', m))).exists()]
    ahead = behind = None
    local = upstream = None
    if remote:
        ahead, behind = map(int, _text(_git(root, 'rev-list', '--left-right',
                                          '--count', f'{head}...{remote}')).split())
        base = _text(_git(root, 'merge-base', head, remote, optional=True))
        if base:
            local = _names(_git(root, 'diff', '--name-only', '-z', '--no-renames', base, head))
            upstream = _names(_git(root, 'diff', '--name-only', '-z', '--no-renames', base, remote))
    stable = head == _head(root) and remote == _text(_git(root, 'rev-parse', '--verify', REMOTE, optional=True))
    return dict(ok=True, status='ok', project_path=str(root), sampled_at=_now(),
                head=head, branch=branch, origin_main_cached=remote,
                remote_is_cached=True, ahead=ahead, behind=behind,
                clean=not rows, changes=rows[:MAX_FILES], change_count=len(rows),
                changes_truncated=len(rows)>MAX_FILES, conflicts=conflicts[:MAX_FILES],
                operation_markers=states, local_commit_changes=local,
                cached_remote_changes=upstream, refs_stable=stable,
                note='No fetch. Compare cached remote with live GitHub. LFS filters disabled; LFS paths may be conservatively dirty. Snapshot is not a write lock.')


def _paths(paths: list[str]) -> list[str]:
    if not 1 <= len(paths) <= 20:
        raise ValueError('Specify 1-20 repository-relative file paths.')
    for path in paths:
        p = PurePosixPath(path)
        if (not path or path == '.' or len(path) > 512 or p.is_absolute() or str(p) != path
                or '..' in p.parts or '.git' in p.parts
                or any(ord(c) < 32 for c in path) or '\\' in path
                or p.name == '.env' or p.name.startswith('.env.')):
            raise ValueError('Invalid or protected repository-relative path.')
    return paths


def get_diff(root: Path, paths: list[str], scope: str = 'working') -> dict:
    paths = _paths(paths)
    root = _root(root)
    head = _head(root)
    remote = _text(_git(root, 'rev-parse', '--verify', REMOTE, optional=True))
    if scope == 'working':
        refs = [head]
    elif scope == 'staged':
        refs = ['--cached', head]
    elif scope == 'unstaged':
        refs = []
    elif scope == 'local_commits':
        if not remote:
            raise ValueError('Cached origin/main is unavailable.')
        refs = [_text(_git(root, 'merge-base', head, remote)), head]
    else:
        raise ValueError('scope must be working, staged, unstaged or local_commits.')
    raw = _git(root, 'diff', '--no-ext-diff', '--no-textconv', '--no-color',
               '--no-renames', *refs, '--', *paths)
    source = _new_act_source(root, paths[0]) if scope == 'working' and len(paths) == 1 else None
    return dict(ok=True, status='ok', project_path=str(root), sampled_at=_now(),
                head=head, origin_main_cached=remote, scope=scope, paths=paths,
                untracked_source=source,
                patch=raw[:MAX_PATCH].decode('utf-8', 'replace'),
                patch_bytes=len(raw), truncated=len(raw)>MAX_PATCH,
                refs_stable=head==_head(root) and remote==_text(_git(root, 'rev-parse', '--verify', REMOTE, optional=True)),
                note='Tracked diff; exact single allowlisted ACT Python file may include a bounded untracked source handoff. LFS filters disabled. Snapshot is not a write lock.')
