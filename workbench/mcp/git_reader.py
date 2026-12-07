"""Read-only Git snapshots for the fixed MemoryVLA project."""
from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path, PurePosixPath

REMOTE = 'refs/remotes/origin/main'
MAX_FILES = 500
MAX_PATCH = 60_000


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
    return dict(ok=True, status='ok', project_path=str(root), sampled_at=_now(),
                head=head, origin_main_cached=remote, scope=scope, paths=paths,
                patch=raw[:MAX_PATCH].decode('utf-8', 'replace'),
                patch_bytes=len(raw), truncated=len(raw)>MAX_PATCH,
                refs_stable=head==_head(root) and remote==_text(_git(root, 'rev-parse', '--verify', REMOTE, optional=True)),
                note='Tracked changes only; untracked contents are not read. LFS filters disabled. Snapshot is not a write lock.')
