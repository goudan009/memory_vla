"""Fixed-origin remote branch inventory and recoverable, leased deletion.

No arbitrary Git command, remote, ref namespace or filesystem path is accepted.
Only remote heads other than main/default can be deleted. A private bare
archive is verified before the atomic push; the working checkout is untouched.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from .git_reader import _root

URLS = frozenset({
    "https://github.com/goudan009/memory_vla.git",
    "https://github.com/goudan009/memory_vla",
    "git@github.com:goudan009/memory_vla.git",
    "ssh://git@github.com/goudan009/memory_vla.git",
})
SHA = re.compile(r"[0-9a-f]{40}")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")
MAX_HEADS = 500
ARCHIVE_DIR = "outputs/memory_vla_mcp/git-branch-archives"


def _run(root, *args, timeout=30, check=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", GIT_LFS_SKIP_SMUDGE="1")
    try:
        result = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "filter.lfs.required=false",
         "-c", "filter.lfs.process=", "-c", "filter.lfs.clean=",
         "-c", "filter.lfs.smudge=", "-C", str(root), *args],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, timeout=timeout, check=False,
    )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Git {args[0]} timed out after {timeout}s") from None
    if check and result.returncode:
        # Git stderr can contain credential-bearing URLs; do not expose it.
        raise RuntimeError(f"Git {args[0]} failed (exit {result.returncode})")
    return result


def _text(root, *args, **kwargs):
    return _run(root, *args, **kwargs).stdout.decode("utf-8", "strict").strip()


def _remote(root):
    fetch = _text(root, "remote", "get-url", "--all", "origin").splitlines()
    push = _text(root, "remote", "get-url", "--push", "--all", "origin").splitlines()
    if len(fetch) != 1 or len(push) != 1 or fetch[0] not in URLS or push[0] not in URLS:
        raise ValueError("origin must be the single registered MemoryVLA repository")
    return fetch[0], push[0]


def _heads(root, remote):
    raw = _text(root, "ls-remote", "--symref", remote, "HEAD", "refs/heads/*")
    heads, default = {}, None
    for line in raw.splitlines():
        value, ref = line.split("\t", 1)
        if ref == "HEAD" and value.startswith("ref: refs/heads/"):
            default = value[len("ref: refs/heads/"):]
        elif ref.startswith("refs/heads/"):
            name = ref[len("refs/heads/"):]
            if not SHA.fullmatch(value) or name in heads:
                raise ValueError("unexpected remote head identity")
            heads[name] = value
    if "main" not in heads or default not in heads or len(heads) > MAX_HEADS:
        raise ValueError("remote main/default unavailable or too many branches")
    return heads, default


def _merged(root, tip, main):
    if tip == main:
        return True
    # No fetch during inventory/preview: unknown must never count as merged.
    for sha in (tip, main):
        if _run(root, "cat-file", "-e", sha+"^{commit}", check=False).returncode:
            return None
    rc = _run(root, "merge-base", "--is-ancestor", tip, main, check=False).returncode
    return True if rc == 0 else False if rc == 1 else None


def _name(root, name):
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError("unsupported branch name")
    if _run(root, "check-ref-format", "refs/heads/"+name, check=False).returncode:
        raise ValueError("invalid branch name")
    return name


def _digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare(root, request):
    root = _root(Path(root))
    if not isinstance(request, dict) or set(request) - {"op", "branches", "include_unmerged"}:
        raise ValueError("git branch request accepts op, branches, include_unmerged only")
    op = request.get("op")
    if op not in ("list", "delete", "cleanup"):
        raise ValueError("op must be list, delete or cleanup")
    include = request.get("include_unmerged", False)
    if type(include) is not bool:
        raise ValueError("include_unmerged must be boolean")
    fetch, _ = _remote(root)
    heads, default = _heads(root, fetch)
    protected = {"main", default}
    rows = []
    for name, tip in sorted(heads.items()):
        rows.append(dict(branch=name, sha=tip, protected=name in protected,
                         merged_into_main=_merged(root, tip, heads["main"])))
    if op == "list":
        if set(request) != {"op"}:
            raise ValueError("list takes no deletion parameters")
        return dict(ok=True, status="ok", main_sha=heads["main"], default_branch=default,
                    count=len(rows), branches=rows)
    if op == "delete":
        names = request.get("branches")
        if not isinstance(names, list) or not 1 <= len(names) <= MAX_HEADS:
            raise ValueError("delete requires exact branch names")
        names = [_name(root, name) for name in names]
        if len(set(names)) != len(names) or set(names) & protected or set(names) - heads.keys():
            raise ValueError("duplicate, protected or nonexistent branch")
    else:
        if "branches" in request:
            raise ValueError("cleanup selects branches itself")
        names = [r["branch"] for r in rows if not r["protected"]
                 and (include or r["merged_into_main"] is True)]
        for name in names:
            _name(root, name)
    selected = [r for r in rows if r["branch"] in names]
    if not include and any(r["merged_into_main"] is not True for r in selected):
        raise ValueError("unmerged or unknown branches require include_unmerged=true")
    plan = dict(op=op, main_sha=heads["main"], default_branch=default,
                include_unmerged=include, selected=[dict(branch=r["branch"], sha=r["sha"]) for r in selected])
    return dict(ok=True, status="preview", plan=plan, count=len(selected),
                preview_sha256=_digest(plan), archive_required=True,
                unknown_or_unmerged=sum(r["merged_into_main"] is not True and not r["protected"] for r in rows))


def execute(root, request, preview_sha256):
    root = _root(Path(root))
    base = root / ARCHIVE_DIR
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (base / "delete.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(ok=False, status="busy")
        prepared = prepare(root, request)
        if prepared.get("status") != "preview" or prepared["preview_sha256"] != preview_sha256:
            return dict(ok=False, status="preview_changed", submitted=False, current=prepared)
        plan = prepared["plan"]
        selected = plan["selected"]
        if not selected:
            return dict(ok=True, status="nothing_to_delete", deleted=[], count=0)
        fetch, push = _remote(root)
        # A standalone, persistent archive is not dependent on local ref GC.
        archive = Path(tempfile.mkdtemp(prefix="cleanup-", dir=base))
        refs = ["refs/heads/"+r["branch"] for r in selected]
        expected = {"refs/heads/main": plan["main_sha"],
                    **{ref: row["sha"] for ref, row in zip(refs, selected)}}
        # Local clone uses independent hardlinks to immutable Git objects,
        # not a shared object store or remote full-history download. GC in
        # the source cannot remove the archive's object links.
        _run(base, "clone", "--bare", "--local", "--no-tags", "--no-recurse-submodules",
             str(root), str(archive), timeout=120)
        missing = []
        for ref, sha in expected.items():
            if _run(archive, "cat-file", "-e", sha+"^{commit}", check=False).returncode:
                missing.append(ref)
            else:
                _run(archive, "update-ref", ref, sha)
        if missing:
            _run(archive, "fetch", "--no-tags", "--no-write-fetch-head", "--no-recurse-submodules",
                 fetch, *["+"+ref+":"+ref for ref in missing], timeout=120)
        if (archive / "objects/info/alternates").exists() or (archive / "shallow").exists():
            return dict(ok=False, status="archive_not_independent", submitted=False, archive=str(archive))
        for ref, sha in expected.items():
            if _text(archive, "rev-parse", "--verify", ref+"^{commit}") != sha:
                return dict(ok=False, status="backup_tip_changed", submitted=False, archive=str(archive))
        _run(archive, "fsck", "--connectivity-only", "--no-dangling", timeout=120)
        # Revalidate origin/default and exact tips before deleting. A lease on
        # every ref also rejects concurrent updates between check and push.
        fetch, push = _remote(root)
        live, default = _heads(root, fetch)
        if default != plan["default_branch"] or live.get("main") != plan["main_sha"] or any(
                live.get(r["branch"]) != r["sha"] or r["branch"] in ("main", default) for r in selected):
            return dict(ok=False, status="remote_changed", submitted=False, archive=str(archive))
        manifest = archive / "memoryvla-branch-archive.json"
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            result = _run(archive, "push", "--atomic", "--no-verify",
                          *["--force-with-lease="+ref+":"+r["sha"] for ref, r in zip(refs, selected)],
                          push, *[":"+ref for ref in refs], timeout=120, check=False)
            push_exit = result.returncode
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            push_exit = None
        try:
            after, after_default = _heads(root, fetch)
        except Exception:
            return dict(ok=False, status="submission_unknown", archive=str(archive),
                        requested=selected, push_exit=push_exit)
        deleted = [r["branch"] for r in selected if r["branch"] not in after]
        remaining = sorted(after)
        ok = len(deleted) == len(selected)
        return dict(ok=ok, status="deleted" if ok else "delete_not_confirmed",
                    deleted=deleted, count=len(deleted), remaining=remaining,
                    archive=str(archive), push_exit=push_exit,
                    main_before=plan["main_sha"], main_after=after["main"],
                    default_branch=after_default)
