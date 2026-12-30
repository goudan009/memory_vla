"""Shared manuscript working copy with chapter-level revisions and comments.

Frozen Markdown in Git remains immutable. New, explicitly unfrozen drafts
store their initial Markdown in the same private SQLite ledger as chapter
revisions and comments. A working copy is reconstructed from its immutable
initial source plus accepted chapter edits; a local draft is not Git evidence.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from workbench import paper_traceability as trace
from workbench.paper_compare import compare_markdown


SCHEMA = "memoryvla.paper-manuscript.v1"
ROUTE = "/api/paper-manuscripts"
MAX_BODY = 768 * 1024
MAX_TEXT = 512 * 1024
MAX_OVERRIDE_ENTRIES = 1600
MAX_REASON = 2000
MAX_NOTE = 4000
MAX_NOTES = 160
MAX_PAGE = 100
TAILNET_ORIGIN = "https://server-4090.tailf0df2c.ts.net:8443"

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(```+|~~~+)")
_MATH = re.compile(r"^\s*\$\$\s*$")


class Problem(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _encode_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Problem(400, "共享稿件 JSON 包含重复字段。")
        result[key] = value
    return result


def _decode_json(raw: Any) -> Any:
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise Problem(400, "共享稿件 JSON 不是有效 UTF-8。") from exc
    if not isinstance(raw, str):
        raise Problem(400, "共享稿件 JSON 无效。")
    try:
        return json.loads(
            raw,
            object_pairs_hook=_reject_duplicates,
            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("constant")),
        )
    except Problem:
        raise
    except (TypeError, ValueError, RecursionError) as exc:
        raise Problem(400, "共享稿件 JSON 无效。") from exc


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _private(st: os.stat_result) -> bool:
    return st.st_uid == os.getuid() and not st.st_mode & 0o077


def default_dir() -> Path:
    """Repository-local private state (outputs/ is ignored by Git)."""
    root = Path(
        os.environ.get("MEMORY_VLA_PAPER_MANUSCRIPT_ROOT")
        or Path(__file__).resolve().parents[1]
    )
    return root / "outputs" / "shared" / "paper_manuscript"


def _ensure_private_parents(directory: Path) -> None:
    """Create missing host-local parents without loosening existing directories."""
    directory = directory.absolute()
    missing = []
    current = directory
    while not current.exists():
        missing.append(current)
        if current.parent == current:
            break
        current = current.parent
    for path in reversed(missing):
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            pass
        st = path.lstat()
        if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode) or st.st_uid != os.getuid():
            raise Problem(503, "共享稿件账本目录权限无效。")
    st = directory.lstat()
    if not _private(st):
        raise Problem(503, "共享稿件账本目录权限无效。")


@contextmanager
def ledger(directory: Path, write: bool = False):
    """Private host-local SQLite ledger with an advisory exclusive lock."""
    directory = Path(directory)
    if write:
        _ensure_private_parents(directory)
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        if write:
            raise
        yield None
        return
    try:
        if not _private(os.fstat(fd)):
            raise Problem(503, "共享稿件账本权限无效。")
        fcntl.flock(fd, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        path = directory / "manuscripts.sqlite3"
        is_new = False
        try:
            st = path.lstat()
            if not (stat.S_ISREG(st.st_mode) and _private(st) and st.st_nlink == 1):
                raise Problem(503, "共享稿件账本格式无效。")
        except FileNotFoundError:
            if not write:
                yield None
                return
            checker = os.open(
                path, os.O_EXCL | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600
            )
            os.close(checker)
            is_new = True
        mode = "rw" if write else "ro"
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            if write:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
            if is_new:
                db.execute(
                    """CREATE TABLE revision(
                        revision_id TEXT PRIMARY KEY,
                        paper_id TEXT NOT NULL,
                        base_revision_id TEXT NOT NULL,
                        paper_revision TEXT NOT NULL,
                        manuscript_sha256 TEXT NOT NULL,
                        base_text_sha256 TEXT NOT NULL,
                        base_section_sha256 TEXT NOT NULL,
                        section_path TEXT NOT NULL,
                        section_sha256 TEXT NOT NULL,
                        before_text TEXT NOT NULL,
                        after_text TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )"""
                )
                db.execute(
                    """CREATE TABLE comment(
                        comment_id TEXT PRIMARY KEY,
                        paper_id TEXT NOT NULL,
                        revision_id TEXT NOT NULL,
                        manuscript_sha256 TEXT NOT NULL,
                        section_path TEXT NOT NULL,
                        anchor_quote TEXT NOT NULL,
                        body TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )"""
                )
                db.commit()
                if write:
                    db.execute("BEGIN IMMEDIATE")
            if write:
                db.execute("""CREATE TABLE IF NOT EXISTS draft(
                    paper_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    manuscript_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )""")
            try:
                yield db
            except BaseException:
                if write:
                    db.rollback()
                raise
            else:
                if write:
                    db.commit()
    finally:
        os.close(fd)


def _section_key(path: Any) -> tuple[str, ...]:
    if isinstance(path, tuple):
        path = list(path)
    elif isinstance(path, str):
        try:
            path = json.loads(path)
        except (TypeError, ValueError) as exc:
            raise Problem(400, "章节路径无效。") from exc
    if (
        not isinstance(path, list)
        or not path
        or len(path) > 16
        or any(not isinstance(item, str) or not item.strip() or len(item) > 240 for item in path)
    ):
        raise Problem(400, "章节路径无效。")
    return tuple(path)


def _manifest(root: Path) -> dict[str, Any]:
    raw = trace._obj(
        json.loads(trace._read(root, "paper/traceability/manifest.json", "paper/traceability"))
    )
    papers = raw.get("papers")
    if raw.get("schema") != trace.SCHEMA or not isinstance(papers, list) or not 0 <= len(papers) <= 8:
        raise Problem(503, "论文登记清单格式无效。")
    return raw


def _documents(root: Path, db=None):
    raw = _manifest(root)
    papers = raw["papers"]
    result = []
    seen = set()
    for paper in papers:
        paper = trace._obj(paper)
        paper_id = paper.get("paper_id")
        if not trace._exact(trace.ID, paper_id) or paper_id in seen:
            raise Problem(503, "论文身份无效或重复。")
        seen.add(paper_id)
        title = paper.get("title")
        if not isinstance(title, str) or not 0 < len(title) <= 200:
            raise Problem(503, "论文标题无效。")
        path, revisions = trace._revisions(paper)
        current, digest = revisions[0]
        doc = trace._draft(root, path, revisions[0], True)
        if doc.get("state") != "verified_snapshot":
            raise Problem(503, "冻结稿件暂不可读，无法建立共享工作稿。")
        result.append(
            {
                "paper": paper,
                "paper_id": paper_id,
                "title": title,
                "path": path,
                "revisions": revisions,
                "current": current,
                "digest": digest,
                "text": doc["text"],
            }
        )
    # Older ledgers have no draft table. Reads never run a migration.
    if db is not None and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='draft'"
    ).fetchone():
        for row in db.execute("SELECT * FROM draft ORDER BY rowid"):
            paper_id, title, text, digest = (row[k] for k in
                ("paper_id", "title", "text", "manuscript_sha256"))
            if paper_id in seen:
                raise Problem(409, "本地草稿与冻结稿件身份冲突，需显式迁移。")
            if (not trace._exact(trace.ID, paper_id)
                    or _sha256_text(text) != digest
                    or not 0 < len(text.encode("utf-8")) <= MAX_TEXT):
                raise Problem(503, "本地草稿登记校验失败。")
            seen.add(paper_id)
            meta = dict(version_id="draft-v1", id="draft-initial",
                        label="未冻结初稿", summary="", revision="draft:" + digest,
                        url=None, current=True)
            result.append(dict(paper={"paper_id":paper_id, "version_id":"draft-v1"},
                paper_id=paper_id, title=title, path=None, revisions=[(meta,digest)],
                current=meta, digest=digest, text=text, source_kind="local_draft"))
    return result


def _reject_duplicate_sections(text: str) -> None:
    seen = set()
    for path, _chunk in _split_sections(text):
        if path in seen:
            raise Problem(409, "稿件存在重复章节路径，无法安全定位修改。")
        seen.add(path)


def _current_entry(docs, paper_id: str):
    for entry in docs:
        if entry["paper_id"] == paper_id:
            return entry
    raise Problem(404, "找不到已登记的论文稿件。")


def _current_id_from_manifest(root: Path, docs) -> str | None:
    raw = _manifest(root)
    ids = [entry["paper_id"] for entry in docs]
    explicit = raw.get("current_paper_id")
    if explicit is not None:
        return explicit if explicit in ids else None
    return ids[0] if len(ids) == 1 else None


def _overrides(db, paper_id: str, base: dict[str, Any]) -> list[dict[str, Any]]:
    if db is None:
        return []
    rows = db.execute(
        """SELECT * FROM revision
           WHERE paper_id=? AND base_revision_id=? AND paper_revision=? AND manuscript_sha256=?
           ORDER BY rowid ASC""",
        (
            paper_id,
            base["id"],
            base["revision"],
            base["manuscript_sha256"],
        ),
    )
    return [dict(row) for row in rows]


def _comments(db, paper_id: str, base: dict[str, Any], section_paths=None):
    if db is None:
        return []
    rows = db.execute(
        """SELECT * FROM comment
           WHERE paper_id=? AND revision_id=? AND manuscript_sha256=?
           ORDER BY rowid ASC""",
        (paper_id, base["id"], base["manuscript_sha256"]),
    )
    allowed = set(_section_key(path) for path in section_paths) if section_paths else None
    out = []
    for row in rows:
        item = dict(row)
        try:
            path = tuple(json.loads(item["section_path"]))
        except (TypeError, ValueError):
            continue
        if allowed is not None and path not in allowed:
            continue
        out.append(
            {
                "comment_id": item["comment_id"],
                "section_path": list(path),
                "anchor_quote": item["anchor_quote"],
                "body": item["body"],
                "created_at": item["created_at"],
                "updated_at": item["updated_at"],
            }
        )
    return out


def _split_sections(text: str):
    """Return (path, raw chunk) pairs with original whitespace and newlines."""
    if not text:
        return [((), "")]
    lines = text.splitlines(keepends=True)
    offsets = []
    pos = 0
    for line in lines:
        offsets.append((pos, pos + len(line), line))
        pos += len(line)
    headings = []
    ancestry: list[tuple[int, str]] = []
    fence = None
    in_math = False
    for start, _end, raw in offsets:
        line = raw.rstrip("\r\n")
        if fence:
            close = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
            if close and close.group(1)[0] == fence[0] and len(close.group(1)) >= len(fence):
                fence = None
            continue
        if _MATH.match(line):
            in_math = not in_math
            continue
        if in_math:
            continue
        opener = _FENCE.match(line)
        if opener:
            fence = opener.group(1)
            continue
        heading = _HEADING.match(line)
        if heading:
            level, label = len(heading.group(1)), heading.group(2).strip()
            while ancestry and ancestry[-1][0] >= level:
                ancestry.pop()
            ancestry.append((level, label))
            path = tuple(label for _, label in ancestry[1:]) or (label,)
            headings.append((start, path))
    if not headings:
        return [((), text)]
    sections = []
    for index, (start, path) in enumerate(headings):
        end = headings[index + 1][0] if index + 1 < len(headings) else len(text)
        sections.append((path, text[start:end]))
    if headings[0][0] > 0:
        sections.insert(0, ((), text[: headings[0][0]]))
    return sections


def _section_map(text: str):
    result = {}
    for path, chunk in _split_sections(text):
        if path in result:
            raise Problem(409, "稿件存在重复的章节路径，无法安全定位修改。")
        result[path] = chunk
    return result


def _section_heading(text: str) -> tuple[int, str] | None:
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            return len(match.group(1)), match.group(2).strip()
    return None


def _resolve_section(sections: dict[tuple[str, ...], str], key: tuple[str, ...]) -> tuple[tuple[str, ...], str]:
    """Resolve exact paths, unique path suffixes, then a unique heading label."""
    if key in sections:
        return key, sections[key]
    matched = [path for path in sections if path and path[-len(key):] == key]
    if not matched and len(key) == 1:
        matched = [path for path in sections if path and path[-1] == key[0]]
    if not matched and len(key) == 1:
        matched = [path for path in sections if path and key[0] in path[-1]]
    if len(matched) == 1:
        return matched[0], sections[matched[0]]
    if len(matched) > 1:
        raise Problem(409, "章节路径不唯一，请提供更完整的章节路径。")
    raise Problem(404, "找不到指定章节。")


def _validate_section_identity(
    path: tuple[str, ...], old_text: str, new_text: str, entire_document: bool
) -> None:
    """Allow changing a single heading label, never its level or chapter structure."""
    if entire_document:
        old_segments = _split_sections(old_text)
        new_segments = _split_sections(new_text)
        if [p for p, _ in old_segments] != [p for p, _ in new_segments]:
            raise Problem(400, "整稿修改不能增删、重排或重命名章节标题；请按章节修改。")
        return
    old_segments = _split_sections(old_text)
    new_segments = _split_sections(new_text)
    if not old_segments or not new_segments or path == ():
        raise Problem(400, "章节正文结构无效。")
    if old_segments[0][0] == () or new_segments[0][0] == ():
        raise Problem(400, "不能修改章节标题或层级。")
    old_heading = _section_heading(old_segments[0][1])
    new_heading = _section_heading(new_segments[0][1])
    if (
        old_heading is None
        or new_heading is None
        or old_heading[0] != new_heading[0]
        or old_heading[1] != path[-1]
    ):
        raise Problem(400, "不能修改章节标题或层级。")
    if len(old_segments) != 1 or len(new_segments) != 1:
        raise Problem(400, "不能增删或重排章节内的子标题。")
    seen = set()
    for segment_path, _chunk in new_segments:
        if segment_path in seen:
            raise Problem(409, "章节正文不能引入重复或不可定位的标题。")
        seen.add(segment_path)


def _section_identities(base_text: str, current_text: str):
    """Map immutable base paths to current display paths, without changing the ledger.

    The edit contract preserves section order, count and heading levels. Base paths
    are stable identifiers even when a heading (or one of its ancestors) is renamed.
    """
    base = _section_map(base_text)
    current = _section_map(current_text)
    if len(base) != len(current):
        raise Problem(409, "共享工作稿章节结构与基准不一致。")
    for old, new in zip(base.values(), current.values()):
        old_heading, new_heading = _section_heading(old), _section_heading(new)
        if ((old_heading is None) != (new_heading is None)
                or (old_heading and old_heading[0] != new_heading[0])):
            raise Problem(409, "共享工作稿章节层级与基准不一致。")
    return dict(zip(base, current))


def _display_comments(comments, identities):
    return [
        {**comment, "section_path": list(identities[tuple(comment["section_path"])])}
        for comment in comments if tuple(comment["section_path"]) in identities
    ]


def _apply_section_edit(text: str, path: tuple[str, ...], new_chunk: str):
    """Replace one section by position and verify untouched chunks and hierarchy."""
    before = _split_sections(text)
    paths = [p for p, _ in before]
    if paths.count(path) != 1:
        raise Problem(409, "不能新增或删除章节。")
    index = paths.index(path)
    chunks = [chunk for _, chunk in before]
    chunks[index] = new_chunk
    result = "".join(chunks)
    after = _split_sections(result)
    if len(after) != len(before) or [chunk for _, chunk in after] != chunks:
        raise Problem(400, "修改不得影响其他章节或章节结构。")
    _section_identities(text, result)
    new_path = after[index][0]
    if new_path:
        _section_key(new_path)
    return result, new_path


def _apply_overrides(base_text: str, overrides: list[dict[str, Any]]) -> str:
    # All persisted paths identify sections in the immutable base, including
    # pre-rename revisions and comments. Replay at the same position after renames.
    base = _section_map(base_text)
    indexes = {path: idx for idx, path in enumerate(base)}
    chunks = list(base.values())
    for row in overrides:
        path = _section_key(json.loads(row["section_path"]))
        if path not in indexes:
            raise Problem(409, "共享修订引用了已不存在的章节，无法重建工作稿。")
        chunks[indexes[path]] = row["after_text"]
    current = "".join(chunks)
    _section_identities(base_text, current)
    return current


def _current_text(entry, overrides) -> str:
    return _apply_overrides(entry["text"], overrides)


def _sections_view(text: str):
    out = []
    for path, chunk in _split_sections(text):
        out.append(
            {
                "path": list(path),
                "heading": path[-1] if path else "",
                "text": chunk,
                "sha256": _sha256_text(chunk),
            }
        )
    return out


def _paper_summary(entry, overrides, comments, is_current: bool):
    current = _current_text(entry, overrides)
    return {
        "paper_id": entry["paper_id"],
        "title": entry["title"],
        **({"source_kind":"local_draft", "frozen":False} if entry.get("source_kind") else {}),
        "version_id": entry["paper"].get("version_id", entry["current"]["version_id"]),
        "manuscript": {
            "path": entry["path"],
            "revision_id": entry["current"]["id"],
            "paper_revision": entry["current"]["revision"],
            "manuscript_sha256": entry["digest"],
            "url": entry["current"]["url"],
            "label": entry["current"]["label"],
            "summary": entry["current"].get("summary", ""),
            "state": "shared_working_copy",
            "text_sha256": _sha256_text(current),
            "working_sha256": _sha256_text(current),
            "override_count": len(overrides),
        },
        "chapters": (
            [{k:v for k,v in row.items() if k != "text"} for row in _sections_view(current)]
            if entry.get("source_kind") else _sections_view(current)
        ),
        "base_revisions": [
            {
                "id": meta["id"],
                "revision": meta["revision"],
                "sha256": checksum,
                "label": meta["label"],
                "summary": meta.get("summary", ""),
                "current": meta.get("current", False),
                "url": meta.get("url"),
            }
            for meta, checksum in entry["revisions"]
        ],
        "comments_count": len(comments),
        "current": is_current,
    }


def _related(entry):
    """Return registered experiment/evidence links without live queries."""
    paper = entry["paper"]
    if entry.get("source_kind") == "local_draft":
        return {"verification":"not_frozen", "experiments":[], "versions":[],
                "checkpoints":[], "evaluations":[], "future_plans":[]}
    experiments = paper.get("experiments")
    if not isinstance(experiments, list):
        return {
            "verification": "registered_not_live_verified",
            "experiments": [],
            "versions": [],
            "checkpoints": [],
            "evaluations": [],
            "future_plans": entry["paper"].get("future_plans", []),
        }
    rows = []
    versions = {}
    checkpoints = {}
    evaluations = {}
    for item in experiments:
        item = trace._obj(item)
        evidence = item.get("evidence", [])
        if not isinstance(evidence, list):
            evidence = []
        rows.append(
            {
                "paper_experiment_id": item.get("paper_experiment_id"),
                "claim_id": item.get("claim_id"),
                "question": item.get("question"),
                "scientific_status": item.get("scientific_status"),
                "review_status": item.get("review_status"),
                "limits": item.get("limits"),
                "next": item.get("next"),
                "anchors": item.get("anchors", []),
                "evidence": evidence,
                "evidence_count": len(evidence),
            }
        )
        for value in evidence:
            value = trace._obj(value)
            for nested in (value, trace._obj(value.get("a")), trace._obj(value.get("b"))):
                version = nested.get("method_version")
                if isinstance(version, str) and version:
                    versions[version] = {"method_version": version}
                run_id = nested.get("run_id")
                sha = nested.get("checkpoint_sha256")
                if isinstance(run_id, str) and run_id:
                    checkpoints["|".join((run_id, str(sha or "")))] = {
                        "run_id": run_id,
                        "checkpoint_sha256": sha,
                        "method_version": nested.get("method_version"),
                    }
                eval_id = nested.get("eval_id")
                if isinstance(eval_id, str) and eval_id:
                    evaluations[eval_id] = {
                        "eval_id": eval_id,
                        "run_id": nested.get("run_id"),
                        "checkpoint_sha256": nested.get("checkpoint_sha256"),
                        "method_version": nested.get("method_version"),
                    }
    return {
        "verification": "registered_not_live_verified",
        "experiments": rows,
        "versions": sorted(versions.values(), key=lambda value: value["method_version"] or ""),
        "checkpoints": sorted(
            checkpoints.values(),
            key=lambda value: (value["run_id"], str(value["checkpoint_sha256"] or "")),
        ),
        "evaluations": sorted(evaluations.values(), key=lambda value: value["eval_id"]),
        "future_plans": entry["paper"].get("future_plans", []),
    }


def _base_document(entry) -> dict[str, Any]:
    return {
        "paper_id": entry["paper_id"],
        "title": entry["title"],
        "path": entry["path"],
        "revision_id": entry["current"]["id"],
        "paper_revision": entry["current"]["revision"],
        "manuscript_sha256": entry["digest"],
    }


def _unique_header(h, name: str):
    headers = h.headers.get_all(name, [])
    if len(headers) > 1:
        raise Problem(400, "共享稿件请求头重复。")
    return headers[0] if headers else None


def _loopback(value: str) -> bool:
    try:
        return value == "localhost" or ipaddress.ip_address(value).is_loopback
    except (TypeError, ValueError):
        return False


def _trusted_origin() -> str:
    raw = os.environ.get("MEMORYVLA_PAPER_MANUSCRIPT_TRUSTED_ORIGIN", TAILNET_ORIGIN)
    try:
        parsed = urlsplit(raw)
        if parsed.scheme != "https" or not parsed.netloc or parsed.path or parsed.query or parsed.fragment:
            return ""
        return raw
    except ValueError:
        return ""


def _valid_authority(host: str) -> bool:
    try:
        parsed = urlsplit("http://" + host)
        return (
            bool(parsed.hostname)
            and parsed.netloc == host
            and parsed.username is None
            and parsed.password is None
            and not parsed.path
            and not parsed.query
            and not parsed.fragment
        )
    except ValueError:
        return False


def _request_context(h, origin: str | None = None) -> tuple[bool, bool]:
    """Return (trusted_surface, browser_request) for reads and writes.

    Reads from a private tailnet host return the shared copy, while a browser
    write must be same-origin with an Origin header. No-Origin writes are only
    accepted from a loopback MCP client. Forwarding headers are never trusted.
    """
    peer = h.client_address[0] if getattr(h, "client_address", None) else ""
    if not _loopback(peer):
        return False, False
    host = _unique_header(h, "Host")
    if not host or not _valid_authority(host):
        return False, False
    site = _unique_header(h, "Sec-Fetch-Site")
    if site not in (None, "same-origin"):
        return False, False
    try:
        authority = urlsplit("http://" + host)
    except ValueError:
        return False, False
    trusted = bool(
        authority.hostname
        and (
            _loopback(authority.hostname)
            or (_trusted_origin() and _trusted_origin() == "https://" + host)
        )
    )
    if not trusted:
        return False, False
    if origin is not None:
        try:
            parsed = urlsplit(origin)
        except ValueError:
            return False, True
        same = (
            parsed.netloc.lower() == host.lower()
            and parsed.scheme in ("https", "http")
            and not (
                parsed.username
                or parsed.password
                or parsed.path
                or parsed.query
                or parsed.fragment
            )
        )
        return trusted and same, True
    return trusted, False


def _require_write_context(h, intent: str):
    origin = _unique_header(h, "Origin")
    trusted, _browser = _request_context(h, origin)
    if not trusted:
        raise Problem(403, "只能在已授权的工作台或 MCP 中修改共享稿件。")
    if origin is not None and not _browser:
        raise Problem(403, "共享稿件写操作必须与工作台同源。")
    if _unique_header(h, "X-MemoryVLA-Paper-Intent") != intent:
        raise Problem(403, "共享稿件写操作缺少预期来源标识。")
    if any(
        _unique_header(h, name) is not None
        for name in (
            "Forwarded",
            "Via",
            "Proxy-Connection",
            "X-Real-IP",
            "X-Forwarded-For",
            "X-Forwarded-Host",
            "X-Forwarded-Proto",
        )
    ):
        raise Problem(403, "共享稿件写操作不能经过代理。")
    media = (_unique_header(h, "Content-Type") or "").lower().replace(" ", "")
    length = _unique_header(h, "Content-Length") or ""
    if (
        media not in ("application/json", "application/json;charset=utf-8")
        or _unique_header(h, "Transfer-Encoding") is not None
        or _unique_header(h, "Content-Encoding") is not None
        or _unique_header(h, "Expect") is not None
        or not re.fullmatch(r"[0-9]{1,7}", length)
        or not 1 <= int(length) <= MAX_BODY
    ):
        raise Problem(400, "共享稿件请求格式无效。")
    data = _decode_json(h.rfile.read(int(length)))
    if not isinstance(data, dict):
        raise Problem(400, "共享稿件请求必须为 JSON 对象。")
    return data


def _allowed_query_keys(route: str) -> set[str]:
    if route == ROUTE:
        return set()
    if route == ROUTE + "/content":
        return {"paper_id", "section"}
    if route == ROUTE + "/history":
        return {"paper_id", "section_path", "offset", "limit", "include_text"}
    raise Problem(404, "没有这个共享稿件读取入口。")


def _query(h, route: str) -> dict[str, Any]:
    raw = urlsplit(h.path)
    if raw.fragment:
        raise Problem(400, "共享稿件查询参数无效。")
    allowed = _allowed_query_keys(route)
    if "?" in h.path and not raw.query:
        raise Problem(400, "共享稿件查询参数无效。")
    try:
        pairs = parse_qsl(
            raw.query,
            keep_blank_values=True,
            strict_parsing=bool(raw.query),
            max_num_fields=12,
        )
    except ValueError as exc:
        raise Problem(400, "共享稿件查询参数无效。") from exc
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out or key not in allowed or value == "":
            raise Problem(400, "共享稿件查询参数无效或重复。")
        out[key] = value
    if "paper_id" in out and not trace._exact(trace.ID, out["paper_id"]):
        raise Problem(400, "paper_id 无效。")
    if route == ROUTE + "/content" and "paper_id" not in out:
        raise Problem(400, "content 需要 paper_id。")
    if route == ROUTE + "/history" and "paper_id" not in out:
        raise Problem(400, "history 需要 paper_id。")
    if route == ROUTE + "/history":
        if "offset" in out:
            if not trace._exact(r"[0-9]{1,4}", out["offset"]):
                raise Problem(400, "offset 无效。")
            out["offset"] = int(out["offset"])
        if "limit" in out:
            if not trace._exact(r"[0-9]{1,3}", out["limit"]):
                raise Problem(400, "limit 无效。")
            out["limit"] = int(out["limit"])
            if not 1 <= out["limit"] <= MAX_PAGE:
                raise Problem(400, "limit 必须为 1 到 100。")
        if "include_text" in out:
            if out["include_text"] not in ("0", "1", "true", "false"):
                raise Problem(400, "include_text 无效。")
            out["include_text"] = out["include_text"] in ("1", "true")
    return out


def _base(entry) -> dict[str, str]:
    return {
        "id": entry["current"]["id"],
        "revision": entry["current"]["revision"],
        "manuscript_sha256": entry["digest"],
    }


def _validate_scope(data: dict[str, Any]):
    required = {"paper_id", "revision_id", "paper_revision", "manuscript_sha256"}
    if not required <= set(data):
        raise Problem(400, "稿件身份字段不完整。")
    paper_id = data.get("paper_id")
    revision_id = data.get("revision_id")
    paper_revision = data.get("paper_revision")
    digest = data.get("manuscript_sha256")
    if (
        not trace._exact(trace.ID, paper_id)
        or not trace._exact(trace.ID, revision_id)
        or not trace._exact(r"(?:[0-9a-f]{40}|draft:[0-9a-f]{64})", paper_revision)
        or not trace._exact(trace.SHA, digest)
    ):
        raise Problem(400, "稿件身份字段无效。")
    return paper_id, revision_id, paper_revision, digest


def _preview_digest(payload: dict[str, Any]) -> str:
    return _sha256_bytes(_encode_json(payload))


def _create(root: Path, directory: Path, data: dict[str, Any]):
    allowed = {"paper_id", "title", "text", "preview", "preview_sha256"}
    if set(data) - allowed:
        raise Problem(400, "新建稿件包含不支持的字段。")
    paper_id, title = data.get("paper_id"), data.get("title")
    if (not trace._exact(trace.ID, paper_id) or not isinstance(title, str)
            or not title.strip() or len(title) > 200 or any(ord(c) < 32 for c in title)):
        raise Problem(400, "稿件 ID 或标题无效。")
    title = title.strip()
    text = data.get("text", f"# {title}\n\n## 摘要\n\n## 引言\n\n## 方法\n\n## 实验\n\n## 结论\n\n## 参考文献\n")
    if (not isinstance(text, str) or not text.strip()
            or len(text.encode("utf-8")) > MAX_TEXT
            or not any(path for path, _ in _split_sections(text))):
        raise Problem(400, "初稿必须是非空、有章节标题的 Markdown（至多 512 KiB）。")
    _reject_duplicate_sections(text)
    sections = _split_sections(text)
    if len(sections) > 256 or any(len(h) > 240 or not h.strip()
                                  for path, _ in sections for h in path):
        raise Problem(400, "新稿件章节数量或标题长度超限。")
    preview = data.get("preview", True)
    token = data.get("preview_sha256")
    if type(preview) is not bool or (preview and token is not None):
        raise Problem(400, "预览参数无效。")
    digest = _sha256_text(text)
    identity = {"paper_id":paper_id, "title":title, "manuscript_sha256":digest,
                "source_kind":"local_draft"}
    expected = _preview_digest(identity)
    if not preview and token != expected:
        raise Problem(409, "新建预览摘要已失效，请重新预览。")
    with ledger(directory, not preview) as db:
        docs = _documents(root, db)
        if any(entry["paper_id"] == paper_id for entry in docs):
            raise Problem(409, "稿件 ID 已登记，不能覆盖。")
        if len(docs) >= 8:
            raise Problem(409, "稿件登记数量已达上限。")
        if not preview:
            db.execute("INSERT INTO draft VALUES(?,?,?,?,?)",
                       (paper_id,title,text,digest,_now()))
            entry = _current_entry(_documents(root, db), paper_id)
            if entry["text"] != text or entry["title"] != title:
                raise Problem(503, "新建稿件回读失败，事务已回滚。")
    return {"ok":True, "status":"preview" if preview else "created",
            **identity, "revision_id":"draft-initial", "paper_revision":"draft:" + digest,
            "working_sha256":digest, "preview_sha256":expected,
            "chapters":_sections_view(text), "frozen":False,
            "readback":{"verified":True} if not preview else None}


def _update_body(data: dict[str, Any]):
    allowed = {
        "paper_id",
        "revision_id",
        "paper_revision",
        "manuscript_sha256",
        "expected_working_sha256",
        "section_path",
        "text",
        "replace",
        "edits",
        "rollback_revision_id",
        "reason",
        "preview",
        "preview_sha256",
    }
    if set(data) - allowed:
        raise Problem(400, "修改请求包含不支持的字段。")
    operation_keys = {
        key for key in ("text", "replace", "edits", "rollback_revision_id") if key in data
    }
    if len(operation_keys) > 1:
        raise Problem(400, "text、replace/edit 与回滚只能选择一种修改方式。")
    paper_id, revision_id, paper_revision, digest = _validate_scope(data)
    expected = data.get("expected_working_sha256")
    if not trace._exact(trace.SHA, expected):
        raise Problem(409, "需要当前共享工作稿摘要，已拒绝无基线的修改。")
    preview_flag = data.get("preview", True)
    if type(preview_flag) is not bool:
        raise Problem(400, "preview 必须为布尔值。")
    preview_token = data.get("preview_sha256")
    if preview_flag and preview_token is not None:
        raise Problem(400, "预览请求不能携带 preview_sha256。")
    if preview_flag is False and not trace._exact(trace.SHA, preview_token):
        raise Problem(400, "提交修改需要与预览匹配的 preview_sha256。")
    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip() or len(reason) > MAX_REASON:
        raise Problem(400, "修改原因不能为空，且不得超过限制。")
    path = _section_key(data.get("section_path"))
    if "rollback_revision_id" in data:
        rev = data.get("rollback_revision_id")
        if not trace._exact(trace.ID, rev):
            raise Problem(400, "回滚修订 ID 无效。")
        operations = {"rollback": rev}
    elif "text" in data:
        text = data.get("text")
        if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > MAX_TEXT:
            raise Problem(400, "章节正文不能为空，且不得超过 512 KiB。")
        operations = {"text": text}
    elif "replace" in data:
        replace = data.get("replace")
        if not isinstance(replace, dict) or set(replace) != {"find", "replace"}:
            raise Problem(400, "replace 需要 find 与 replace。")
        find, replacement = replace.get("find"), replace.get("replace")
        if (
            not isinstance(find, str)
            or not find
            or len(find) > MAX_TEXT
            or not isinstance(replacement, str)
            or len(replacement.encode("utf-8")) > MAX_TEXT
        ):
            raise Problem(400, "段落替换参数无效。")
        operations = {"replace": {"find": find, "replace": replacement}}
    elif "edits" in data:
        edits = data.get("edits")
        if not isinstance(edits, list) or not 1 <= len(edits) <= 40:
            raise Problem(400, "edits 需要 1 到 40 项段落替换。")
        normalized = []
        for edit in edits:
            if not isinstance(edit, dict) or set(edit) != {"find", "replace"}:
                raise Problem(400, "edits 项必须包含 find 与 replace。")
            find, replacement = edit["find"], edit["replace"]
            if (
                not isinstance(find, str)
                or not find
                or len(find) > MAX_TEXT
                or not isinstance(replacement, str)
                or len(replacement.encode("utf-8")) > MAX_TEXT
            ):
                raise Problem(400, "edits 项参数无效。")
            normalized.append({"find": find, "replace": replacement})
        operations = {"edits": normalized}
    else:
        raise Problem(400, "修改需要章节 text、replace/edit 或 rollback_revision_id。")
    return (
        paper_id,
        revision_id,
        paper_revision,
        digest,
        expected,
        path,
        operations,
        reason,
        preview_flag,
        preview_token,
    )


def _apply_operations(before: str, operations: dict[str, Any]) -> str:
    if "text" in operations:
        return operations["text"]
    if "replace" in operations:
        edits = [operations["replace"]]
    elif "edits" in operations:
        edits = operations["edits"]
    else:
        raise Problem(400, "修改操作无效。")
    current = before
    for edit in edits:
        find, replacement = edit["find"], edit["replace"]
        count = current.count(find)
        if count != 1:
            raise Problem(409, "替换原文未在当前章节中唯一命中，已拒绝修改。")
        current = current.replace(find, replacement, 1)
    return current


def _preview(root: Path, directory: Path, data: dict[str, Any]):
    (
        paper_id,
        revision_id,
        paper_revision,
        digest,
        expected,
        path,
        operations,
        reason,
        _preview_flag,
        _token,
    ) = _update_body(data)
    with ledger(directory, False) as db:
        docs = _documents(root, db)
        entry = _current_entry(docs, paper_id)
        base = _base(entry)
        if (revision_id, paper_revision, digest) != (
            base["id"], base["revision"], base["manuscript_sha256"],
        ):
            raise Problem(409, "稿件基准已变化，请重新读取当前稿件。")
        overrides = _overrides(db, paper_id, base)
    current_text = _current_text(entry, overrides)
    _reject_duplicate_sections(current_text)
    if _sha256_text(current_text) != expected:
        raise Problem(409, "共享工作稿已有更新，请刷新后再预览。")
    old_sections = _section_map(current_text)
    path, before = _resolve_section(old_sections, path)
    identities = _section_identities(entry["text"], current_text)
    stable_path = next(key for key, value in identities.items() if value == path)
    entire_document = path == () and len(old_sections) == 1
    _validate_section_identity(path, before, before, entire_document)
    if "rollback" in operations:
        rollback_index, rollback = next(
            (
                (index, row)
                for index, row in enumerate(overrides)
                if row["revision_id"] == operations["rollback"]
                and tuple(json.loads(row["section_path"])) == stable_path
            ),
            (None, None),
        )
        if rollback is None:
            raise Problem(404, "找不到该章节可回滚的修订。")
        prior = [
            row
            for row in overrides[:rollback_index]
            if tuple(json.loads(row["section_path"])) == stable_path
        ]
        after = prior[-1]["after_text"] if prior else rollback["before_text"]
    else:
        after = _apply_operations(before, operations)
    if not after.strip() or len(after.encode("utf-8")) > MAX_TEXT:
        raise Problem(400, "修改后的章节正文超出限制。")
    _validate_section_identity(path, before, after, entire_document)
    if before == after:
        raise Problem(409, "修改与当前章节相同，没有可提交的差异。")
    new_current, new_path = _apply_section_edit(current_text, path, after)
    comparison = compare_markdown(before, after)
    if comparison["summary"]["row_count"] == 0:
        raise Problem(409, "修改与当前章节相同，没有可提交的差异。")
    after_sha = _sha256_text(after)
    preview_payload = {
        "paper_id": paper_id,
        "revision_id": revision_id,
        "paper_revision": paper_revision,
        "manuscript_sha256": digest,
        "expected_working_sha256": expected,
        "section_path": list(path),
        "before_sha256": _sha256_text(before),
        "after_sha256": after_sha,
        "reason_sha256": _sha256_text(reason),
    }
    return {
        "ok": True,
        "status": "preview",
        "paper_id": paper_id,
        "revision_id": revision_id,
        "paper_revision": paper_revision,
        "manuscript_sha256": digest,
        "expected_working_sha256": expected,
        "section_path": list(path),
        "new_section_path": list(new_path),
        "before": before,
        "after": after,
        "before_sha256": _sha256_text(before),
        "after_sha256": after_sha,
        "comparison": comparison,
        "preview_sha256": _preview_digest(preview_payload),
        "preview_payload": preview_payload,
        "conflict_check": {
            "base_matches": True,
            "working_matches": True,
            "section_matches": True,
        },
        "chapter_revision_only": True,
        "global_version_created": False,
    }


def _commit(root: Path, directory: Path, data: dict[str, Any]):
    (
        paper_id,
        revision_id,
        paper_revision,
        digest,
        expected,
        path,
        operations,
        reason,
        _preview_flag,
        token,
    ) = _update_body(data)
    with ledger(directory, True) as db:
        docs = _documents(root, db)
        entry = _current_entry(docs, paper_id)
        base = _base(entry)
        if (revision_id, paper_revision, digest) != (
            base["id"], base["revision"], base["manuscript_sha256"],
        ):
            raise Problem(409, "稿件基准已变化，请重新读取当前稿件。")
        overrides = _overrides(db, paper_id, base)
        current_text = _current_text(entry, overrides)
        _reject_duplicate_sections(current_text)
        if len(overrides) >= MAX_OVERRIDE_ENTRIES:
            raise Problem(409, "共享稿件章节修订数量已达上限。")
        if _sha256_text(current_text) != expected:
            raise Problem(409, "共享工作稿已有更新，提交已拒绝。")
        old_sections = _section_map(current_text)
        path, before = _resolve_section(old_sections, path)
        identities = _section_identities(entry["text"], current_text)
        stable_path = next(key for key, value in identities.items() if value == path)
        entire_document = path == () and len(old_sections) == 1
        if "rollback" in operations:
            rollback_index, rollback = next(
                (
                    (index, row)
                    for index, row in enumerate(overrides)
                    if row["revision_id"] == operations["rollback"]
                    and tuple(json.loads(row["section_path"])) == stable_path
                ),
                (None, None),
            )
            if rollback is None:
                raise Problem(404, "找不到该章节可回滚的修订。")
            prior = [
                row
                for row in overrides[:rollback_index]
                if tuple(json.loads(row["section_path"])) == stable_path
            ]
            after = prior[-1]["after_text"] if prior else rollback["before_text"]
        else:
            after = _apply_operations(before, operations)
        if not after.strip() or len(after.encode("utf-8")) > MAX_TEXT:
            raise Problem(400, "修改后的章节正文超出限制。")
        _validate_section_identity(path, before, after, entire_document)
        if before == after:
            raise Problem(409, "修改与当前章节相同，没有可提交的差异。")
        new_current, new_path = _apply_section_edit(current_text, path, after)
        preview_payload = {
            "paper_id": paper_id,
            "revision_id": revision_id,
            "paper_revision": paper_revision,
            "manuscript_sha256": digest,
            "expected_working_sha256": expected,
            "section_path": list(path),
            "before_sha256": _sha256_text(before),
            "after_sha256": _sha256_text(after),
            "reason_sha256": _sha256_text(reason),
        }
        if _preview_digest(preview_payload) != token:
            raise Problem(409, "预览摘要已失效，请重新预览。")
        base_sections = _section_map(entry["text"])
        base_section_sha256 = _sha256_text(base_sections[stable_path])
        created_at = _now()
        revision_id_new = "msr_" + hashlib.sha256(
            _encode_json(
                {
                    **preview_payload,
                    "created_at": created_at,
                    "sequence": len(overrides) + 1,
                }
            )
        ).hexdigest()[:24]
        db.execute(
            """INSERT INTO revision(
                revision_id,paper_id,base_revision_id,paper_revision,manuscript_sha256,
                base_text_sha256,base_section_sha256,section_path,section_sha256,
                before_text,after_text,reason,created_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                revision_id_new,
                paper_id,
                base["id"],
                base["revision"],
                base["manuscript_sha256"],
                _sha256_text(entry["text"]),
                base_section_sha256,
                json.dumps(list(stable_path), ensure_ascii=False, separators=(",", ":")),
                _sha256_text(after),
                before,
                after,
                reason,
                created_at,
            ),
        )
        after_overrides = _overrides(db, paper_id, base)
        after_text = _current_text(entry, after_overrides)
        stored = db.execute(
            "SELECT after_text, section_sha256, section_path FROM revision WHERE revision_id=?",
            (revision_id_new,),
        ).fetchone()
        expected_after = _sha256_text(after_text)
        if (
            stored is None
            or stored["after_text"] != after
            or stored["section_sha256"] != _sha256_text(after)
            or _sha256_text(after_text) == expected
            or len(after_overrides) != len(overrides) + 1
        ):
            raise Problem(503, "修改写入回读校验失败，事务已回滚。")
        rebuilt_sections = _section_map(after_text)
        if after_text != new_current or rebuilt_sections.get(new_path) != after:
            raise Problem(503, "修改后的章节回读不一致，事务已回滚。")
        span = compare_markdown(before, after)
        result = {
            "ok": True,
            "status": "committed",
            "paper_id": paper_id,
            "revision_id": revision_id_new,
            "base_revision_id": base["id"],
            "paper_revision": base["revision"],
            "manuscript_sha256": base["manuscript_sha256"],
            "section_path": list(new_path),
            "previous_section_path": list(path),
            "before_sha256": _sha256_text(before),
            "after_sha256": _sha256_text(after),
            "working_sha256": expected_after,
            "comparison": span,
            "created_at": created_at,
            "readback": {
                "verified": True,
                "section_sha256": stored["section_sha256"],
                "working_sha256": expected_after,
                "override_count": len(after_overrides),
            },
            "preview_sha256": token,
            "chapter_revision_only": True,
            "global_version_created": False,
        }
    return result


def _history(root: Path, directory: Path, query: dict[str, Any]):
    paper_id = query.get("paper_id")
    if not trace._exact(trace.ID, paper_id):
        raise Problem(400, "history 需要 paper_id。")
    path = None
    if "section_path" in query:
        try:
            path = _section_key(json.loads(query["section_path"]))
        except (TypeError, ValueError) as exc:
            raise Problem(400, "section_path 无效。") from exc
    offset = int(query.get("offset", 0))
    limit = int(query.get("limit", 30))
    include_text = bool(query.get("include_text", False))
    with ledger(directory, False) as db:
        entry = _current_entry(_documents(root, db), paper_id)
        base = _base(entry)
        rows = _overrides(db, paper_id, base)
        current_text = _current_text(entry, rows)
        _reject_duplicate_sections(current_text)
        identities = _section_identities(entry["text"], current_text)
        stable_path = None
        if path is not None:
            path, _chunk = _resolve_section(_section_map(current_text), path)
            stable_path = next(key for key, value in identities.items() if value == path)
        comments = _display_comments(
            _comments(db, paper_id, base, [stable_path] if stable_path else None), identities
        )
    selected = []
    for row in rows:
        row_path = tuple(json.loads(row["section_path"]))
        if stable_path is not None and row_path != stable_path:
            continue
        selected.append((identities[row_path], row))
    selected.reverse()
    total = len(selected)
    page = selected[offset : offset + limit]
    revisions = []
    for row_path, row in page:
        item = {
            "revision_id": row["revision_id"],
            "base_revision_id": row["base_revision_id"],
            "paper_revision": row["paper_revision"],
            "manuscript_sha256": row["manuscript_sha256"],
            "section_path": list(row_path),
            "before_sha256": _sha256_text(row["before_text"]),
            "after_sha256": row["section_sha256"],
            "reason": row["reason"],
            "created_at": row["created_at"],
            "comparison": compare_markdown(row["before_text"], row["after_text"]),
            "chapter_revision_only": True,
            "global_version_created": False,
        }
        if include_text:
            item["before"] = row["before_text"]
            item["after"] = row["after_text"]
        revisions.append(item)
    return {
        "ok": True,
        "status": "ok",
        "paper_id": paper_id,
        "base_revision_id": base["id"],
        "paper_revision": base["revision"],
        "manuscript_sha256": base["manuscript_sha256"],
        "section_path": list(path) if path else None,
        "revisions": revisions,
        "total": total,
        "offset": offset,
        "limit": limit,
        "next_offset": offset + limit if offset + limit < total else None,
        "include_text": include_text,
        "comments": comments,
    }


def _comments_body(data: dict[str, Any]):
    allowed = {
        "paper_id",
        "revision_id",
        "paper_revision",
        "manuscript_sha256",
        "section_path",
        "anchor_quote",
        "body",
        "comment_id",
        "expected_updated_at",
        "action",
    }
    if set(data) - allowed:
        raise Problem(400, "批注请求包含不支持的字段。")
    paper_id, revision_id, paper_revision, digest = _validate_scope(data)
    path = _section_key(data.get("section_path"))
    action = data.get("action", "create")
    if action not in ("create", "update", "delete"):
        raise Problem(400, "批注操作无效。")
    body = data.get("body", "")
    quote = data.get("anchor_quote", "")
    if action != "delete":
        if (
            not isinstance(body, str)
            or not body.strip()
            or len(body) > MAX_NOTE
            or not isinstance(quote, str)
            or not quote.strip()
            or len(quote) > 600
        ):
            raise Problem(400, "批注正文和原文摘录无效。")
    else:
        if not isinstance(body, str) or len(body) > MAX_NOTE:
            raise Problem(400, "删除批注请求无效。")
        if not isinstance(quote, str) or len(quote) > 600:
            raise Problem(400, "删除批注请求无效。")
    return paper_id, revision_id, paper_revision, digest, path, action, quote, body


def _comment_write(root: Path, directory: Path, data: dict[str, Any]):
    paper_id, revision_id, paper_revision, digest, path, action, quote, body = _comments_body(data)
    comment_id = data.get("comment_id")
    expected = data.get("expected_updated_at")
    with ledger(directory, True) as db:
        entry = _current_entry(_documents(root, db), paper_id)
        base = _base(entry)
        if (revision_id, paper_revision, digest) != (
            base["id"], base["revision"], base["manuscript_sha256"],
        ):
            raise Problem(409, "批注绑定的稿件基准已变化。")
        overrides = _overrides(db, paper_id, base)
        current_text = _current_text(entry, overrides)
        _reject_duplicate_sections(current_text)
        sections = _section_map(current_text)
        path, section_text = _resolve_section(sections, path)
        identities = _section_identities(entry["text"], current_text)
        display_path = path
        path = next(key for key, value in identities.items() if value == display_path)
        if action != "delete" and quote.strip() and quote not in section_text:
            raise Problem(409, "批注原文摘录不在当前章节中，请刷新后再试。")
        if action == "create":
            if comment_id is not None:
                raise Problem(400, "新建批注不能指定已有 comment_id。")
            if len(_comments(db, paper_id, base)) >= MAX_NOTES:
                raise Problem(409, "共享批注数量已达上限。")
            created_at = _now()
            comment_id = "note_" + hashlib.sha256(
                _encode_json(
                    {
                        "paper_id": paper_id,
                        "revision_id": revision_id,
                        "path": list(path),
                        "body": body,
                        "at": created_at,
                    }
                )
            ).hexdigest()[:24]
            db.execute(
                """INSERT INTO comment(
                    comment_id,paper_id,revision_id,manuscript_sha256,section_path,
                    anchor_quote,body,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?)""",
                (
                    comment_id,
                    paper_id,
                    revision_id,
                    digest,
                    json.dumps(list(path), ensure_ascii=False, separators=(",", ":")),
                    quote,
                    body,
                    created_at,
                    created_at,
                ),
            )
            status = "created"
        else:
            if not trace._exact(trace.ID, comment_id) or not isinstance(expected, str):
                raise Problem(400, "修改或删除批注需要 comment_id 与 expected_updated_at。")
            row = db.execute(
                "SELECT * FROM comment WHERE comment_id=? AND paper_id=? AND revision_id=? AND manuscript_sha256=?",
                (comment_id, paper_id, revision_id, digest),
            ).fetchone()
            if row is None or row["updated_at"] != expected:
                raise Problem(409, "批注已变化，请刷新后重试。")
            if tuple(json.loads(row["section_path"])) != path:
                raise Problem(400, "批注章节不匹配。")
            if action == "update":
                updated_at = _now()
                if updated_at <= expected:
                    # CAS token must change even when two operations land in
                    # the same second; otherwise a stale client could pass.
                    stamp_base, sep, counter = expected.rpartition("~")
                    if not sep:
                        stamp_base, counter = expected, ""
                    try:
                        sequence = int(counter) + 1 if counter else 1
                    except ValueError:
                        sequence = 1
                    updated_at = f"{stamp_base}~{sequence:06d}"
                db.execute(
                    """UPDATE comment
                       SET body=?, anchor_quote=?, section_path=?, updated_at=?
                       WHERE comment_id=? AND paper_id=? AND revision_id=? AND manuscript_sha256=?""",
                    (
                        body,
                        quote,
                        json.dumps(list(path), ensure_ascii=False, separators=(",", ":")),
                        updated_at,
                        comment_id,
                        paper_id,
                        revision_id,
                        digest,
                    ),
                )
                status = "updated"
            else:
                db.execute(
                    "DELETE FROM comment WHERE comment_id=? AND paper_id=? AND revision_id=? AND manuscript_sha256=?",
                    (comment_id, paper_id, revision_id, digest),
                )
                status = "deleted"
        verified = db.execute(
            "SELECT * FROM comment WHERE comment_id=? AND paper_id=? AND revision_id=? AND manuscript_sha256=?",
            (comment_id, paper_id, revision_id, digest),
        ).fetchone()
        if action == "delete":
            if verified is not None:
                raise Problem(503, "删除批注后回读不一致，事务已回滚。")
            result = {"comment_id": comment_id, "deleted": True}
        else:
            if (
                verified is None
                or verified["body"] != body
                or verified["anchor_quote"] != quote
                or tuple(json.loads(verified["section_path"])) != path
            ):
                raise Problem(503, "批注保存后回读不一致，事务已回滚。")
            result = {
                "comment_id": comment_id,
                "section_path": list(display_path),
                "anchor_quote": verified["anchor_quote"],
                "body": verified["body"],
                "created_at": verified["created_at"],
                "updated_at": verified["updated_at"],
            }
        persisted = _comments(db, paper_id, base, [path])
        if action == "delete":
            if any(item["comment_id"] == comment_id for item in persisted):
                raise Problem(503, "删除批注回读不一致，事务已回滚。")
        elif not any(
            item["comment_id"] == comment_id
            and item["body"] == body
            and item["anchor_quote"] == quote
            for item in persisted
        ):
            raise Problem(503, "批注保存后回读不一致，事务已回滚。")
    return {
        "ok": True,
        "status": status,
        "paper_id": paper_id,
        "revision_id": revision_id,
        "paper_revision": paper_revision,
        "manuscript_sha256": digest,
        "comment": result,
        "readback": {"verified": True},
    }


def _content_payload(docs, entry, overrides, comments, path: tuple[str, ...] | None = None):
    current_text = _current_text(entry, overrides)
    _reject_duplicate_sections(current_text)
    base = _base(entry)
    docs_sections = _sections_view(current_text)
    identities = _section_identities(entry["text"], current_text)
    comments = _display_comments(comments, identities)
    section_payload = None
    if path is not None:
        sections = {tuple(section["path"]): section for section in docs_sections}
        resolved, _chunk = _resolve_section(
            {key: value["text"] for key, value in sections.items()}, path
        )
        path = resolved
        section_payload = sections[path]
    common = {
        "ok": True,
        "schema": SCHEMA,
        "paper_id": entry["paper_id"],
        "title": entry["title"],
        "revision_id": entry["current"]["id"],
        "paper_revision": entry["current"]["revision"],
        "manuscript_sha256": entry["digest"],
        "working_sha256": _sha256_text(current_text),
        "state": "shared_working_copy",
        **({"source_kind":"local_draft", "frozen":False} if entry.get("source_kind") else {}),
        "related": _related(entry),
        "current": True,
        "docs": {
            "count": len(docs),
            "paper_ids": [doc["paper_id"] for doc in docs],
        },
    }
    if path is not None:
        if section_payload is None:
            raise Problem(404, "找不到指定章节。")
        return {
            **common,
            "section": section_payload,
            "comments": [
                comment for comment in comments if tuple(comment["section_path"]) == path
            ],
            "base_revision_id": base["id"],
        }
    return {
        **common,
        "text": current_text,
        "chapters": docs_sections,
        "comments": comments,
        "overrides": overrides,
        "base_revision_id": base["id"],
        "revisions": [
            {
                "revision_id": row["revision_id"],
                "section_path": list(identities[tuple(json.loads(row["section_path"]))]),
                "reason": row["reason"],
                "created_at": row["created_at"],
                "sha256": row["section_sha256"],
            }
            for row in overrides
        ],
    }


def handle_get(h, root: Path, directory: Path | None = None):
    directory = (
        Path(getattr(h, "paper_manuscript_state_dir", default_dir()))
        if directory is None
        else Path(directory)
    )
    route = urlsplit(h.path).path
    try:
        trusted, _browser = _request_context(h, None)
        if not trusted:
            raise Problem(403, "只能从已授权的工作台或 MCP 读取共享稿件。")
        query = _query(h, route)
        if route == ROUTE:
            result = []
            with ledger(directory, False) as db:
                docs = _documents(root, db)
                current_id = _current_id_from_manifest(root, docs)
                for entry in docs:
                    base = _base(entry)
                    overrides = _overrides(db, entry["paper_id"], base)
                    comments = _comments(db, entry["paper_id"], base)
                    result.append(
                        _paper_summary(
                            entry, overrides, comments, entry["paper_id"] == current_id
                        )
                    )
            selection = (
                "explicit_or_single_paper"
                if current_id
                else ("empty" if not result else "ambiguous")
            )
            payload = {
                "ok": True,
                "schema": SCHEMA,
                "papers": result,
                "total": len(result),
                "current_paper_id": current_id,
                "current_selection": selection,
            }
            if not result:
                payload["empty"] = True
                payload["message"] = "当前暂无已登记论文稿件。"
            return h._json(payload)
        paper_id = query["paper_id"]
        with ledger(directory, False) as db:
            docs = _documents(root, db)
            entry = _current_entry(docs, paper_id)
            base = _base(entry)
            overrides = _overrides(db, paper_id, base)
            comments = _comments(db, paper_id, base)
        if route == ROUTE + "/content":
            path = None
            if "section" in query:
                try:
                    path = _section_key(json.loads(query["section"]))
                except (TypeError, ValueError) as exc:
                    raise Problem(400, "章节路径无效。") from exc
            return h._json(_content_payload(docs, entry, overrides, comments, path))
        if route == ROUTE + "/history":
            return h._json(_history(root, directory, query))
        raise Problem(404, "没有这个共享稿件读取入口。")
    except Problem as exc:
        h._json({"ok": False, "error": str(exc)}, exc.status)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        h._json({"ok": False, "error": "共享稿件存储暂不可用。"}, 503)


def handle(h, root: Path, write: bool = False, directory: Path | None = None):
    directory = (
        Path(getattr(h, "paper_manuscript_state_dir", default_dir()))
        if directory is None
        else Path(directory)
    )
    try:
        if not write:
            return handle_get(h, root, directory)
        route = urlsplit(h.path).path
        if route == ROUTE + "/create":
            data = _require_write_context(h, "manuscript-create")
            return h._json(_create(root, directory, data), 200)
        if route == ROUTE + "/update":
            data = _require_write_context(h, "manuscript-update")
            if data.get("preview", True) is True:
                result = _preview(root, directory, data)
            else:
                result = _commit(root, directory, data)
            h._json(result, 200)
            return
        if route == ROUTE + "/comments":
            data = _require_write_context(h, "manuscript-comments")
            result = _comment_write(root, directory, data)
            h._json(result, 200)
            return
        raise Problem(404, "没有这个共享稿件写入口。")
    except Problem as exc:
        h._json({"ok": False, "error": str(exc)}, exc.status)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        h._json({"ok": False, "error": "共享稿件存储暂不可用。"}, 503)
