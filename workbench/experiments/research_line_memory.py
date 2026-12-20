"""Revisioned, opt-in working memory for exact registered research graph lines.

No experiment state or transcript is written. Scientific prose is never
interpreted as instructions or a new score.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import re
import sqlite3

from .research_graph import GraphConflict, PAPER1_TOPIC_ID


LINE = re.compile(r"rg-[A-Za-z0-9_-]{1,96}")
FIELDS = {"objective": 600, "verified": 2400, "hypotheses": 1600, "next_step": 1600, "sources": 1800}
SCOPES = frozenset(("all", "b1k", "b1k2026", "libero", "mikasa", "simpler"))
SCHEMA = "research-line-memory-v1"
USE = "research_context_not_authorization"

# The current paper summary is concise user-facing text, not an operator log.
# Keep the legacy fields and validation for all other nodes.
_PAPER_PRIVATE = re.compile(
    r"(?i)(?:sandbox:|file:|(?<![A-Za-z0-9_.-])/(?:home|workspace|nvme\d*|tmp|var|mnt|root)/"
    r"|\.codex[\\/]|【(?:任务|目的|范围|衔接|上下文)】|system prompt)"
)


def _paper_progress(memory):
    if memory["hypotheses"] or memory["sources"]:
        raise ValueError("论文线当前摘要只接收研究主线、步骤和 Agent 进展")
    for key in ("objective", "next_step", "verified"):
        if _PAPER_PRIVATE.search(memory[key]):
            raise ValueError("论文线只记录简短进展，不录内部路径或原始派发指令")
    if len(memory["objective"].splitlines()) > 1:
        raise ValueError("请用一句话说明 AI 在研究什么")
    if len([line for line in memory["next_step"].splitlines() if line.strip()]) > 5:
        raise ValueError("请保留最关键的几步")
    roles = set()
    for line in memory["verified"].splitlines():
        if not line.strip():
            continue
        role, separator, summary = line.partition("｜")
        role, summary = role.strip(), summary.strip()
        if not separator or not role or not summary or len(role) > 24 or len(summary) > 140 or role in roles:
            raise ValueError("每位 Agent 只保留一行，格式为：角色｜一句进展或卡点")
        roles.add(role)
    if len(roles) > 12:
        raise ValueError("只保留当前论文线的关键 Agent")


def _item(value):
    return {key: value[key] for key in ("id", "kind", "title", "scope", "parent")}


def _find(graph, line):
    if not isinstance(line, str) or not LINE.fullmatch(line):
        raise ValueError("研究线标识不正确")
    item = next((x for x in graph["items"] if x["id"] == line and x["kind"] in ("topic", "scheme")), None)
    if item is None:
        raise LookupError("未找到该研究线")
    return item


def _db_path(store):
    return Path(store.path).with_name("research_line_memory.sqlite3")


def _db(store, *, write=False):
    path = _db_path(store)
    if path.is_symlink():
        raise ValueError("研究线记忆索引不正确")
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if path.is_symlink() or not path.is_file():
                raise ValueError("研究线记忆索引不正确")
        else:
            os.close(fd)
        db = sqlite3.connect(path, timeout=4)
        db.execute("CREATE TABLE IF NOT EXISTS memory(line TEXT NOT NULL, scope TEXT NOT NULL, kind TEXT NOT NULL, revision INTEGER NOT NULL, "
                   " updated_at TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY(line, scope, kind, revision))")
    elif not path.is_file():
        return None
    else:
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=4)
    return db


def _entry(row):
    return None if row is None else {"revision": row[0], "updated_at": row[1], **json.loads(row[2])}


def catalog(store, scope, offset=0, limit=25):
    if scope not in SCOPES or type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("请提供有效的研究范围和分页")
    graph = store.read(persist_history_migration=False)
    items = [x for x in graph["items"] if LINE.fullmatch(x["id"]) and (scope == "all" or x["scope"] == scope)]
    titles = {x["id"]: x["title"] for x in graph["items"]}
    data = [{**_item(x), "topic_title": titles.get(x["parent"])} for x in items[offset:offset + limit]]
    return {"schema": SCHEMA, "scope": scope, "total": len(items), "items": data,
            "next_offset": offset + len(data) if offset + len(data) < len(items) else None}


def read(store, line, *, history_limit=10):
    if type(history_limit) is not int or not 1 <= history_limit <= 20:
        raise ValueError("历史条数须在 1 至 20 之间")
    with store.lock:
        graph = store.read(persist_history_migration=False)
        item = _find(graph, line)
        scope = item["scope"]
        children = {x["id"] for x in graph["items"] if x["scope"] == scope and x["parent"] == line}
        schemes = children if item["kind"] == "topic" else {line}
        # Bounded exact references from the authoritative graph, not user prose.
        refs = list(dict.fromkeys(x["record"] for x in graph["links"]
                                  if x["scope"] == scope and x["scheme"] in schemes))
        db = _db(store)
        try:
            rows = ([] if db is None else db.execute("SELECT revision, updated_at, body FROM memory "
                    "WHERE line=? AND scope=? AND kind=? ORDER BY revision DESC LIMIT ?", (line, scope, item["kind"], history_limit)).fetchall())
        finally:
            if db is not None:
                db.close()
        return {"schema": SCHEMA, "use": USE, "line": _item(item), "revision": rows[0][0] if rows else 0,
                "current": _entry(rows[0]) if rows else None,
                "history": [_entry(row) for row in rows[1:]], "record_refs": [ref for ref in refs if len(ref) <= 512][:30], "record_count": len(refs)}


def change_payload(payload):
    if not isinstance(payload, dict) or set(payload) != {"line", "expected_revision", "expected_scope", "expected_kind", "memory"}:
        raise ValueError("请提供研究线、原版本和记忆内容")
    if not isinstance(payload["line"], str) or not LINE.fullmatch(payload["line"]):
        raise ValueError("研究线标识不正确")
    if type(payload["expected_revision"]) is not int or payload["expected_revision"] < 0:
        raise ValueError("记忆版本不正确")
    if (not isinstance(payload["expected_scope"], str) or payload["expected_scope"] not in SCOPES) or payload["expected_kind"] not in ("topic", "scheme"):
        raise ValueError("研究线范围不正确")
    memory = payload["memory"]
    if not isinstance(memory, dict) or set(memory) != set(FIELDS):
        raise ValueError("记忆字段不正确")
    normalized = {}
    for key, max_length in FIELDS.items():
        val = memory[key]
        if not isinstance(val, str) or len(val) > max_length or "\x00" in val:
            raise ValueError("记忆内容格式不正确或过长")
        normalized[key] = val.strip()
    if not any(normalized.values()):
        raise ValueError("请至少填写一项内容")
    if payload["line"] == PAPER1_TOPIC_ID:
        _paper_progress(normalized)
    return {**payload, "memory": normalized}


def append(store, payload):
    data = change_payload(payload)
    line = data["line"]
    with store.lock:
        item = _find(store.read(persist_history_migration=False), line)
        scope, kind = item["scope"], item["kind"]
        if (scope, kind) != (data["expected_scope"], data["expected_kind"]):
            raise GraphConflict("研究线范围已变更，请重新读取")
        db = _db(store, write=True)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT revision, body FROM memory WHERE line=? AND scope=? AND kind=? ORDER BY revision DESC LIMIT 1",
                                 (line, scope, kind)).fetchone()
                revision = row[0] if row else 0
                if revision != data["expected_revision"]:
                    raise GraphConflict("研究线记忆已更新。请重新读取后再保存，原内容未被覆盖。")
                if row is None or json.loads(row[1]) != data["memory"]:
                    db.execute("INSERT INTO memory(line, scope, kind, revision, updated_at, body) VALUES (?,?,?,?,?,?)",
                               (line, scope, kind, revision + 1, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                json.dumps(data["memory"], ensure_ascii=False, separators=(",", ":"))))
        finally:
            db.close()
        return read(store, line, history_limit=5)
