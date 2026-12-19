"""Recoverable workbench history deletions. Frozen evidence, notes and Git stay intact."""
from pathlib import Path
import sqlite3

from workbench import paper_traceability as trace
from workbench.paper_plan_review import (
    Problem, _json_bytes, _request_origin, _unique_header, _write_context, default_dir, ledger,
)

BASE = "/api/paper-revision-trash"


def _allowed(root):
    papers = trace.traceability(root, None, None, view="reader")["papers"]
    result = set()
    for paper in papers:
        versions = set()
        for rev in paper["revisions"]:
            version = rev["version_id"]
            if version in versions and not rev["current"]:
                result.add((paper["paper_id"], rev["id"], rev["revision"]))
            versions.add(version)
    return result


def _snapshot(db, allowed):
    if db is None or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='revision_trash'").fetchone():
        return []
    return [dict(paper_id=p, id=i, revision=r) for p, i, r in db.execute(
        "SELECT paper, id, rev FROM revision_trash ORDER BY rowid DESC") if (p, i, r) in allowed]


def handle(h, root, write=False):
    try:
        if h.path != BASE or not _write_context(h, _unique_header(h, "Origin")):
            raise Problem(403, "仅限工作台访问。")
        directory = Path(getattr(h, "paper_history_state_dir", default_dir().with_name("memoryvla-paper-history")))
        if write:
            if not _request_origin(h, "history") or _unique_header(h, "X-MemoryVLA-Paper-Intent") != "revision-trash":
                raise Problem(403, "请在工作台内操作。")
            size = _unique_header(h, "Content-Length") or ""
            if (not trace._exact(r"[0-9]{1,4}", size) or not 0 < int(size) <= 2048 or
                _unique_header(h, "Content-Type") != "application/json" or
                any(_unique_header(h, k) is not None for k in ("Transfer-Encoding", "Content-Encoding"))):
                raise Problem(400, "无效的修订请求。")
            data = _json_bytes(h.rfile.read(int(size)))
            if (not isinstance(data, dict) or set(data) != {"paper_id", "id", "revision", "action"}
                    or data["action"] not in ("delete", "restore")
                    or not all(trace._exact(trace.ID, data[k]) for k in ("paper_id", "id"))
                    or not trace._exact(r"[a-f0-9]{40}", data["revision"])):
                raise Problem(400, "修订标识有误。")
            key = (data["paper_id"], data["id"], data["revision"])
        with ledger(directory, write) as db:
            allowed = _allowed(root)
            if write:
                if key not in allowed:
                    raise Problem(409, "不能删除当前稿、正式版本的最新稿或未登记的修订。")
                db.execute("CREATE TABLE IF NOT EXISTS revision_trash("
                           "paper TEXT, id TEXT, rev TEXT, PRIMARY KEY(paper,id,rev))")
                if data["action"] == "delete":
                    db.execute("INSERT OR IGNORE INTO revision_trash VALUES(?,?,?)", key)
                else:
                    db.execute("DELETE FROM revision_trash WHERE paper=? AND id=? AND rev=?", key)
            items = _snapshot(db, allowed)
        return h._json(dict(deleted=items))
    except Problem as exc:
        status, error = exc.status, str(exc)
    except (KeyError, ValueError, TypeError, IndexError, RecursionError, OSError, sqlite3.Error):
        status, error = 503, "修订历史暂不可用，请刷新后重试。"
    h.close_connection = True
    return h._json({"error": error}, status)
