"""Editable, paper-wide daily roadmap; separate from versioned proposal approvals."""
from datetime import date
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import parse_qsl, urlsplit

from workbench import paper_plan_review as plans
from workbench.paper_handoff import _json_bytes, _request_origin, _unique_header

ROUTE = plans.BASE + "/roadmap"
FIELDS = {"date", "title", "status", "prs", "experiments", "conclusion"}
STATES = {"planned", "in_progress", "done", "blocked"}
MAX_ENTRIES = 1000


def invalid(message):
    return plans.Problem(400, message)


def clean(row):
    if not isinstance(row, dict) or set(row) != FIELDS:
        raise invalid("请提供日期、标题、状态、PR、实验编号和结论。")
    day = row["date"]
    try:
        if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
            raise ValueError
    except ValueError:
        raise invalid("日期须为有效的 YYYY-MM-DD。") from None
    if not isinstance(row["status"], str) or row["status"] not in STATES:
        raise invalid("未知的研究路线状态。")

    def text(key, size, required=False):
        value = row[key]
        if (not isinstance(value, str) or len(value) > size or required and not value.strip()
                or any(ord(ch) < 32 and ch not in "\n\t" for ch in value)):
            raise invalid("标题或结论不合法。")
        return value.strip()

    def refs(key, pattern):
        values = row[key]
        if (not isinstance(values, list) or len(values) > 20 or not all(
                isinstance(s, str) and re.fullmatch(pattern, s) for s in values)):
            raise invalid("请检查 PR 或实验编号（各最多 20 项）。")
        return list(dict.fromkeys(values))

    return dict(date=day, title=text("title", 160, True), status=row["status"],
                prs=refs("prs", r"[1-9][0-9]{0,9}"),
                experiments=refs("experiments", r"[A-Za-z0-9][A-Za-z0-9_./:\-]{0,127}"),
                conclusion=text("conclusion", 1000))


def groups(db, paper, order):
    if db is None or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='daily_roadmap'").fetchone():
        return []
    sorting = "ASC" if order == "asc" else "DESC"
    rows = db.execute("SELECT id,version,day,data FROM daily_roadmap WHERE paper=? AND day<>'' "
                      f"ORDER BY day {sorting}, rowid ASC", (paper,))
    result = []
    for key, version, day, data in rows:
        if not result or result[-1]["date"] != day:
            result.append(dict(date=day, entries=[]))
        result[-1]["entries"].append(dict(json.loads(data), id=key, version=version))
    return result


def change(db, paper, key, expected, row):
    db.execute("""CREATE TABLE IF NOT EXISTS daily_roadmap(
        paper TEXT NOT NULL, id TEXT NOT NULL, day TEXT NOT NULL, version INTEGER NOT NULL,
        data TEXT NOT NULL, PRIMARY KEY(paper,id))""")
    data = json.dumps(row, ensure_ascii=False)
    if expected == 0:
        if db.execute("SELECT 1 FROM daily_roadmap WHERE paper=? AND id=?", (paper, key)).fetchone():
            raise plans.Problem(409, "该条目已保存，请刷新。")
        if db.execute("SELECT count(*) FROM daily_roadmap WHERE paper=? AND day<>''", (paper,)).fetchone()[0] >= MAX_ENTRIES:
            raise plans.Problem(409, "已达到此稿件的路线条目上限。")
        db.execute("INSERT INTO daily_roadmap VALUES(?,?,?,?,?)", (paper, key, row["date"], 1, data))
    else:
        updated = db.execute("UPDATE daily_roadmap SET day=?,version=version+1,data=? "
                             "WHERE paper=? AND id=? AND version=? AND day<>''",
                             (row["date"], data, paper, key, expected))
        if not updated.rowcount:
            raise plans.Problem(409, "条目不存在或已被更新，请刷新后再编辑。")
    return dict(row, id=key, version=expected+1)


def handle(h, root, write=False):
    try:
        if not plans._write_context(h):
            raise plans.Problem(403, "每日路线仅限本机或已登记的私有工作台。")
        directory = Path(getattr(h, "paper_plan_state_dir", plans.default_dir()))
        if not write:
            try:
                pairs = parse_qsl(urlsplit(h.path).query, strict_parsing=True, keep_blank_values=True, max_num_fields=5)
            except ValueError:
                raise invalid("查询参数无效。") from None
            query = dict(pairs)
            order = query.pop("order", "desc")
            if len(dict(pairs)) != len(pairs) or order not in ("asc", "desc"):
                raise invalid("排序仅支持 asc 或 desc，参数不可重复。")
            scope = plans._identity(query)
            plans.definitions(root, scope, manuscript_dir=plans._manuscript_dir(h))
            with plans.ledger(directory, False) as db:
                result = groups(db, scope["paper_id"], order)
            return h._json(dict(groups=result, order=order, **scope))
        if (h.path != ROUTE or not _request_origin(h, "decision")
                or not plans._write_context(h, _unique_header(h, "Origin"))
                or _unique_header(h, "X-MemoryVLA-Paper-Intent") != "edit-roadmap"):
            raise plans.Problem(403, "请从受信任工作台编辑路线。")
        length = _unique_header(h, "Content-Length") or ""
        if (not re.fullmatch(r"[0-9]{1,5}", length) or not 0 < int(length) <= 32768
                or (_unique_header(h, "Content-Type") or "").lower().replace(" ", "") not in
                   ("application/json", "application/json;charset=utf-8")
                or any(_unique_header(h, k) is not None for k in ("Transfer-Encoding", "Content-Encoding"))):
            raise invalid("请提交有效 JSON。")
        try:
            body = _json_bytes(h.rfile.read(int(length)))
        except (ValueError, RecursionError):
            raise invalid("无效或重复的 JSON 字段。") from None
        fields = {"scope", "id", "expected_version"}
        delete = isinstance(body, dict) and set(body) == fields | {"action"} and body["action"] == "delete"
        if not delete and (not isinstance(body, dict) or set(body) != fields | {"entry"}):
            raise invalid("路线请求字段不完整。")
        scope = plans._identity(body["scope"])
        key, expected = body["id"], body["expected_version"]
        if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
            raise invalid("条目 ID 须为 32 位小写十六进制。")
        if type(expected) is not int or not 0 <= expected < 2**53-1:
            raise invalid("版本无效。")
        if delete and expected == 0:
            raise invalid("删除需要已有条目的版本。")
        row = None if delete else clean(body["entry"])
        plans.definitions(root, scope, manuscript_dir=plans._manuscript_dir(h))
        with plans.ledger(directory, True) as db:
            plans.definitions(root, scope, manuscript_dir=plans._manuscript_dir(h))
            if delete:
                # Keep the ID reserved: a late client must never resurrect or delete a new row (ABA).
                exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='daily_roadmap'").fetchone()
                if not exists or not db.execute(
                    "UPDATE daily_roadmap SET day='', data='null', version=version+1 "
                    "WHERE paper=? AND id=? AND version=? AND day<>''", (scope["paper_id"], key, expected)
                ).rowcount:
                    raise plans.Problem(409, "条目不存在或已被更新，请刷新后再删除。")
            else:
                result = change(db, scope["paper_id"], key, expected, row)
        if delete:
            return h._json(dict(deleted=key, version=expected+1, **scope))
        return h._json(dict(entry=result, **scope), 201 if expected == 0 else 200)
    except plans.Problem as exc:
        code, message = exc.status, str(exc)
    except (OSError, ValueError, TypeError, KeyError, RecursionError, sqlite3.Error):
        code, message = 503, "路线存储或稿件暂不可核验。"
    h.close_connection = True
    return h._json(dict(error=message), code)
