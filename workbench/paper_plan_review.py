"""Human review of manuscript proposals. No scheduler, mutation of papers, or job authorization."""
from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import sqlite3
import stat
from urllib.parse import parse_qsl, urlsplit

from workbench import paper_traceability as trace
from workbench.paper_compare import _parse as parse_manuscript
from workbench.paper_handoff import _json_bytes, _request_origin, _unique_header

BASE = "/api/paper-plan-review"
IDENTITY = {"paper_id", "revision_id", "paper_revision", "manuscript_sha256"}
SCHEMA = "memoryvla.paper-plan-review.v1"
# Deployment documented in docs/workbench/install-app.md; this is a tailnet-only
# TLS proxy on this machine, not an identity asserted by a forwarding header.
TAILNET_ORIGIN = "https://server-4090.tailf0df2c.ts.net:8443"
STATES = {"pending", "approved", "needs_revision"}


class Problem(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _identity(scope):
    if (not isinstance(scope, dict) or set(scope) != IDENTITY
            or not all(trace._exact(trace.ID, scope[k]) for k in ("paper_id", "revision_id"))
            or not trace._exact(r"(?:[0-9a-f]{40}|draft:[0-9a-f]{64})", scope["paper_revision"])
            or not trace._exact(trace.SHA, scope["manuscript_sha256"])):
        raise Problem(400, "稿件身份不完整，请重新打开当前版本。")
    return scope


def _manuscript_dir(h):
    value = getattr(h, "paper_manuscript_state_dir", None)
    return Path(value) if value is not None else None


def _local_draft_definitions(scope, *, manuscript_dir=None):
    from workbench import paper_manuscript as manuscripts
    state_dir = Path(manuscript_dir) if manuscript_dir is not None else manuscripts.default_dir()
    try:
        with manuscripts.ledger(state_dir, False) as db:
            if db is None or not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='draft'"
            ).fetchone():
                raise Problem(404, "没有这份登记稿件。")
            row = db.execute(
                "SELECT paper_id, text, manuscript_sha256 FROM draft WHERE paper_id=?",
                (scope["paper_id"],),
            ).fetchone()
    except manuscripts.Problem as exc:
        raise Problem(exc.status, str(exc)) from None
    if row is None:
        raise Problem(404, "没有这份登记稿件。")
    text, digest = row["text"], row["manuscript_sha256"]
    if (not trace._exact(trace.ID, row["paper_id"])
            or not isinstance(text, str) or not trace._exact(trace.SHA, digest)
            or not 0 < len(text.encode("utf-8")) <= manuscripts.MAX_TEXT
            or manuscripts._sha256_text(text) != digest):
        raise Problem(503, "本地草稿登记校验失败。")
    if ("draft-initial", "draft:" + digest, digest) != (
            scope["revision_id"], scope["paper_revision"], scope["manuscript_sha256"]):
        raise Problem(404, "没有这份登记稿件。")
    return {}


def _s(text, n):
    return isinstance(text, str) and 0 < len(text.strip()) <= n and len(text) <= n


def definitions(root, scope, *, manuscript_dir=None):
    """Verify the current immutable snapshot, claim + revision registrations and proposal content."""
    _identity(scope)
    raw = _json_bytes(trace._read(root, "paper/traceability/manifest.json", "paper/traceability"))
    papers = raw["papers"]
    if raw["schema"] != trace.SCHEMA or not isinstance(papers, list) or not 0 <= len(papers) <= 8:
        raise ValueError("invalid registry")
    matches = [p for p in papers if p["paper_id"] == scope["paper_id"]]
    if not matches:
        if scope["paper_revision"].startswith("draft:"):
            return _local_draft_definitions(scope, manuscript_dir=manuscript_dir)
        raise Problem(404, "没有这份登记稿件。")
    if len(matches) != 1:
        raise ValueError("ambiguous paper")
    paper = matches[0]
    path, revisions = trace._revisions(paper)
    current, digest = revisions[0]
    if ((current["id"], current["revision"], digest) !=
            (scope["revision_id"], scope["paper_revision"], scope["manuscript_sha256"])):
        raise Problem(409, "稿件版本已变更；旧版本不能审批，请打开当前版本。")
    doc = trace._draft(root, path, revisions[0], True)
    if doc["state"] != "verified_snapshot":
        raise Problem(409, "冻结稿件未核验，不能审批。")
    sections, truncated = parse_manuscript(doc["text"])
    if truncated:
        raise Problem(409, "稿件超过锚点核验范围，不能审批。")
    revs = {r[0]["id"] for r in revisions}
    claims = {}
    if not isinstance(paper["experiments"], list) or len(paper["experiments"]) > 30:
        raise ValueError("invalid experiments")
    for exp in paper["experiments"]:
        claim = exp["claim_id"]
        if not trace._exact(trace.ID, claim) or claim in claims:
            raise ValueError("invalid claim")
        claims[claim] = (exp.get("question"), [a for a in trace._reader_anchors(exp, revs)
                                             if a["revision_id"] == current["id"]])
    result = {}
    rows = paper.get("future_plans", [])
    if not isinstance(rows, list) or len(rows) > 30:
        raise ValueError("invalid plans")
    for p in rows:
        if not isinstance(p, dict) or set(p) != {
            "plan_id", "claim_id", "revision_id", "title", "proposal", "acceptance", "prerequisites"
        }:
            raise ValueError("invalid plan")
        key = p["plan_id"]
        claim_text, anchors = claims.get(p["claim_id"], (None, []))
        if (not trace._exact(trace.ID, key) or key in result or p["revision_id"] != current["id"]
            or not _s(claim_text, 1600) or not anchors
            or not all(_s(p[k], n) for k, n in (("title", 160), ("proposal", 1600), ("acceptance", 1000)))
            or not isinstance(p["prerequisites"], list) or len(p["prerequisites"]) > 8
            or not all(_s(t, 400) for t in p["prerequisites"])):
            raise ValueError("unregistered plan or claim")
        # Do not treat an existing revision string as proof that a claim can be
        # located. Each proposal target must still resolve uniquely in this text.
        for anchor in anchors:
            norm = lambda text: " ".join(text.split())
            matched_sections = [s for s in sections if norm(s.title) == norm(anchor["heading"])]
            quote = anchor.get("quote")
            if len(matched_sections) != 1 or (quote and sum(
                norm(b.text).count(norm(quote)) for b in matched_sections[0].blocks
                if b.kind != "verbatim") != 1):
                raise Problem(409, "关联论点未在这版稿件中唯一定位，不能审批。")
        encoded = json.dumps([SCHEMA, scope, p, claim_text, anchors], ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode()
        result[key] = dict(p, fingerprint=hashlib.sha256(encoded).hexdigest())
    return result


def _private(st):
    return st.st_uid == os.getuid() and not st.st_mode & 0o077


def default_dir():
    return Path(os.environ.get("XDG_STATE_HOME") or (Path.home()/".local/state")) / "memoryvla-paper-plan-review"


@contextmanager
def ledger(directory, write):
    """Private, host-local append-only SQLite log. Reading a new workspace creates no files."""
    if write:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        if write:
            raise
        yield None
        return
    try:
        if not _private(os.fstat(fd)):
            raise OSError("private directory required")
        fcntl.flock(fd, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        path = directory / "decisions.sqlite3"
        new = False
        try:
            st = path.lstat()
            if not (stat.S_ISREG(st.st_mode) and _private(st) and st.st_nlink == 1):
                raise OSError("invalid ledger")
        except FileNotFoundError:
            if not write:
                yield None
                return
            os.close(os.open(path, os.O_EXCL | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
            new = True
        mode = "rw" if write else "ro"
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, uri=True)) as db:
            db.row_factory = sqlite3.Row
            if write:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
            if new:
                db.execute("""CREATE TABLE decision(
                    fingerprint TEXT NOT NULL, paper_id TEXT NOT NULL, revision_id TEXT NOT NULL,
                    paper_revision TEXT NOT NULL, manuscript_sha256 TEXT NOT NULL, plan_id TEXT NOT NULL,
                    claim_id TEXT NOT NULL, version INTEGER NOT NULL, decision TEXT NOT NULL,
                    reason TEXT NOT NULL, at TEXT NOT NULL, PRIMARY KEY(fingerprint,version))""")
            if new:
                db.commit()  # A rejected first decision must not leave an uninitialized store.
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
    finally:
        os.close(fd)


def _snapshot(db, fp):
    rows = [] if db is None else [dict(row) for row in db.execute(
        "SELECT version,decision,reason,at FROM decision WHERE fingerprint=? ORDER BY version DESC LIMIT 5", (fp,))]
    latest = rows[0] if rows else dict(version=0, decision="pending", reason="", at=None)
    return dict(version=latest["version"], status=latest["decision"], history=rows)


def _loop(host):
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _write_context(h, origin=None):
    # A loopback Host alone can be supplied by a remote HTTP client; require
    # the actual peer to be loopback too. Never infer it from X-Forwarded-*.
    if not _loop(h.client_address[0]):
        return False
    host = _unique_header(h, "Host")
    if not host:
        return False
    authority = urlsplit("http://" + host)
    if (not authority.hostname or authority.netloc != host or authority.username is not None
            or authority.password is not None or authority.path or authority.query or authority.fragment):
        return False
    if _loop(authority.hostname):
        return True
    allowed = os.environ.get("MEMORYVLA_PAPER_REVIEW_TRUSTED_ORIGIN", TAILNET_ORIGIN)
    configured = urlsplit(allowed)
    return (configured.scheme == "https" and allowed == "https://" + host
            and (origin is None or origin == allowed))


def handle(h, root, write=False):
    try:
        route = urlsplit(h.path)
        if not write:
            if route.path != BASE:
                raise Problem(404, "没有这个计划入口。")
            if not route.query:
                raw = _json_bytes(trace._read(root, "paper/traceability/manifest.json", "paper/traceability"))
                papers = raw.get("papers") if isinstance(raw, dict) else None
                if (not isinstance(raw, dict) or raw.get("schema") != trace.SCHEMA
                        or not isinstance(papers, list) or not 0 <= len(papers) <= 8):
                    raise ValueError("invalid registry")
                if not papers:
                    return h._json(dict(
                        schema=SCHEMA,
                        paper_id=None,
                        revision_id=None,
                        paper_revision=None,
                        manuscript_sha256=None,
                        can_review=False,
                        empty=True,
                        message="当前暂无已登记论文稿件。",
                        plans=[],
                    ))
            pairs = parse_qsl(route.query, strict_parsing=True, keep_blank_values=True, max_num_fields=4)
            scope = _identity(dict(pairs))
            if scope["paper_revision"].startswith("draft:") and not _write_context(h):
                raise Problem(403, "本地草稿仅限私有工作台。")
            plans = definitions(root, scope, manuscript_dir=_manuscript_dir(h))
            directory = Path(getattr(h, "paper_plan_state_dir", default_dir()))
            private_view = _write_context(h)
            if private_view:
                with ledger(directory, False) as db:
                    listing = [dict(p, **_snapshot(db, p["fingerprint"])) for p in plans.values()]
            else:
                # An unregistered origin may read the Git-backed proposals only,
                # never local review activity, timestamps, user notes or counts.
                listing = [dict(p, status="private", version=None, history=[]) for p in plans.values()]
            return h._json(dict(schema=SCHEMA, **scope, can_review=private_view, plans=listing))
        if (h.path != BASE + "/decision" or not _request_origin(h, "decision")
                or not _write_context(h, _unique_header(h, "Origin"))
                or _unique_header(h, "X-MemoryVLA-Paper-Intent") != "review-plan"):
            raise Problem(403, "只能在本机或已登记的私有 HTTPS 工作台确认计划。")
        length = _unique_header(h, "Content-Length") or ""
        if (not trace._exact(r"[0-9]{1,4}", length) or not 1 <= int(length) <= 4096
            or (_unique_header(h, "Content-Type") or "").lower().replace(" ", "") not in
                  ("application/json", "application/json;charset=utf-8")
            or any(_unique_header(h, k) is not None for k in ("Transfer-Encoding", "Content-Encoding"))):
            raise Problem(400, "无效的审批请求。")
        data = _json_bytes(h.rfile.read(int(length)))
        if not isinstance(data, dict) or set(data) != IDENTITY | {
            "plan_id", "fingerprint", "expected_version", "decision", "reason", "confirmed"
        }:
            raise Problem(400, "审批字段不完整。")
        scope = _identity({k: data[k] for k in IDENTITY})
        key, fp, version = data["plan_id"], data["fingerprint"], data["expected_version"]
        status, reason = data["decision"], data["reason"]
        if (data["confirmed"] is not True or not trace._exact(trace.ID, key) or not trace._exact(trace.SHA, fp)
            or type(version) is not int or not 0 <= version < 1000
            or not isinstance(status, str) or status not in STATES
            or not isinstance(reason, str) or len(reason) > 400
            or (status == "needs_revision" and not reason.strip())):
            raise Problem(400, "请确认操作；退回时请填写修改要求（400字以内）。")
        # Verify against the authoritative immutable definition, not client prose.
        plans = definitions(root, scope, manuscript_dir=_manuscript_dir(h))
        if key not in plans:
            raise Problem(404, "没有这项登记计划。")
        p = plans[key]
        if p["fingerprint"] != fp:
            raise Problem(409, "计划内容已更新，请重新阅读并确认。")
        with ledger(Path(getattr(h, "paper_plan_state_dir", default_dir())), True) as db:
            # A deploy/registration can land while this request waits behind
            # another reviewer. Revalidate inside the locked write transaction.
            locked = definitions(root, scope, manuscript_dir=_manuscript_dir(h)).get(key)
            if not locked or locked["fingerprint"] != fp:
                raise Problem(409, "等待确认期间稿件或计划已更新，请重新读取。")
            old = _snapshot(db, fp)
            if old["version"] != version or old["status"] == status:
                raise Problem(409, "计划已被更新或已是该状态，请重新读取。")
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            db.execute("INSERT INTO decision VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
                fp, scope["paper_id"], scope["revision_id"], scope["paper_revision"], scope["manuscript_sha256"],
                key, p["claim_id"], version+1, status, reason.strip(), now))
            changed = dict(p, **_snapshot(db, fp))
        return h._json(dict(schema=SCHEMA, **scope, plan=changed))
    except Problem as exc:
        code, message = exc.status, str(exc)
    except (TypeError, ValueError, KeyError, RecursionError, IndexError, OSError, sqlite3.Error):
        code, message = 503, "登记或审批记录暂不可核验，未确认修改。"
    h.close_connection = True
    return h._json({"error": message}, code)
