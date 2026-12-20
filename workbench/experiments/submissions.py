"""Local dispatch receipts that link to existing Workbench job records.

This is a write-ahead fence for submissions, not a second job manager: training
runs, queues and evaluation results remain authoritative in their native stores.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
from datetime import datetime, timezone


_KINDS = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_KEYS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,511}\Z")
_NATIVE_IDS = ("id", "job_id", "run", "run_id", "plan_id", "pipeline_id", "evaluation_id")
_NATIVE_CONTEXT = ("benchmark", "device", "checkpoint_sha256", "checkpoint_step", "folder", "output")
_PENDING = ("dispatching", "submission_unknown")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS workbench_submissions (
    registration_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    request_key TEXT NOT NULL,
    request_sha256 TEXT NOT NULL,
    context_json TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('dispatching','submitted','submission_unknown','rejected')),
    native_json TEXT,
    receipt_json TEXT,
    error_code TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (kind, request_key)
);
CREATE INDEX IF NOT EXISTS workbench_submission_fingerprint
ON workbench_submissions(kind, request_sha256, state);
"""


class SubmissionPending(ValueError):
    """A native dispatch may have occurred. This receipt must not be retried."""

    def __init__(self, registration_id):
        self.registration_id = registration_id
        super().__init__(f"作业已登记，原生提交状态待核对；勿重复启动（登记 {registration_id}）")


class SubmissionRejected(ValueError):
    """A caller has proved that its submission never crossed the launch boundary."""


class PreDispatchResourceWait(SubmissionRejected):
    """A verified temporary shortage before any native job/worker was created."""

    def __init__(self, message, *, reason="gpu_capacity", retry_after_seconds=10):
        super().__init__(message)
        self.reason = reason
        self.retry_after_seconds = retry_after_seconds


def submission_path(root):
    return Path(root) / "outputs/shared/web_launch/submission_receipts.sqlite3"


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _scope(kind, request_key, request):
    if not isinstance(kind, str) or not _KINDS.fullmatch(kind):
        raise ValueError("作业登记类型不正确")
    if not isinstance(request_key, str) or not _KEYS.fullmatch(request_key):
        raise ValueError("作业登记请求编号不正确")
    if not isinstance(request, dict):
        raise ValueError("作业登记参数必须是 JSON 对象")
    scope = hashlib.sha256(_json([kind, request_key]).encode()).hexdigest()
    digest = hashlib.sha256(_json(request).encode()).hexdigest()
    return scope, digest


def _native_receipt(receipt, extractor):
    if not isinstance(receipt, dict) or receipt.get("ok") is False or receipt.get("error"):
        return None
    if extractor is None:
        job = receipt.get("job")
        data = {**(job if isinstance(job, dict) else {}), **receipt}
    else:
        data = extractor(receipt)
    if not isinstance(data, dict):
        return None
    native = {}
    for name in (*_NATIVE_IDS, *_NATIVE_CONTEXT):
        value = data.get(name)
        if isinstance(value, str) and value.strip() and value.strip().lower() != "unknown":
            native[name] = value
        elif name == "checkpoint_step" and type(value) is int and value > 0:
            native[name] = value
    if not any(key in native for key in _NATIVE_IDS):
        return None
    return native


class SubmissionRegister:
    """Share one DB across workbench HTTP/worker instances at a given data root."""

    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def _database(self, *, write, timeout=15):
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(fd)
        try:
            info = self.path.lstat()
        except FileNotFoundError:
            if write:
                raise OSError("作业登记存储消失，未启动作业")
            yield None
            return
        if not stat.S_ISREG(info.st_mode):
            raise OSError("作业登记存储不是普通文件")
        conn = None
        try:
            if write:
                conn = sqlite3.connect(self.path, timeout=timeout)
                conn.execute("PRAGMA synchronous=FULL")
                conn.executescript(_SCHEMA)
            else:
                conn = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=timeout)
                # A reader may race the very first initialization.
                if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='workbench_submissions'").fetchone():
                    yield None
                    return
            conn.row_factory = sqlite3.Row
            yield conn
        except sqlite3.Error as exc:
            raise OSError("作业登记存储暂不可用") from exc
        finally:
            if conn is not None:
                conn.close()

    @staticmethod
    def _existing(conn, registration_id, kind, digest):
        if conn is None:
            return None
        row = conn.execute(
            "SELECT * FROM workbench_submissions WHERE registration_id=?", (registration_id,)
        ).fetchone()
        if row is not None and row["state"] != "rejected":
            if row["request_sha256"] != digest:
                raise ValueError("登记请求编号已用于不同的作业参数")
            return row
        # If a response was lost, changing the request token alone must not
        # circumvent the dispatch fence. Resolved jobs do not block intentional
        # reruns with a new key; their native availability checks still apply.
        return conn.execute(
            """SELECT * FROM workbench_submissions
               WHERE kind=? AND request_sha256=? AND state IN ('dispatching','submission_unknown')
               ORDER BY created_at LIMIT 1""",
            (kind, digest),
        ).fetchone()

    @staticmethod
    def _result(row):
        if row is None:
            return None
        if row["state"] == "submitted":
            return json.loads(row["receipt_json"])
        if row["state"] == "rejected":
            return None
        raise SubmissionPending(row["registration_id"])

    def lookup(self, kind, request_key, request):
        """Before stateful preflight: return the exact prior receipt or None."""
        registration_id, digest = _scope(kind, request_key, request)
        with self._database(write=False) as conn:
            return self._result(self._existing(conn, registration_id, kind, digest))

    replay = lookup

    def _finish(self, registration_id, *, state, native=None, receipt=None, code=None):
        with self._database(write=True) as conn, conn:
            conn.execute(
                """UPDATE workbench_submissions
                   SET state=?, native_json=?, receipt_json=?, error_code=?, updated_at=?
                   WHERE registration_id=? AND state IN ('dispatching','submission_unknown')""",
                (state, None if native is None else _json(native),
                 None if receipt is None else _json(receipt), code, _now(), registration_id),
            )
            return conn.execute(
                "SELECT * FROM workbench_submissions WHERE registration_id=?", (registration_id,)
            ).fetchone()

    def submit(self, kind, request_key, request, launch, *, context=None, native_identity=None):
        """Commit a durable fence, then call launch outside the SQLite lock once.

        An ambiguous failure is never replayed, including after process restart.
        Only a separately validated native receipt may resolve an ambiguous row.
        Use context for nonsecret, caller-curated identity metadata. The full
        request is stored only as a hash; the receipt is used for exact retries.
        """
        registration_id, digest = _scope(kind, request_key, request)
        if context is not None and not isinstance(context, dict):
            raise ValueError("作业登记上下文必须是 JSON 对象")
        with self._database(write=True) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = self._existing(conn, registration_id, kind, digest)
            if row is not None:
                return self._result(row)
            now = _now()
            inserted = conn.execute(
                """INSERT INTO workbench_submissions
                   (registration_id,kind,request_key,request_sha256,context_json,state,created_at,updated_at)
                   VALUES (?,?,?,?,?,'dispatching',?,?)
                   ON CONFLICT(registration_id) DO UPDATE
                   SET request_sha256=excluded.request_sha256, context_json=excluded.context_json,
                       state='dispatching', native_json=NULL, receipt_json=NULL, error_code=NULL,
                       updated_at=excluded.updated_at
                   WHERE workbench_submissions.state='rejected'""",
                (registration_id, kind, request_key, digest, _json(context or {}), now, now),
            )
            if inserted.rowcount != 1:
                raise SubmissionPending(registration_id)
        try:
            receipt = launch()
            native = _native_receipt(receipt, native_identity)
            if native is None:
                raise SubmissionPending(registration_id)
            row = self._finish(registration_id, state="submitted", native=native, receipt=receipt)
            return self._result(row)
        except Exception as exc:
            # Do not expose an uncertain launch as ordinary validation failure.
            # Do not store raw error text; it may include credentials.
            rejected = isinstance(exc, SubmissionRejected)
            state = "rejected" if rejected else "submission_unknown"
            code = "pre_dispatch_rejected" if rejected else (
                "native_receipt_unconfirmed" if isinstance(exc, SubmissionPending) else "dispatch_exception"
            )
            try:
                self._finish(registration_id, state=state, code=code)
            except OSError:
                # A committed dispatch fence remains even if status update fails.
                pass
            if isinstance(exc, (SubmissionPending, SubmissionRejected)):
                raise
            raise SubmissionPending(registration_id) from exc

    def reconcile(self, kind, request_key, request, verified_receipt, *, native_identity=None):
        """Record an exact independently verified receipt, without dispatch.

        Internal callers must prove the returned record belongs to this exact
        request (for example, via a matching native queue identifier). Similar
        names, checkpoints alone, and incomplete inventories are insufficient.
        """
        registration_id, digest = _scope(kind, request_key, request)
        native = _native_receipt(verified_receipt, native_identity)
        if native is None:
            raise SubmissionPending(registration_id)
        with self._database(write=False) as conn:
            row = self._existing(conn, registration_id, kind, digest)
            if row is None or row["registration_id"] != registration_id:
                raise ValueError("找不到完全匹配的待核对登记")
            if row["state"] not in _PENDING:
                return self._result(row)
        return self._result(self._finish(
            registration_id, state="submitted", native=native, receipt=verified_receipt,
        ))

    @staticmethod
    def _metadata(row):
        return dict(
            registration_id=row["registration_id"], kind=row["kind"], request_key=row["request_key"],
            request_sha256=row["request_sha256"], context=json.loads(row["context_json"]),
            state=row["state"], native=json.loads(row["native_json"]) if row["native_json"] else None,
            error_code=row["error_code"], created_at=row["created_at"], updated_at=row["updated_at"],
        )

    def describe(self, registration_id):
        """Read one exact opaque registration ID without exposing the replay receipt."""
        if not isinstance(registration_id, str) or not re.fullmatch(r"[a-f0-9]{64}", registration_id):
            raise ValueError("作业登记编号不正确")
        with self._database(write=False) as conn:
            if conn is None:
                return None
            row = conn.execute(
                "SELECT * FROM workbench_submissions WHERE registration_id=?", (registration_id,)
            ).fetchone()
            return self._metadata(row) if row is not None else None

    def list_records(self, *, kind=None, limit=None):
        """Read safe registration metadata without creating a DB or claiming a job status."""
        if kind is not None and (not isinstance(kind, str) or not _KINDS.fullmatch(kind)):
            raise ValueError("作业登记类型不正确")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("作业登记数量不正确")
        with self._database(write=False) as conn:
            if conn is None:
                return []
            sql = "SELECT * FROM workbench_submissions"
            params = []
            if kind is not None:
                sql += " WHERE kind=?"
                params.append(kind)
            sql += " ORDER BY created_at DESC,registration_id"
            if limit is not None:
                sql += " LIMIT ?"
                params.append(limit)
            rows = conn.execute(sql, params).fetchall()
        return [self._metadata(row) for row in rows]

