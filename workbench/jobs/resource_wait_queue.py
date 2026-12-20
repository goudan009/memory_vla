"""Durable resource waits for exact native A3 requests.

This is launch intent, not a second benchmark manager. A waiting row may retry
only after a typed, proven pre-dispatch resource refusal. A claimed row never
automatically launches twice, including after a control-plane restart.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from uuid import uuid4

from workbench.experiments.submissions import (
    PreDispatchResourceWait, SubmissionRegister, SubmissionRejected,
)

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{11,79}\Z")
_JOB = re.compile(r"\d{8}-\d{6}-[a-f0-9]{8}\Z")
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_STATES = frozenset(("waiting", "dispatching", "submitted", "reconciliation_required",
                    "cancelled", "failed"))
_REQUIRED = frozenset(("kind", "mode", "gpu", "notes", "episode", "seed", "max_steps",
                       "phase", "mass_scale", "pair", "positive_job", "positive_sha256",
                       "allow_a3_concurrency"))
_OPTIONAL = frozenset(("allow_idle_blender",))
_SCHEMA = """CREATE TABLE IF NOT EXISTS workbench_resource_wait (
    request_id TEXT PRIMARY KEY,
    request_json TEXT NOT NULL,
    request_sha256 TEXT NOT NULL UNIQUE,
    fingerprint TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('waiting','dispatching','submitted',
        'reconciliation_required','cancelled','failed')),
    native_id TEXT,
    claim_token TEXT,
    error_code TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    not_before REAL NOT NULL,
    CHECK (state != 'submitted' OR native_id IS NOT NULL)
)"""
_SELECT = "SELECT * FROM workbench_resource_wait"
_STALE_CLAIM_SECONDS = 300
_WAIT_REASONS = frozenset(("gpu_capacity", "formal_evaluation_reserved", "maintenance"))


def _request_id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("exact resource-wait request_id required")
    return value


def _encode_request(request):
    if (not isinstance(request, dict) or not _REQUIRED <= request.keys()
            or request.keys() - _REQUIRED - _OPTIONAL
            or request["kind"] != "b1k2026_stage_restore"
            or request["mode"] != "task40_load_readback_v1"
            or request["phase"] != "mass_only" or request["allow_a3_concurrency"] is not True):
        raise ValueError("only exact registered A3 mass requests can wait for resources")
    # Validate the native typed payload without starting a worker or reading GPU
    # state. The adapter separately binds this exact request to its native preview.
    from benchmarks.b1k2026.simulation.task40_load_readback import spec_request
    payload = json.dumps(spec_request(request), allow_nan=False, ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"))
    if len(payload.encode("utf-8")) > 8192:
        raise ValueError("resource-wait payload exceeds its native request limit")
    return payload


def _public(row):
    if row is None:
        return None
    out = dict(row)
    out["request"] = json.loads(out.pop("request_json"))
    out.pop("claim_token")
    return out


def _native_id(receipt):
    if isinstance(receipt, dict) and receipt.get("ok") is not False and not receipt.get("error"):
        receipt = receipt.get("job_id")
    if not isinstance(receipt, str) or not _JOB.fullmatch(receipt):
        return None
    return receipt


class ResourceQueueRejected(SubmissionRejected):
    """A definitive pre-dispatch failure other than GPU capacity."""


class ResourceWaitQueue:
    def __init__(self, path, *, clock=time.time):
        self._register = SubmissionRegister(path)
        self._clock = clock

    def _read(self, condition, args):
        with self._register._database(write=False) as conn:
            if conn is None or conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='workbench_resource_wait'").fetchone() is None:
                return []
            return [_public(row) for row in conn.execute(_SELECT + condition, args)]

    def _write(self, function):
        # Use the same file, file-type validation and transaction settings as
        # native SubmissionRegister, but keep independent rows and identity.
        with self._register._database(write=True) as conn, conn:
            conn.execute(_SCHEMA)
            conn.execute("BEGIN IMMEDIATE")
            return function(conn)

    def enqueue(self, request_id, request, fingerprint):
        request_id = _request_id(request_id)
        if not isinstance(fingerprint, str) or not _HASH.fullmatch(fingerprint):
            raise ValueError("exact frozen native-preview fingerprint required")
        payload = _encode_request(request)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()

        def action(conn):
            same_id = conn.execute(_SELECT + " WHERE request_id=?", (request_id,)).fetchone()
            if same_id is not None:
                if same_id["request_sha256"] != digest or same_id["fingerprint"] != fingerprint:
                    raise ValueError("resource-wait request_id already binds a different intent")
                return _public(same_id)
            same_request = conn.execute(_SELECT + " WHERE request_sha256=?", (digest,)).fetchone()
            if same_request is not None:
                if same_request["fingerprint"] != fingerprint:
                    raise ValueError("exact resource-wait request already binds a frozen preview")
                return _public(same_request)
            now = self._clock()
            conn.execute(
                """INSERT INTO workbench_resource_wait
                   (request_id,request_json,request_sha256,fingerprint,state,created_at,updated_at,not_before)
                   VALUES (?,?,?,?,'waiting',?,?,?)""",
                (request_id, payload, digest, fingerprint, now, now, now))
            return _public(conn.execute(_SELECT + " WHERE request_id=?", (request_id,)).fetchone())

        return self._write(action)

    def get(self, request_id):
        rows = self._read(" WHERE request_id=?", (_request_id(request_id),))
        return rows[0] if rows else None

    def list(self, *, limit=50, state=None):
        if (type(limit) is not int or not 1 <= limit <= 100
                or (state is not None and (not isinstance(state, str) or state not in _STATES))):
            raise ValueError("invalid resource-wait query")
        where = "" if state is None else " WHERE state=?"
        args = (limit,) if state is None else (state, limit)
        return self._read(where + " ORDER BY created_at,request_id LIMIT ?", args)

    def cancel(self, request_id):
        request_id = _request_id(request_id)

        def action(conn):
            row = conn.execute(_SELECT + " WHERE request_id=?", (request_id,)).fetchone()
            if row is None or row["state"] not in ("waiting", "cancelled"):
                raise ValueError("only a waiting resource intent can be cancelled")
            if row["state"] == "waiting":
                conn.execute(
                    "UPDATE workbench_resource_wait SET state='cancelled',error_code=NULL,updated_at=? WHERE request_id=?",
                    (self._clock(), request_id))
            return _public(conn.execute(_SELECT + " WHERE request_id=?", (request_id,)).fetchone())

        return self._write(action)

    def _claim(self):
        def action(conn):
            now = self._clock()
            conn.execute(
                """UPDATE workbench_resource_wait SET state='reconciliation_required',
                   error_code='unfinished_dispatch',updated_at=?
                   WHERE state='dispatching' AND updated_at<=?""",
                (now, now - _STALE_CLAIM_SECONDS))
            row = conn.execute(_SELECT + """ WHERE state='waiting' AND not_before<=?
                ORDER BY not_before,created_at,request_id LIMIT 1""", (now,)).fetchone()
            if row is None:
                return None
            token = uuid4().hex
            conn.execute("""UPDATE workbench_resource_wait SET state='dispatching',
                claim_token=?,error_code=NULL,attempts=attempts+1,updated_at=? WHERE request_id=?""",
                (token, now, row["request_id"]))
            fresh = conn.execute(_SELECT + " WHERE request_id=?", (row["request_id"],)).fetchone()
            return token, _public(fresh)

        return self._write(action)

    def _finish(self, request_id, token, state, *, native_id=None, error_code=None, delay=0):
        def action(conn):
            now = self._clock()
            # A slow but exact native receipt may still reconcile its own
            # aged claim. An ambiguous or expired claim cannot be rescheduled.
            allowed = ("dispatching", "reconciliation_required") if state == "submitted" else ("dispatching",)
            placeholders = ",".join("?" for _ in allowed)
            conn.execute(
                f"""UPDATE workbench_resource_wait SET state=?,native_id=?,error_code=?,updated_at=?,not_before=?,
                   claim_token=CASE WHEN ?='reconciliation_required' THEN claim_token ELSE NULL END
                   WHERE request_id=? AND claim_token=? AND state IN ({placeholders})""",
                (state, native_id, error_code, now, now + delay, state, request_id, token, *allowed))
            return _public(conn.execute(_SELECT + " WHERE request_id=?", (request_id,)).fetchone())

        return self._write(action)

    def tick(self, try_dispatch, *, limit=8):
        """Dispatch due intents through the existing registered launcher.

        The adapter rechecks the frozen preview for each exact request and uses
        request_id as an idempotency key. A confirmed capacity refusal defers
        only that row, so another GPU's pending work need not wait behind it.
        """
        if not callable(try_dispatch) or type(limit) is not int or not 1 <= limit <= 32:
            raise ValueError("invalid resource-wait dispatcher")
        out = []
        for _ in range(limit):
            claimed = self._claim()
            if claimed is None:
                break
            token, row = claimed
            rid = row["request_id"]
            try:
                receipt = try_dispatch(row)
            except PreDispatchResourceWait as exc:
                reason = getattr(exc, "reason", None)
                if type(reason) is not str or reason not in _WAIT_REASONS:
                    reason = "gpu_capacity"
                delay = getattr(exc, "retry_after_seconds", 10)
                if type(delay) is not int or not 1 <= delay <= 300:
                    delay = 10
                final = self._finish(rid, token, "waiting", error_code=reason, delay=delay)
            except SubmissionRejected:
                final = self._finish(rid, token, "failed", error_code="pre_dispatch_rejected")
            except Exception:
                final = self._finish(rid, token, "reconciliation_required", error_code="dispatch_unconfirmed")
            else:
                native = _native_id(receipt)
                final = self._finish(
                    rid, token, "submitted" if native else "reconciliation_required",
                    native_id=native, error_code=None if native else "native_receipt_unconfirmed")
            out.append(final)
        return out
