"""One-process lease protocol for an Isaac runtime owned by a registered job.

This owns neither Workbench admission nor a GPU reservation. Main-thread-only
access and at most one live runtime preserve Kit's process-global semantics.
Only reviewed adapters may attest that a unit left no state behind. Unknown
cleanup always cold-stops the runtime; a failed stop poisons this pool.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
import re
from threading import get_ident
from time import monotonic
from typing import Protocol


def _hex(value, width):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{%s}" % width, value)


@dataclass(frozen=True)
class RuntimeKey:
    """Exact frozen worker compatibility, not inputs accepted from an API.

    runtime_profile_sha256 binds simulator/interpreter, scene-loading settings
    and cadence, renderer, controllers/patches, and policy/capture mode.
    asset_manifest_sha256 binds the assets/environment pinned by admission.
    """
    worker_revision: str
    behavior_revision: str
    asset_manifest_sha256: str
    runtime_profile_sha256: str
    gpu_uuid: str

    def __post_init__(self):
        if not (all(_hex(v, 40) for v in (self.worker_revision, self.behavior_revision))
                and all(_hex(v, 64) for v in (self.asset_manifest_sha256, self.runtime_profile_sha256))
                and type(self.gpu_uuid) is str
                and re.fullmatch(r"GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", self.gpu_uuid)):
            raise ValueError("exact worker, BEHAVIOR, asset, profile and GPU identities required")


@dataclass(frozen=True)
class UnitRef:
    """One already-admitted attempt with its frozen input/receipt identity.

    The caller must verify this against Workbench's registry before leasing.
    Identical attempts are rejected within this worker, not replayed.
    """
    job_id: str
    unit_id: str
    attempt: int
    receipt_sha256: str

    def __post_init__(self):
        if not (all(type(v) is str and re.fullmatch(r"[A-Za-z0-9_.:-]{1,150}", v)
                    and v not in {".", ".."} for v in (self.job_id, self.unit_id))
                and type(self.attempt) is int and self.attempt > 0
                and _hex(self.receipt_sha256, 64)):
            raise ValueError("registered job/unit/attempt and exact receipt required")


@dataclass(frozen=True)
class CleanUnit:
    """Backend-observed receipts; missing/ambiguous evidence is not reusable."""
    scene_state_reset_or_unloaded: bool
    controllers_cleared: bool
    policy_buffers_cleared_or_absent: bool
    capture_callbacks_detached: bool
    writers_closed: bool

    @property
    def reusable(self):
        return all(value is True for value in (
            self.scene_state_reset_or_unloaded, self.controllers_cleared,
            self.policy_buffers_cleared_or_absent, self.capture_callbacks_detached,
            self.writers_closed,
        ))


class RuntimeBackend(Protocol):
    def start_runtime(self, key: RuntimeKey): ...
    def open_scene(self, runtime, unit: UnitRef): ...
    def finish_scene(self, runtime, scene, unit: UnitRef) -> CleanUnit: ...
    def stop_runtime(self, runtime) -> None: ...


@dataclass(frozen=True)
class SceneLease:
    scene: object
    startup: str
    unit: UnitRef


class WarmRestoreError(RuntimeError):
    """Backend observed stale warm state before a scene was leased.

    Permanent input/registry errors and cancellation must not use this type.
    """


class RuntimeCleanupError(RuntimeError):
    """Cleanup could not be verified; do not submit another unit here."""


class ColdWorkerRequired(RuntimeError):
    """Before lease handoff, tell the supervisor to start a fresh process.

    The caller may use its standard registered resume path, never re-submit
    completed units or treat this as a failed physical observation.
    """


class RuntimePool:
    """Sequential scene leases inside one job; no background Kit access.

    Backend contract: a failed start_runtime must self-clean resources for
    which it never returned a handle. If it cannot, exit the worker process.
    stop_runtime must undo any partial open_scene as well as the runtime.
    A fresh process is always acceptable: ttl_seconds=0 disables warm use.
    Do not assume Kit can be reinitialized in the same process. Opt in to
    that only for an adapter that owns and proves restartable isolation (e.g.
    a backend whose runtime handle controls a separate subprocess).
    """

    def __init__(self, backend: RuntimeBackend, *, job_id: str, ttl_seconds: float = 0,
                 restart_in_process: bool = False, clock=monotonic):
        if type(job_id) is not str or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,150}", job_id) or job_id in {".", ".."}:
            raise ValueError("exact registered job id required")
        if type(ttl_seconds) not in (int, float) or not isfinite(ttl_seconds) or ttl_seconds < 0:
            raise ValueError("invalid idle TTL")
        if type(restart_in_process) is not bool:
            raise ValueError("explicit restart semantics must be boolean")
        self._backend = backend
        self._restart_in_process = restart_in_process
        self._ever_started = False
        self._job_id = job_id
        self._ttl = ttl_seconds
        self._clock = clock
        self._owner = get_ident()
        self._runtime = None
        self._key = None
        self._idle_since = None
        self._occupied = False
        self._closed = False
        self._poisoned = False
        self._attempts = set()

    def _owner_only(self):
        if self._owner != get_ident():
            raise RuntimeError("simulator lease must stay on the pool owner thread")

    def _ensure_open(self):
        if self._closed or self._poisoned:
            raise RuntimeCleanupError("isolated simulator worker is closed or quarantined")

    def _stop(self):
        runtime = self._runtime
        self._runtime = self._key = self._idle_since = None
        if runtime is not None:
            try:
                self._backend.stop_runtime(runtime)
            except BaseException as error:
                self._poisoned = True
                if isinstance(error, Exception):
                    raise RuntimeCleanupError("simulator shutdown failed; use a fresh worker") from error
                raise

    def _start(self, key):
        if self._ever_started and not self._restart_in_process:
            raise ColdWorkerRequired("cold simulator startup requires a fresh worker process")
        try:
            self._runtime = self._backend.start_runtime(key)
        except BaseException:
            # No handle was returned; the pool cannot establish clean shutdown.
            self._poisoned = True
            raise
        if self._runtime is None:
            self._poisoned = True
            raise RuntimeCleanupError("simulator startup returned no handle")
        self._ever_started = True
        self._key = key

    def reap_idle(self):
        """Owner-loop maintenance; with no timer, expiry is checked at acquire."""
        self._owner_only()
        self._ensure_open()
        if self._occupied:
            raise RuntimeError("cannot reap an active simulator lease")
        if self._idle_since is not None and self._clock() - self._idle_since >= self._ttl:
            self._stop()
            return True
        return False

    def close(self):
        self._owner_only()
        if self._occupied:
            raise RuntimeError("cannot stop an active simulator lease")
        self._closed = True
        self._stop()

    def __enter__(self):
        self._owner_only()
        self._ensure_open()
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if error is None:
                raise
            error.add_note(f"simulator cleanup also failed: {cleanup!r}")

    @contextmanager
    def acquire(self, key: RuntimeKey, unit: UnitRef):
        self._owner_only()
        self._ensure_open()
        if not isinstance(key, RuntimeKey) or not isinstance(unit, UnitRef) or unit.job_id != self._job_id:
            raise ValueError("unit must belong to this registered job")
        if self._occupied:
            raise RuntimeError("only one active simulator lease is allowed")
        identity = (unit.unit_id, unit.attempt)
        if identity in self._attempts:
            raise ValueError("unit attempt was already started in this worker")
        self.reap_idle()
        if self._runtime is not None and self._key != key:
            self._stop()
        self._occupied = True
        self._attempts.add(identity)
        try:
            warm = self._runtime is not None
            startup = "warm" if warm else "cold"
            if not warm:
                self._start(key)
            self._idle_since = None
            try:
                scene = self._backend.open_scene(self._runtime, unit)
                if scene is None:
                    raise RuntimeError("simulator restore returned no scene")
            except WarmRestoreError as stale:
                self._stop()
                if not warm:
                    raise
                # Retry only a backend-classified stale warm initialization,
                # before any policy step or report. Permanent errors and
                # cancellation propagate; user-visible execution never retries.
                try:
                    self._start(key)
                    startup = "cold_after_warm_restore_failed"
                    scene = self._backend.open_scene(self._runtime, unit)
                    if scene is None:
                        raise RuntimeError("cold simulator restore returned no scene")
                except Exception as cold_error:
                    cold_error.add_note(f"cold fallback followed warm restore error: {stale!r}")
                    raise
            yield SceneLease(scene, startup, unit)
            receipt = self._backend.finish_scene(self._runtime, scene, unit)
            if self._ttl and isinstance(receipt, CleanUnit) and receipt.reusable:
                self._idle_since = self._clock()
            else:
                self._stop()
        except BaseException as error:
            try:
                self._stop()
            except Exception as cleanup:
                error.add_note(f"simulator cleanup also failed: {cleanup!r}")
            raise
        finally:
            self._occupied = False
