"""CPU-only regression tests for native evaluation retry."""
import errno
from types import SimpleNamespace

import pytest

from benchmarks.b1k2026.inference import workbench as native
from benchmarks.b1k2026.inference.remote_workbench import RemoteNativeInferenceManager


@pytest.mark.parametrize("state", ["ready", "loading"])
def test_reuse_matching_service(state, monkeypatch):
    manager = native.NativeInferenceManager.__new__(native.NativeInferenceManager)
    spec = {"port": 8033, "checkpoint_sha256": "expected", "gpu_index": 1}
    job = dict(port=8033, pid=42, start_ticks=123, state=state, serve_spec=spec)
    manager.snapshot = lambda: {"jobs": [job]}
    monkeypatch.setattr(native, "process_ticks", lambda _: 123)
    assert manager._reusable_service({"serve_spec": spec}) == dict(job, reused=True)


@pytest.mark.parametrize("state,ticks,sha", [
    ("stopping", 123, "expected"),
    ("ready", 456, "expected"),
    ("ready", 123, "different"),
])
def test_reject_mismatched_service(state, ticks, sha, monkeypatch):
    manager = native.NativeInferenceManager.__new__(native.NativeInferenceManager)
    spec = {"port": 8033, "checkpoint_sha256": "expected"}
    job = dict(port=8033, pid=42, start_ticks=123, state=state,
               serve_spec=dict(spec, checkpoint_sha256=sha))
    manager.snapshot = lambda: {"jobs": [job]}
    monkeypatch.setattr(native, "process_ticks", lambda _: ticks)
    with pytest.raises(ValueError, match="端口"):
        manager._reusable_service({"serve_spec": spec})


def test_occupied_port_reports_endpoint(monkeypatch):
    manager = native.NativeInferenceManager.__new__(native.NativeInferenceManager)
    manager.bind_host = "127.0.0.1"
    class Probe:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def bind(self, endpoint):
            raise OSError(errno.EADDRINUSE, "Address already in use")
    monkeypatch.setattr(native.socket, "socket", Probe)
    with pytest.raises(ValueError, match="127.0.0.1:8033"):
        manager._check_port(8033)


@pytest.mark.parametrize("wrapped", [True, False])
def test_remote_snapshot_contract(wrapped):
    manager = RemoteNativeInferenceManager(None, SimpleNamespace(host="host"))
    rows = [{"state": "ready", "pid": 42}]
    manager._call = lambda _: {"jobs": rows} if wrapped else rows
    assert manager.snapshot() == {"jobs": rows}


def test_remote_snapshot_rejects_invalid_payload():
    manager = RemoteNativeInferenceManager(None, SimpleNamespace(host="host"))
    manager._call = lambda _: {"error": "unavailable"}
    with pytest.raises(ValueError, match="无法确认"):
        manager.snapshot()
