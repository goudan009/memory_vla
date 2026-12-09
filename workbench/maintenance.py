"""Shared nonblocking maintenance gate for HTTP/MCP mutations and service restart.

A separate lock from Git: readers can continue to query status. No sudo or
arbitrary command is provided. Never remove the lock file.
"""
from contextlib import contextmanager
import fcntl
from pathlib import Path


class MaintenanceBusy(RuntimeError):
    pass


@contextmanager
def maintenance_guard(root, *, exclusive=False):
    path = Path(root) / 'outputs/memory_vla_mcp/service_restart.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        try:
            fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise MaintenanceBusy('服务维护或作业提交正在进行，请稍后重新检查状态') from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
