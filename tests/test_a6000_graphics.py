"""Contract tests for the bounded A6000 diagnostic entry point."""
import json
from pathlib import Path
import subprocess
from unittest import mock

import pytest

from workbench.mcp import a6000_graphics as probe


def test_embedded_remote_probe_compiles():
    compile(probe.REMOTE, "<a6000-fixed-probe>", "exec")


@mock.patch.object(probe, "configured_remote", return_value=("simulator", {}))
def test_preview_bound_to_recipe_and_mode(config):
    a = probe.preview(Path("."), "smoke")
    b = probe.preview(Path("."), "graphics")
    assert a["preview_sha256"] != b["preview_sha256"]
    assert "host" not in a["plan"]
    assert a == probe.preview(Path("."), "smoke")
    with pytest.raises(ValueError):
        probe.preview(Path("."), "arbitrary")


@mock.patch.object(probe, "configured_remote", return_value=("simulator", {}))
@mock.patch.object(probe.subprocess, "run")
def test_fixed_remote_command_and_result(run, config):
    run.return_value = subprocess.CompletedProcess([], 0,
        stdout=json.dumps({"ok":True, "status":"complete", "update_marker":True}), stderr="")
    result = probe.execute(Path("."), "smoke")
    assert result["ok"] and result["device"] == "a6000"
    argv = run.call_args.args[0]
    assert argv[0] == "ssh" and argv[-2] == "simulator"
    assert argv[-1].startswith("timeout -k 5s 100s python3 -c ")
    assert run.call_args.kwargs["timeout"] == 110
    with pytest.raises(ValueError):
        probe.execute(Path("."), "unknown")
    assert run.call_count == 1


@mock.patch.object(probe, "configured_remote", return_value=("simulator", {}))
@mock.patch.object(probe.subprocess, "run", side_effect=subprocess.TimeoutExpired("ssh", 110))
def test_timeout_is_explicit(run, config):
    result = probe.execute(Path("."), "graphics")
    assert result == {"ok":False, "status":"a6000_probe_timeout"}
