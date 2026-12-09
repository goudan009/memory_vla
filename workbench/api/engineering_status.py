"""On-demand read-only engineering status for the existing experiment page.

Reuse the local MCP health and agent queries. Never expose commands, tokens,
request payloads, logs, or a generic MCP proxy to a browser.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import urllib.request

from workbench.mcp.git_reader import get_status

MCP_URL = "http://127.0.0.1:8767/mcp"
MAX_BODY = 2_000_000
UNITS = {
    "memory-vla-web-8765.service": "工作台",
    "memory-vla-mcp.service": "MCP",
    "memory-vla-control-tunnel.service": "Tunnel",
    "memory-vla-workbench-ui-sync.timer": "Git 定时同步",
    "memory-vla-training-archive.timer": "本地归档",
}


def _call(name, arguments):
    # Stateless JSON MCP endpoint. Only these two preselected read operations.
    if (name, arguments) not in (
        ("get_resources", {"view": "health"}),
        ("agent_query", {"action": "list", "limit": 50}),
    ):
        raise ValueError("unsupported status query")
    request = urllib.request.Request(MCP_URL, data=json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }).encode(), headers={"Content-Type": "application/json",
                          "Accept": "application/json, text/event-stream",
                          "MCP-Protocol-Version": "2025-03-26"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=8) as response:
        body = response.read(MAX_BODY + 1)
    if len(body) > MAX_BODY:
        raise ValueError("oversized MCP response")
    value = json.loads(body)
    result = value.get("result") or {}
    if result.get("isError") or value.get("error"):
        raise ValueError("MCP query failed")
    data = result.get("structuredContent")
    if not isinstance(data, dict):
        blocks = result.get("content") or []
        if len(blocks) != 1 or blocks[0].get("type") != "text":
            raise ValueError("invalid MCP response")
        data = json.loads(blocks[0]["text"])
    if not isinstance(data, dict) or data.get("ok") is not True:
        raise ValueError("MCP status unavailable")
    return data


def _git(root):
    data = get_status(root)
    return {k: data.get(k) for k in ("head", "origin_main_cached", "branch", "ahead",
        "behind", "clean", "change_count", "conflicts", "operation_markers", "refs_stable",
        "sampled_at")}


def _health():
    try:
        data = _call("get_resources", {"view": "health"})
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        # When MCP itself is unavailable, still show the actual local unit
        # states; the loaded version and receipt remain explicitly unknown.
        units = []
        for name, label in UNITS.items():
            try:
                result = subprocess.run(["systemctl", "--user", "show", name,
                    "--property=LoadState,ActiveState"], capture_output=True,
                    text=True, timeout=2, check=False)
                info = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
                units.append(dict(label=label, state=info.get("ActiveState"),
                    available=result.returncode == 0 and info.get("LoadState") == "loaded"))
            except (OSError, subprocess.SubprocessError):
                units.append(dict(label=label, state=None, available=False))
        return dict(units=units, loaded_head=None, source_changed=None,
                    receipt={}, mcp_query_available=False)
    rows = {r.get("unit"): r for r in data.get("units", []) + data.get("tunnel_units", [])
            if isinstance(r, dict)}
    return dict(mcp_query_available=True, units=[dict(label=label, state=rows.get(name, {}).get("ActiveState"),
                            available=rows.get(name, {}).get("query_ok") is True
                            and rows.get(name, {}).get("LoadState") == "loaded")
                       for name, label in UNITS.items()],
                loaded_head=data.get("mcp_loaded_head"),
                source_changed=data.get("mcp_source_changed"),
                receipt={k: (data.get("git_sync_receipt") or {}).get(k)
                         for k in ("status", "reason", "checked_at")})


def _agents():
    data = _call("agent_query", {"action": "list", "limit": 50})
    rows = data.get("agents")
    if not isinstance(rows, list):
        raise ValueError("invalid agent inventory")
    return dict(total=len(rows), active=[dict(name=str(r.get("name") or "Agent")[:100],
        state=str(r.get("status") or "unknown")[:32]) for r in rows
        if isinstance(r, dict) and r.get("status") == "running"][:10],
        running=sum(isinstance(r, dict) and r.get("status") == "running" for r in rows),
        unknown=sum(isinstance(r, dict) and r.get("status") not in ("running", "idle") for r in rows))


def _receipts(root):
    path = root / "outputs/memory_vla_mcp/request_ledger.json"
    with path.open("rb") as stream:
        raw = stream.read(16_000_001)
    if len(raw) > 16_000_000:
        raise ValueError("ledger too large")
    data = json.loads(raw)
    if data.get("schema") != "memory-vla-mcp-request-ledger-v1" or not isinstance(data.get("requests"), dict):
        raise ValueError("invalid ledger")
    rows = [(key, row) for key, row in data["requests"].items() if isinstance(row, dict)]
    rows.sort(key=lambda item: str(item[1].get("updated_at", "")), reverse=True)
    tests = {}
    for key, row in rows:
        result = row.get("result")
        if not isinstance(result, dict) or result.get("suite") not in ("git", "mcp", "archive"):
            continue
        suite = result["suite"]
        if suite in tests or not isinstance(result.get("results"), list):
            continue
        parts = [v for v in result["results"] if isinstance(v, dict)]
        def count(v):
            n = v.get("tests")
            return n if type(n) is int and n >= 0 else 0
        tests[suite] = dict(suite=suite, status=result.get("status"), ok=result.get("ok") is True,
            total=sum(count(v) for v in parts),
            # Failed suites may have individual successful tests, but only
            # whole passing modules have a verified passing count.
            passed=sum(count(v) for v in parts if v.get("passed") is True),
            source_head=result.get("source_head"), updated_at=row.get("updated_at"))
    return dict(tests=list(tests.values()),
        recent=[dict(request_id=str(key)[:128], state=row.get("state"),
                     updated_at=row.get("updated_at")) for key,row in rows[:5]])


def snapshot(root):
    root = Path(root)
    calls = {"git": lambda: _git(root), "health": _health,
             "agents": _agents, "receipts": lambda: _receipts(root)}
    values, errors = {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {key: pool.submit(fn) for key, fn in calls.items()}
        for key, future in futures.items():
            try:
                values[key] = future.result()
            except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError,
                    subprocess.SubprocessError):
                # Each section is independent. Never turn missing data into a
                # zero count or a healthy status; do not send raw exception text.
                values[key] = None
                errors[key] = "暂不可查"
    return dict(sampled_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                **values, errors=errors)
