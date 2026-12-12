"""On-demand read-only engineering status for the existing experiment page.

Reuse the local MCP health and agent queries. Never expose commands, tokens,
request payloads, logs, or a generic MCP proxy to a browser.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import re
import threading
import time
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
    # Fixed read operations only; session history is read only for project
    # sessions discovered through agent_query(list), which also checks ownership.
    allowed = (name, arguments) in (
        ("get_resources", {"view": "health"}),
        ("agent_query", {"action": "running", "limit": 50}),
    )
    if name == "agent_query" and set(arguments) == {"action", "session_id", "limit"}:
        allowed = (arguments.get("action") == "messages" and arguments.get("limit") == 100
                   and isinstance(arguments.get("session_id"), str)
                   and re.fullmatch(r"[0-9a-fA-F-]{36}", arguments["session_id"]) is not None)
    if not allowed:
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


# Known existing dispatches get plain-language labels, never raw command text.
# Future cloud dispatches carry explicit human-readable fields in the message.
_TASK_LABELS = (
    ("v005-4090-model-transfer", "传输 Train009 权重", "把推理权重复制到4090，用于 V005 视觉诊断"),
    ("v005-native-mode-reload", "准备 V005 诊断", "测试诊断代码并加载 MCP，让新实验可以启动"),
    ("graph-unclassified", "整理实验归属", "把未归类的实验关联到已有方案"),
    ("reload-workbench-ui", "更新工作台页面", "重载工作台并验证工程状态与设备页面"),
    ("engineering-status-ui", "验证工程状态页面", "测试页面及服务状态读取"),
    ("ten-tool-mcp", "加载精简后的 MCP", "验收十个统一控制入口"),
    ("mcp-operations-cpu-release", "验收 MCP 新功能", "执行 CPU 测试并加载新接口"),
    ("git-only-sync-bootstrap", "修复代码同步", "使本地仓库追上 GitHub"),
)


def _safe_label(value, max_len=88):
    if not isinstance(value, str):
        return None
    value = value.strip()
    # Only short, natural-language labels; no raw paths, URLs, shell
    # fragments, long opaque tokens, credentials or arbitrary log text.
    if not value or len(value) > max_len:
        return None
    if not re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9 ，。；：、（）()·%+_-]+", value):
        return None
    if re.search(r"(token|password|secret|api.?key|bearer|jwt|密码|密钥|令牌)|[A-Za-z0-9_-]{25,}",
                 value, re.IGNORECASE):
        return None
    return value


def _marked(text, label, max_len=88):
    match = re.search(r"(?m)^【"+label+r"】[ \t]*(.+)$", text)
    return _safe_label(match.group(1), max_len) if match else None


def _task_summary(messages):
    """Bind to latest actual user dispatch, not the Agent's historical topic."""
    rows = [m for m in messages if isinstance(m, dict)]
    # CloudCLI returns chronological history. Preserve order if timestamps
    # are missing; do not carry a previous task's progress forward.
    if rows and all(isinstance(m.get("timestamp"),str) for m in rows):
        rows.sort(key=lambda m: m["timestamp"])
    index = next((i for i in range(len(rows)-1,-1,-1)
                  if rows[i].get("role") == "user" and isinstance(rows[i].get("content"),str)), None)
    if index is None:
        return {"task": "当前任务未读取到", "purpose": None, "progress": None,
                "dispatched_at": None, "task_known": False}
    user = rows[index]
    content = user["content"]
    request = re.match(r"\[MemoryVLA request_id=([A-Za-z0-9._:-]{8,128})\]",content)
    request_id = request.group(1).lower() if request else ""
    title = _marked(content,"任务",48)
    purpose = _marked(content,"目的",88)
    if not title:
        for key, known_title, known_purpose in _TASK_LABELS:
            if key in request_id:
                title, purpose = known_title, known_purpose
                break
    replies = [m for m in rows[index+1:] if m.get("role") == "assistant"
               and isinstance(m.get("content"), str)]
    if not title:
        # Older Agents often start with a short explicit topic. It is a
        # reported topic, not an invented description of task success.
        for reply in replies:
            match = re.search(r"主题[：:]\s*([^；;。\n]+)",reply["content"])
            title = _safe_label(match.group(1),48) if match else None
            if title:
                break
    progress = None
    # Only the latest explicit progress report belonging to this dispatch.
    # Do not infer execution progress from tool calls or planning prose.
    for reply in reversed(replies):
        progress = _marked(reply["content"],"进度",88)
        if progress:
            break
    return dict(task=title or "当前任务尚无简短说明", purpose=purpose,
                progress=progress, dispatched_at=user.get("timestamp"),
                task_known=title is not None)


def _agents():
    data = _call("agent_query", {"action": "running", "limit": 50})
    rows = data.get("agents")
    if not isinstance(rows, list):
        raise ValueError("invalid agent inventory")
    active = [r for r in rows if isinstance(r,dict) and r.get("status")=="running"]
    active.sort(key=lambda r:str(r.get("last_activity") or ""), reverse=True)

    def describe(row):
        base = dict(name=_safe_label(row.get("name"),60) or "未命名 Agent",
                    state="running", last_activity=row.get("last_activity"))
        try:
            history = _call("agent_query", {"action":"messages",
                "session_id":row["id"],"limit":100})
            return dict(base, **_task_summary(history.get("messages") or []))
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError):
            return dict(base, task="任务详情暂不可查", purpose=None, progress=None,
                        dispatched_at=None, task_known=False)
    with ThreadPoolExecutor(max_workers=10) as pool:
        tasks = list(pool.map(describe, active[:10]))
    return dict(total=data.get("total",len(rows)), active=tasks, running=len(active),
        truncated=len(active)>len(tasks) or data.get("total",len(rows))>len(rows),
        partial=data.get("status")!="ok",
        unknown=sum(isinstance(r,dict) and r.get("status") not in ("running","idle","archived") for r in rows))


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


def _engineering_jobs(root):
    # Browser gets bounded metadata, not raw arguments, logs or arbitrary paths.
    from workbench.mcp import isolated_tests
    data = isolated_tests.history(root, 0, 30)
    jobs = []
    for row in data["jobs"]:
        plan = row.get("plan") or {}
        status = isolated_tests.status_receipt(root, row["request_id"]) or row
        files = [Path(v).name for v in plan.get("test_files", [])
                 if isinstance(v, str)][:12]
        counts = status.get("counts") or {}
        artifacts = status.get("artifacts") or {}
        jobs.append(dict(request_id=row["request_id"], status=status.get("status"),
            phase=status.get("phase"), mode=plan.get("mode","pytest"),
            runtime=plan.get("runtime_profile"), source_head=plan.get("expected_commit"),
            background=bool(plan.get("background")), files=files,
            timeout_seconds=plan.get("timeout_seconds"), elapsed_seconds=status.get("elapsed_seconds"),
            exit_code=status.get("exit_code"), counts={k:counts[k] for k in
                ("tests","passed","failed","errors","skipped") if k in counts},
            artifacts=[dict(name=k,status=v.get("status"),size=v.get("size"))
                       for k,v in artifacts.items() if isinstance(v,dict)][:4],
            data_id=(plan.get("data_input") or {}).get("data_id"),
            gpu_index=(plan.get("gpu_input") or {}).get("index")))
    from workbench.mcp.diagnostic_catalog import list_recipes
    return dict(total=data["total"], jobs=jobs, shown=len(jobs), recipes=list_recipes(),
                active=sum(j["status"] in ("scheduled","running") for j in jobs))


_CACHE = {}
_CACHE_LOCK = threading.Lock()
_CACHE_TTL = 15.0
_SECTIONS = ("git", "health", "agents", "receipts", "engineering_jobs")
_SECTION_LOCKS = {name: threading.Lock() for name in _SECTIONS}


def _read_section(root, section):
    # Cache each independent source. A slow Git/Agent read must not hold
    # another source's lock. Never cache a failed read as a healthy one.
    root = Path(root)
    key = (str(root.resolve()), section)
    with _SECTION_LOCKS[section]:
        with _CACHE_LOCK:
            entry = _CACHE.get(key)
        if entry and time.monotonic() - entry[0] < entry[1]:
            return entry[2]
        try:
            fn = {"git": lambda: _git(root), "health": _health,
                  "agents": _agents, "receipts": lambda: _receipts(root),
                  "engineering_jobs": lambda: _engineering_jobs(root)}[section]
            value = fn()
            error = None
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError,
                subprocess.SubprocessError):
            value, error = None, "暂不可查"
        data = dict(section=section, value=value, error=error,
                    sampled_at=datetime.now().astimezone().isoformat(timespec="seconds"))
        degraded = error or (isinstance(value, dict) and
                             (value.get("partial") or value.get("truncated") or
                              value.get("mcp_query_available") is False))
        with _CACHE_LOCK:
            # One entry per section/project, with bounded lifetime.
            for old in list(_CACHE):
                if old[1] == section and old != key:
                    del _CACHE[old]
            _CACHE[key] = (time.monotonic(), 2.0 if degraded else _CACHE_TTL, data)
        return data


def snapshot(root, section=None):
    if section is not None:
        if section not in _SECTIONS:
            raise ValueError("unknown status section")
        return _read_section(root, section)
    # Backwards-compatible full snapshot for existing clients.
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(lambda name: _read_section(root, name), _SECTIONS))
    return dict(sampled_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                **{row["section"]: row["value"] for row in rows},
                errors={row["section"]: row["error"] for row in rows if row["error"]})
