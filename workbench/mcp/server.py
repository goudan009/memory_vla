from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

try:
    from .cloudcli_client import (
        CloudCLIClient,
        CloudCLIError,
        PROJECT_PATH,
    )
    from .workbench_client import WorkbenchClient, WorkbenchError
    from .job_control import JobControl
    from .git_reader import get_status as read_git_status, get_diff as read_git_diff
    from .git_sync import sync_git as run_git_sync, validate_commit
except ImportError:
    from cloudcli_client import CloudCLIClient, CloudCLIError, PROJECT_PATH
    from workbench_client import WorkbenchClient, WorkbenchError
    from job_control import JobControl
    from git_reader import get_status as read_git_status, get_diff as read_git_diff
    from git_sync import sync_git as run_git_sync, validate_commit


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATE_DIR = REPO_ROOT / "outputs" / "memory_vla_mcp"
DEFAULT_JWT_FILE = Path.home() / ".config" / "memory-vla-mcp" / "cloudcli.jwt"
DEFAULT_CODEX_CONFIG = Path.home() / ".codex" / "config.toml"
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$")
BENCHMARK_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,40}$")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _redact_error_text(value: Any) -> str:
    text = str(value)
    text = re.sub(r"([?&]token=)[^&\s]+", r"\1<redacted>", text)
    text = re.sub(r"(Bearer\s+)[^\s]+", r"\1<redacted>", text, flags=re.I)
    return text[:2000]


def _error_result(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, (WorkbenchError, CloudCLIError)):
        return {
            "ok": False,
            "status": "error",
            "error": exc.as_dict(),
        }
    return {
        "ok": False,
        "status": "error",
        "error": {
            "source": "memory_vla_mcp",
            "code": "internal_error",
            "message": _redact_error_text(exc),
        },
    }


def _validate_benchmark(value: str) -> str:
    benchmark = value.strip()
    if not BENCHMARK_PATTERN.fullmatch(benchmark):
        raise WorkbenchError(
            "invalid_benchmark",
            "benchmark must contain only letters, digits, dot, underscore, or dash.",
        )
    return benchmark


def _validate_request_id(value: str) -> str:
    request_id = value.strip()
    if not REQUEST_ID_PATTERN.fullmatch(request_id):
        raise ValueError(
            "request_id must be 8-128 characters using letters, digits, dot, "
            "underscore, colon, or dash."
        )
    return request_id


class RequestLedger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Request ledger is unreadable: {type(exc).__name__}"
            ) from exc
        records = payload.get("requests") if isinstance(payload, dict) else None
        if not isinstance(records, dict):
            raise RuntimeError("Request ledger has an invalid schema.")
        return {
            str(key): value
            for key, value in records.items()
            if isinstance(value, dict)
        }

    def _write(self) -> None:
        payload = {
            "schema": "memory-vla-mcp-request-ledger-v1",
            "updated_at": _now(),
            "requests": self._records,
        }
        temporary = self.path.with_suffix(f"{self.path.suffix}.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        try:
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.path)
            os.chmod(self.path, 0o600)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _payload_hash(payload: dict[str, Any]) -> str:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def begin(
        self,
        request_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any] | None:
        payload_hash = self._payload_hash(payload)
        with self._lock:
            existing = self._records.get(request_id)
            if existing is not None:
                if existing.get("payload_sha256") != payload_hash:
                    return {
                        "ok": False,
                        "status": "request_id_conflict",
                        "request_id": request_id,
                        "error": {
                            "source": "memory_vla_mcp",
                            "code": "request_id_conflict",
                            "message": (
                                "The request_id was already used with different "
                                "arguments."
                            ),
                        },
                    }
                return {
                    "ok": False,
                    "status": (
                        "duplicate_in_progress"
                        if existing.get("state") == "in_progress"
                        else "duplicate_replayed"
                    ),
                    "request_id": request_id,
                    "prior_result": existing.get("result"),
                }
            self._records[request_id] = {
                "payload_sha256": payload_hash,
                "state": "in_progress",
                "created_at": _now(),
                "updated_at": _now(),
                "result": None,
            }
            self._write()
        return None

    def finish(
        self,
        request_id: str,
        result: dict[str, Any],
    ) -> None:
        with self._lock:
            record = self._records.get(request_id)
            if record is None:
                raise RuntimeError("Request ledger record disappeared.")
            record["state"] = "completed" if result.get("ok") is True else "failed"
            record["updated_at"] = _now()
            record["result"] = result
            self._write()


WORKBENCH_URL = os.environ.get(
    "MEMORY_VLA_WORKBENCH_URL",
    "http://127.0.0.1:8765",
)
CLOUDCLI_URL = os.environ.get(
    "MEMORY_VLA_CLOUDCLI_URL",
    "http://100.100.2.20:3010",
)
DEFAULT_BENCHMARK = os.environ.get("MEMORY_VLA_MCP_BENCHMARK", "b1k2026")
MCP_PORT = int(os.environ.get("MEMORY_VLA_MCP_PORT", "8767"))

workbench = WorkbenchClient(
    WORKBENCH_URL,
    benchmark=DEFAULT_BENCHMARK,
)
job_control = JobControl(workbench)
cloudcli = CloudCLIClient(
    CLOUDCLI_URL,
    jwt_file=Path(
        os.environ.get("CLOUDCLI_JWT_FILE", str(DEFAULT_JWT_FILE))
    ),
    codex_config=Path(
        os.environ.get(
            "MEMORY_VLA_CODEX_CONFIG",
            str(DEFAULT_CODEX_CONFIG),
        )
    ),
    project_path=PROJECT_PATH,
)
ledger = RequestLedger(
    Path(
        os.environ.get(
            "MEMORY_VLA_MCP_STATE_DIR",
            str(DEFAULT_STATE_DIR),
        )
    )
    / "request_ledger.json"
)

mcp = FastMCP(
    name="memory-vla-control",
    instructions=(
        "Read MemoryVLA Workbench state and supervise restricted Codex "
        "sessions in /nvme3/projects/memory_vla. Direct native B1K2026 jobs "
        "use Workbench validation. Mutating job tools require request_id."
    ),
    host="127.0.0.1",
    port=MCP_PORT,
    streamable_http_path="/mcp",
    stateless_http=True,
    json_response=True,
)


@mcp.tool(
    name="get_resources",
    title="Get GPU resources",
    description=(
        "Read GPU memory, utilization, processes, and sample time from the "
        "existing Workbench device collector."
    ),
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        openWorldHint=False,
    ),
)
async def get_resources() -> dict[str, Any]:
    try:
        return await workbench.get_resources()
    except Exception as exc:
        return _error_result(exc)


@mcp.tool(
    name="get_experiments",
    title="Get experiments",
    description=(
        "Read active and recent training, inference, and evaluation jobs from "
        "the Workbench. Failed sources are returned explicitly."
    ),
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        openWorldHint=False,
    ),
)
async def get_experiments(
    benchmark: str = DEFAULT_BENCHMARK,
    limit: int = 30,
) -> dict[str, Any]:
    try:
        return await workbench.get_experiments(
            benchmark=_validate_benchmark(benchmark),
            limit=limit,
        )
    except Exception as exc:
        return _error_result(exc)


@mcp.tool(
    name="get_results",
    title="Get evaluation results",
    description=(
        "Read native evaluation outcome counts, success rate, Q/task progress, "
        "and the associated checkpoint from the Workbench."
    ),
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        openWorldHint=False,
    ),
)
async def get_results(
    benchmark: str = DEFAULT_BENCHMARK,
    limit: int = 30,
) -> dict[str, Any]:
    try:
        return await workbench.get_results(
            benchmark=_validate_benchmark(benchmark),
            limit=limit,
        )
    except Exception as exc:
        return _error_result(exc)


@mcp.tool(
    name="list_agents",
    title="List memory_vla agents",
    description=(
        "List only CloudCLI sessions whose project is exactly "
        "/nvme3/projects/memory_vla."
    ),
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        openWorldHint=False,
    ),
)
async def list_agents(limit: int = 50) -> dict[str, Any]:
    try:
        return await cloudcli.list_agents(limit=limit)
    except Exception as exc:
        return _error_result(exc)


@mcp.tool(
    name="get_agent_messages",
    title="Get agent messages",
    description=(
        "Read recent messages from one memory_vla CloudCLI session after "
        "verifying its exact project ownership."
    ),
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        openWorldHint=False,
    ),
)
async def get_agent_messages(
    session_id: str,
    limit: int = 20,
) -> dict[str, Any]:
    try:
        return await cloudcli.get_agent_messages(session_id, limit=limit)
    except Exception as exc:
        return _error_result(exc)


@mcp.tool(
    name="get_git_status",
    title="Get local Git status",
    description="Read local HEAD, cached origin/main, ahead/behind, changed paths and merge state. No fetch or writes. Check live GitHub separately.",
    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
)
async def get_git_status() -> dict[str, Any]:
    try:
        return await asyncio.to_thread(read_git_status, Path(PROJECT_PATH))
    except Exception as exc:
        return _error_result(exc)


@mcp.tool(
    name="get_git_diff",
    title="Get local Git diff",
    description="Read bounded tracked diffs for 1-20 explicit repository-relative paths. Scope: working, staged, unstaged, local_commits. No untracked contents or writes.",
    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
)
async def get_git_diff(paths: list[str], scope: str = "working") -> dict[str, Any]:
    try:
        return await asyncio.to_thread(read_git_diff, Path(PROJECT_PATH), paths, scope)
    except Exception as exc:
        return _error_result(exc)


async def _run_write(
    request_id: str,
    payload: dict[str, Any],
    action: Any,
) -> dict[str, Any]:
    try:
        request_id = _validate_request_id(request_id)
    except ValueError as exc:
        return _error_result(exc)
    duplicate = ledger.begin(request_id, payload)
    if duplicate is not None:
        duplicate["request_id"] = request_id
        return duplicate

    try:
        result = await action()
        if not isinstance(result, dict):
            raise RuntimeError("Write action returned an invalid result.")
    except Exception as exc:
        result = _error_result(exc)
    result = {"request_id": request_id, **result}
    ledger.finish(request_id, result)
    return result


@mcp.tool(
    name="sync_git",
    title="Trigger safe local Git sync",
    description=(
        "Start the existing local Git synchronization service for main and "
        "check whether the specified full GitHub commit is in local HEAD. "
        "Respects the shared lock, dirty-worktree and runtime protections. "
        "No forced overwrite, push, deployment or service restart. "
        "Pending/deferred is not synchronized; check get_git_status."
    ),
    annotations=ToolAnnotations(
        readOnlyHint=False, destructiveHint=False,
        idempotentHint=True, openWorldHint=True,
    ),
)
async def sync_git(expected_commit: str, request_id: str) -> dict[str, Any]:
    try:
        expected_commit = validate_commit(expected_commit)
    except ValueError as exc:
        return _error_result(exc)
    async def trigger():
        return await asyncio.to_thread(run_git_sync, Path(PROJECT_PATH), expected_commit)
    return await _run_write(
        request_id,
        {"tool": "sync_git", "expected_commit": expected_commit},
        trigger,
    )


@mcp.tool(
    name="create_agent",
    title="Create restricted agent",
    description=(
        "Create a Codex session only in /nvme3/projects/memory_vla and submit a "
        "task with acceptEdits permissions. Returns after the native session ID "
        "and submission are confirmed."
    ),
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def create_agent(task: str, request_id: str) -> dict[str, Any]:
    return await _run_write(
        request_id,
        {"tool": "create_agent", "task": task},
        lambda: cloudcli.create_agent(task),
    )


@mcp.tool(
    name="send_message",
    title="Send agent message",
    description=(
        "Append a task to one memory_vla CloudCLI session. Running Codex "
        "sessions report running_unsupported if native steering is unavailable. "
        "Set track_result=true for wait_agent_result on the same request_id."
    ),
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def send_message(
    session_id: str,
    message: str,
    request_id: str,
    track_result: bool = False,
) -> dict[str, Any]:
    # Keep legacy payload hashes unchanged when tracking is not requested.
    payload = {"tool": "send_message", "session_id": session_id, "message": message}
    if track_result:
        payload["track_result"] = True
    async def submit():
        outgoing = message
        if track_result:
            if not message.strip():
                raise ValueError("message must not be empty")
            outgoing = f"[MemoryVLA request_id={request_id}]\n{message}"
        result = await cloudcli.send_message(session_id, outgoing)
        if track_result and result.get("submitted") is True:
            result["tracked"] = True
        return result
    return await _run_write(request_id, payload, submit)


@mcp.tool(
    name="wait_agent_result",
    title="Wait for a tracked agent reply",
    description=(
        "Read-only bounded wait (0-25 seconds) for the exact request_id "
        "submitted through send_message with track_result=true. Returns "
        "finished only for the matching latest user message and stable idle "
        "assistant reply; task_success is not inferred. Repeat safely on "
        "timeout; never re-dispatch the original task."
    ),
    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
)
async def wait_agent_result(
    session_id: str, request_id: str, timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    try:
        request_id = _validate_request_id(request_id)
        return await cloudcli.wait_agent_result(
            session_id, request_id, timeout_seconds=timeout_seconds,
        )
    except Exception as exc:
        return _error_result(exc)


@mcp.tool(
    name="stop_agent",
    title="Stop one agent",
    description=(
        "Stop only the named memory_vla CloudCLI session through its native "
        "chat.abort mechanism."
    ),
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def stop_agent(session_id: str, request_id: str) -> dict[str, Any]:
    return await _run_write(
        request_id,
        {"tool": "stop_agent", "session_id": session_id},
        lambda: cloudcli.stop_agent(session_id),
    )



# Direct native job tools use the same durable ledger as other MCP writes.
# Preview calls may trigger the native source preparation, but not a job start.
@mcp.tool(name="preview_job", title="Preview native job",
          description="Native B1K2026 preview. Supply kind and the exact existing Workbench request; returns preview_sha256. Also supports kind=benchmark for registered native B1K restoration/diagnostic modes. Does not start a job.",
          annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False))
async def preview_job(kind: str, request: dict[str, Any]) -> dict[str, Any]:
    try:
        return await job_control.preview(kind, request)
    except Exception as exc:
        return _error_result(exc)


async def _start_native(kind: str, request: dict[str, Any], preview_sha256: str,
                        request_id: str) -> dict[str, Any]:
    return await _run_write(request_id,
        {"tool": "start_" + kind, "request": request, "preview_sha256": preview_sha256},
        lambda: job_control.start(kind, request, preview_sha256))


@mcp.tool(name="start_training", title="Start native training",
          description="Start one B1K2026 A100 training with an agent_plan binding and matching preview, or resume an existing native run with request {operation: resume, run_id, reason, discard_unsaved_steps}. Preview the identical request first. Unique request_id required. Verify worker and first step separately.",
          annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False))
async def start_training(request: dict[str, Any], preview_sha256: str, request_id: str) -> dict[str, Any]:
    return await _start_native("training", request, preview_sha256, request_id)


@mcp.tool(name="start_inference", title="Start native inference",
          description="Load one exact checkpoint on an explicit A100 GPU/port via the native Workbench, with matching preview and request_id. Check readiness separately.",
          annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False))
async def start_inference(request: dict[str, Any], preview_sha256: str, request_id: str) -> dict[str, Any]:
    return await _start_native("inference", request, preview_sha256, request_id)


@mcp.tool(name="start_evaluation", title="Start native evaluation",
          description="Start B1K2026 evaluation on local GPU against a matching ready A100 inference service; explicit rollout budget, seed, preview and request_id.",
          annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False))
async def start_evaluation(request: dict[str, Any], preview_sha256: str, request_id: str) -> dict[str, Any]:
    return await _start_native("evaluation", request, preview_sha256, request_id)


@mcp.tool(name="get_job_detail", title="Read native job detail",
          description="Read exact native B1K2026 job (including benchmark) by kind and ID. Inference ID is pid:start_ticks; includes bounded metrics, checkpoint/progress and available log tail.",
          annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False))
async def get_job_detail(kind: str, job_id: str) -> dict[str, Any]:
    try:
        return await job_control.detail(kind, job_id)
    except Exception as exc:
        return _error_result(exc)


@mcp.tool(name="stop_job", title="Stop or pause one native job",
          description="Request training pause at next checkpoint, evaluation pause preserving records, or stop an exact inference process or native benchmark. No force kill, deletion or stop-all. Check terminal state separately.",
          annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False))
async def stop_job(kind: str, job_id: str, request_id: str) -> dict[str, Any]:
    return await _run_write(request_id,
        {"tool": "stop_job", "kind": kind, "job_id": job_id},
        lambda: job_control.stop(kind, job_id))


@mcp.tool(name="start_benchmark", title="Start native diagnostic benchmark",
          description="Start one registered B1K2026 stage restoration or simulation diagnostic on an explicit local GPU. Use preview_job(kind=benchmark) with the exact native request and a unique request_id. No shell commands or arbitrary scripts.",
          annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False))
async def start_benchmark(request: dict[str, Any], preview_sha256: str, request_id: str) -> dict[str, Any]:
    return await _start_native("benchmark", request, preview_sha256, request_id)


@mcp.tool(name="list_benchmarks", title="List native diagnostic benchmarks",
          description="List registered B1K2026 restoration and action diagnostic jobs, active first, including completed and failed history. Optional exact mode filter.",
          annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False))
async def list_benchmarks(limit: int = 30, mode: str | None = None) -> dict[str, Any]:
    try:
        return await job_control.list_benchmarks(limit=limit, mode=mode)
    except Exception as exc:
        return _error_result(exc)


@mcp.tool(name="get_benchmark_detail", title="Read native diagnostic benchmark",
          description="Read one exact native diagnostic job by job_id, including progress, bounded log, source digest, report summaries and output directory.",
          annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False))
async def get_benchmark_detail(job_id: str) -> dict[str, Any]:
    try:
        return await job_control.detail("benchmark", job_id)
    except Exception as exc:
        return _error_result(exc)


@mcp.tool(name="stop_benchmark", title="Stop one native diagnostic benchmark",
          description="Request a native Workbench stop for exactly one live registered diagnostic job. Preserves records and uses the existing process identity guard. No deletion or stop-all.",
          annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False))
async def stop_benchmark(job_id: str, request_id: str) -> dict[str, Any]:
    # Canonicalize alias with stop_job so request_id dedup covers both.
    return await _run_write(request_id,
        {"tool": "stop_job", "kind": "benchmark", "job_id": job_id},
        lambda: job_control.stop("benchmark", job_id))


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
