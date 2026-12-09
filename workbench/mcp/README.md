# MemoryVLA MCP

This service exposes the existing MemoryVLA Workbench and CloudCLI control
surfaces through the official Python MCP SDK and FastMCP over Streamable HTTP.
It listens only on loopback.

## Runtime

Create a dedicated environment and install the pinned dependencies:

```sh
python3 -m venv ~/.venvs/memory-vla-mcp
~/.venvs/memory-vla-mcp/bin/pip install -r workbench/mcp/requirements.txt
```

Start the service:

```sh
cd /nvme3/projects/memory_vla
CLOUDCLI_JWT_FILE="$HOME/.config/memory-vla-mcp/cloudcli.jwt" \
MEMORY_VLA_MCP_PORT=8767 \
~/.venvs/memory-vla-mcp/bin/python workbench/mcp/server.py
```

The formal endpoint is `http://127.0.0.1:8767/mcp`. Port `8766` was already in
use by an unrelated service, so it is not stopped or reused.

## CloudCLI Credential

CloudCLI read routes require a JWT. The MCP service reads it only from
`CLOUDCLI_JWT_FILE`; it never writes the token to logs or the request ledger.
The file must be mode `600`.

Run the following locally to log in without echoing or putting the password or
JWT in shell history. It writes the returned JWT directly to the protected
credential file:

```sh
~/.venvs/memory-vla-mcp/bin/python - <<'PY'
import getpass
import http.client
import json
import os
from pathlib import Path

host, port = "100.100.2.20", 3010
username = input("CloudCLI username: ").strip()
password = getpass.getpass("CloudCLI password: ")
body = json.dumps({"username": username, "password": password})

connection = http.client.HTTPConnection(host, port, timeout=15)
connection.request(
    "POST",
    "/api/auth/login",
    body=body,
    headers={"Content-Type": "application/json"},
)
response = connection.getresponse()
payload = json.loads(response.read())
if response.status != 200 or not payload.get("token"):
    raise SystemExit(
        f"CloudCLI login failed with HTTP {response.status}: "
        f"{payload.get('code') or payload.get('error') or 'unknown error'}"
    )

target = Path.home() / ".config" / "memory-vla-mcp" / "cloudcli.jwt"
target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
os.chmod(target.parent, 0o700)
descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
    handle.write(payload["token"])
print(f"CloudCLI JWT written to {target}")
PY
```

Restart the MCP service after changing the JWT:

```sh
systemctl --user restart memory-vla-mcp.service
```

The installed CloudCLI `POST /api/agent` route hardcodes
`bypassPermissions`, so this service does not use it. It allocates a native
session with `POST /api/providers/sessions`, then uses the authenticated
WebSocket `chat.send` path with `acceptEdits`. For the installed Codex runtime,
that maps to `workspace-write` with `approvalPolicy=never`.

Network access is a separate host permission. Each chat starts or resumes a
fresh Codex exec process; `acceptEdits` selects the sandbox but does not pass a
network override. Do not remove it to inherit UI permissions: the installed
runtime's locally modified default can disable sandboxing. See
[Codex network permissions](../../docs/workbench/mcp-codex-permissions.md) for
configuration precedence, the host/port allowlist distinction, administrator
handoff, validation, and rollback. No network permission change is deployed by
this documentation.

The model and reasoning effort are read from `~/.codex/config.toml`; no model
name is hardcoded. `MEMORY_VLA_CODEX_CONFIG` can point at another local config.

## Ten public MCP tools

Use the five domains below. Older tool names are internal handlers, not public MCP tools. Refresh the connected tool list after updating this service; no new service, port, tunnel or business API is required.

| Domain | Tool | Views / actions |
|---|---|---|
| Resources | `get_resources` | view=gpu (default), storage, health |
| Experiments | `get_experiments` | view=list (default), detail, options, benchmarks |
| Experiments | `preview_job` | Native preview by kind/request |
| Experiments | `control_job` | operation=start, stop, resume, additional_training, cancel, stop_at, append |
| Results | `get_results` | view=summary (default), diagnostics, artifact |
| Engineering | `get_git_status` | view=status (default), diff |
| Engineering | `sync_git` | Synchronize exact expected_commit |
| Engineering | `engineering_action` | action=deploy, test, receipt |
| Agent | `agent_query` | action=list, messages, wait |
| Agent | `agent_control` | action=send, stop, create |

### Usage

- GPU inventory: `get_resources()`. A6000 is optional, not a failure of 4090/A100. Disk/inode information: `get_resources(view="storage",host="A100")`; registered directory browse/size use action/path. Health and loaded source: `get_resources(view="health")`.
- Read exact job: `get_experiments(view="detail",kind="training",job_id="...")`; native options: view=options with kind; benchmark inventory: view=benchmarks.
- Start any native training, inference, evaluation or benchmark: `preview_job(kind=...,request=...)`; then `control_job(kind=...,operation="start",parameters=<same request>,preview=false,preview_sha256=<returned digest>,request_id=<unique ID>)`.
- Existing job control: `control_job(kind=...,job_id=...,operation=...,parameters=...,preview=true)`. Submit with preview=false and a unique request_id; use matching preview_sha256 for continuations. Stop defaults to a read-only job detail when preview=true; stop, cancel and stop_at may explicitly submit without a digest. No arbitrary command or force kill.
- Same-run training recovery: operation=resume, kind=training, exact job_id, parameters={reason,discard_unsaved_steps}. Explicitly acknowledge actual unsaved steps; native checkpoint/source identity and queue recovery remain authoritative. Additional training requires explicit learning rate, scheduler and budget. Evaluation resume retains original budget; append supplies additional_episodes.
- Diagnostic data: `get_results(view="diagnostics",job_id=...)` lists episode keys; select episode_key/section/field. Registered configuration, metrics, checkpoints and log: view=artifact with kind/job_id/artifact. Page via offset/limit. Missing evidence is not a measured zero.
- Git: `get_git_status()` remains a read-only snapshot, not a lock or live GitHub query; view=diff uses exact paths and scope (working/staged/unstaged/local_commits). After cloud commits invoke `sync_git(expected_commit=...,request_id=...)` and verify HEAD. Git synchronization never depends on GPU/device state. Deployment is separate: `engineering_action(action="deploy",expected_commit=...,request_id=...)`. CPU tests: action=test, suite=git/mcp/archive. Historical ledger: action=receipt, request_id.
- Agent: `agent_query(action="list")` or messages with session_id. `agent_control(action="send",session_id=...,message=...,request_id=...,track_result=true)`; `agent_query(action="wait",session_id=...,request_id=...,timeout_seconds=20)` reads the matching reply (max 25 seconds). Repeat only the wait on timeout. A finished reply is not proof an experiment passed. Create only when explicitly authorized.

Native Workbench validators, existing frozen-source/plan bindings, resource checks, stable job identity and persistent deduplication remain unchanged. Scope: A100 training/inference, local 4090 evaluation and native B1K2026 diagnostics. Inference IDs use pid:start_ticks. An accepted submission or stop request is not proof of readiness or completion; verify actual job state. Do not retry uncertain writes with a new request_id until reconciled. Every write uses a unique request_id; the same ledger and payload hashes preserve replay protection across this consolidation.

The service accepts no arbitrary shell command, URL, project path or deletion. Agent sessions are restricted to the existing project. Stopping an Agent is not stopping a GPU worker. LFS filters are disabled for read-only Git compatibility. Reports and request receipts stay local.

### Release verification

Run the CPU-only regression suites in the MCP virtual environment, including test_memory_vla_mcp.py (exact ten-tool schema and routing), test_mcp_job_control.py, test_mcp_operations.py, test_workbench_git_sync.py and test_training_archive.py. Only restart memory-vla-mcp.service on 8767, not 8765, CloudCLI, tunnel or GPU workers. Refresh the client tool list, then verify read-only calls. Keep new operations under these ten tools; do not add public aliases for each new Workbench feature.

## Tunnel

Use the installed `tunnel-client` with its normal secure credential setup,
retain the tunnel ID, and point it at the local service:

```sh
export CONTROL_PLANE_API_KEY='file:/absolute/path/to/existing-control-plane-key'
CONTROL_PLANE_TUNNEL_ID=tunnel_6b10d82bbe748191b0ffbb500dd249c7 \
MCP_SERVER_URL=http://127.0.0.1:8767/mcp \
tunnel-client run --health.listen-addr 127.0.0.1:0
```

If the existing secure credential is already exported under a variable, use
`env:VARIABLE_NAME` as the `CONTROL_PLANE_API_KEY` value instead. Do not pass
`--embedded-stateless-mcp-stub`, and never put a literal API key in command
history or a repository file.

The tested temporary rollback command is:

```sh
CONTROL_PLANE_TUNNEL_ID=tunnel_6b10d82bbe748191b0ffbb500dd249c7 \
CONTROL_PLANE_API_KEY='file:/absolute/path/to/existing-control-plane-key' \
tunnel-client run --embedded-stateless-mcp-stub \
  --health.listen-addr 127.0.0.1:0
```

Use `tunnel-client run --help` on the installed client to confirm additional
control-plane flags.
