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

## Tools

Read-only:

- `get_resources`
- `get_experiments`
- `get_results`
- `list_agents`
- `get_agent_messages`
- `get_git_status`: local HEAD, cached origin/main, ahead/behind, changed paths, conflicts and Git operation markers.
- `get_git_diff(paths, scope)`: bounded tracked diff for explicit repository-relative paths; scopes `working`, `staged`, `unstaged`, `local_commits`.

Git readers never fetch, merge, or modify the index. LFS filters are disabled for read-only compatibility; LFS paths may be conservatively marked dirty. Cached origin/main is not live GitHub. Snapshots are not write locks; check both sides again before editing or committing, and coordinate overlapping files. Untracked contents are not returned; truncated results require targeted follow-up.

Write:

- `create_agent`
- `send_message`
- `stop_agent`

For short, interactive engineering iterations, submit `send_message` with
`track_result=true`, then call `wait_agent_result(session_id, request_id,
timeout_seconds=20)`. The latter is read-only, with a 25-second maximum
wait. Repeat only the wait on timeout or running status, not the send.
A finished conversation means a matching new assistant reply and stable
idle state, not that tests or an experiment passed. The latest reply is
the evidence to inspect. A superseded or ambiguous request must not be
treated as completed. If the tracked user message is no longer in the
latest 100 messages, the wait cannot certify it; use the task's recorded
artifacts and explicit history inspection instead. Long polling cannot
wake a ChatGPT conversation after it has ended; hourly monitoring remains
a fallback, not the interactive control loop.

Every write requires a unique `request_id`. The service persists a small JSON
ledger under `outputs/memory_vla_mcp/` and safely rejects duplicate network
attempts. `MEMORY_VLA_MCP_STATE_DIR` may relocate this local runtime state.

The service accepts no caller-supplied project path, working directory, URL,
or shell command. Agent sessions are restricted to
`/nvme3/projects/memory_vla`, and stopping one session does not stop training,
evaluation, inference, or any other agent.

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


## Direct native job control (B1K-2026)

These six tools call the existing 8765 API, without CloudCLI:

- preview_job(kind, request): native prepare, returns preview_sha256.
- start_training / start_inference / start_evaluation(request, preview_sha256, request_id):
  revalidate the same request, then submit exactly once per request ID.
- get_job_detail(kind, job_id): exact native inventory record, bounded metrics/log.
- stop_job(kind, job_id, request_id): checkpoint-safe training pause, evaluation
  pause or process-identity-checked inference stop.

Scope: A100 training/inference, local 4090 evaluation, native b1k2026 only.
Training uses the existing agent_plan binding and canonical run ID; no implicit
agent session is created. Evaluation requires an already ready A100 policy,
explicit GPU, seed and rollout budget (1–100 per environment). The existing
native validators, resource checks, checkpoint identity, stage and version
rules remain authoritative. No arbitrary URL, command, file read or deletion.
Preview may prepare native source but does not launch a job. A preview digest
binds the exact request and available native checkpoint identity; start repeats
native preview rather than relying on stale resource availability.
A returned submission/stop request is not actual running/terminal evidence;
check get_experiments and get_job_detail. Inference IDs use pid:start_ticks.
If a response is lost, do not retry with a new request ID until inventory
has been reconciled. The existing persistent ledger prevents replay of the
same request. Do not use this to bypass existing plan acceptance.

Offline tests (no GPU):
    python -m unittest discover -s tests -p test_mcp_job_control.py

Deploy after a safe Git synchronization (do not reset a dirty worktree).
Run the tests in the MCP virtual environment, then restart only
memory-vla-mcp.service, not 8765, CloudCLI, or any GPU worker. Refresh the
connected MCP tool list and first verify read-only get_job_detail on existing
records; use native preview before any explicitly authorized launch.

### Native training recovery

Use `preview_job(kind="training", request={"operation":"resume","run_id":<exact existing run>,"reason":<reason>,"discard_unsaved_steps":true|false})`, then `start_training` with the identical request and preview digest. The adapter uses the native job's current resume affordance and authoritative checkpoint/source identity, not arbitrary caller paths. An explicit true flag is required only for recorded unsaved-step rollback. No new run ID, changed training recipe, or duplicate live worker; the native backend archives discarded metrics. Inspect job detail (including native queue/error) after submission. Diagnose real storage or hardware errors before retrying.


## Additional direct engineering operations

A6000 is optional for the present workflow: unavailable telemetry remains a warning, not a failure of the required 4090/A100 resource query. Explicitly selecting A6000 still reports its actual availability.

| Tool | Native capability |
|---|---|
| get_storage | Registered storage disks, inode counters, directory metadata and on-demand size (no cleanup) |
| get_service_health | Fixed systemd unit/port checks, detected tunnel units, loaded MCP module hashes and latest Git receipt |
| deploy_source | Explicit A100 native source snapshot synchronization of the requested local HEAD; no GPU admission or restart |
| run_tests | Registered CPU-only git, mcp or archive regression suites; bounded logs and actual exit/test counts |
| get_job_options | Native training/inference/evaluation/benchmark options with paged field selection |
| control_job | Same-run resume, additional training, queue cancellation, scheduled stop, evaluation resume/append |
| get_diagnostics | Verified registered native evaluation episode keys and recorded L1/L2/L3 data; no synthetic evidence |
| get_artifact | Registered native job artifacts/metrics/configuration/validation/logs |
| get_request_status | Existing exact request-ledger receipt; no replay or inference of job success |

Use `get_service_health` to distinguish a Git checkout update from a running MCP process still using previous modules. For a new MCP release, run the fixed CPU tests and restart only the existing 8767 MCP service, then refresh the connected tool list. Do not restart 8765 or GPU jobs just to refresh MCP tools. The new local inode fallback does not require reloading 8765; A100 storage uses its existing SSH resource query.

For lifecycle changes requiring native preview, call `control_job(preview=true,...)` then submit the identical operation/parameters with `preview=false`, the returned `preview_sha256` and a unique `request_id`. Cancel and scheduled stop can submit directly using exact job identity; native validation remains authoritative. For large reads, use the returned field catalog and offset/limit; a missing section or unavailable artifact is not a measured zero. Read-only or mock tests are not GPU acceptance. Do not retry uncertain job submissions blindly; use the request receipt and real job inventory.

Git synchronization is independent of device health. After cloud code commits, actively invoke sync_git and verify the exact HEAD; deploy_source is separate and explicit.
