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
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.server
```

The formal endpoint is `http://127.0.0.1:8767/mcp`. Port `8766` was already in
use by an unrelated service, so it is not stopped or reused.

## CloudCLI Credential

CloudCLI read routes require a JWT. The MCP service reads it only from
`CLOUDCLI_JWT_FILE`; it never writes the token to logs or the request ledger.
The file must be mode `600`. The service refreshes the JWT before its final
three days and watches for the valid `X-Refreshed-Token` response header. A
rotated JWT is written back atomically with mode `600`, and a background
keepalive checks every six hours while the MCP service is running.

Run the following locally to log in without echoing or putting the password or
JWT in shell history. The command prompts for both values and writes the
returned JWT directly to the protected credential file:

```sh
~/.venvs/memory-vla-mcp/bin/python workbench/mcp/login_cloudcli.py
```

After the initial login, no manual refresh is normally required. The JWT file
is read for every request, so replacing it does not require a restart. If the
MCP service and CloudCLI remain available, the keepalive rotates the token
indefinitely. An already-expired JWT cannot be refreshed by CloudCLI; run the
login script once to bootstrap a new seven-day token. The same one-time login
is required after the MCP service has been stopped for more than seven days.

Restart the MCP service after deploying authentication code:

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

## Public MCP tools

Use the five domains below. The current server publishes 13 tools, including three notification tools. Older handler names are internal, not public MCP tools. Refresh the connected tool list after updating this service; no new service, port, tunnel or business API is required.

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

### Create a GitHub Issue

Use the existing engineering tool and fixed repository `goudan009/memory_vla`.
The service prefers a dedicated, private GitHub Issues token file owned by the
service account (mode 600; set `MEMORY_VLA_GITHUB_ISSUES_TOKEN_FILE` or use the
default `~/.config/memory-vla-mcp/github-issues.token`). A fine-grained token
should be restricted to this repository and Issues read/write; it is never
passed in an MCP request, logged, or returned. Existing service GitHub token
environment variables or an authenticated GitHub CLI are also supported.
No caller-controlled repositories, URLs, or shell commands are accepted.
The preview checks authenticated read access and shows the exact title/body;
only a successful creation proves write permission. Confirm the intended
public Issue content with the user before submitting.

```json
{"action":"receipt","storage_operation":"github_issue","request_id":"issue-preview-001","preview":true,"script_args":["{\"op\":\"create\",\"title\":\"Example\",\"body\":\"Issue details\"}"]}
```

After reviewing the returned payload, submit the same request using
`preview=false`, the returned `preview_sha256`, and a unique `request_id`.
A successful response gives the Issue number, URL and verified readback.
A known created-but-unverified Issue retains its URL. On unknown submission,
check the existing request receipt and GitHub before any new request; do not
automatically retry. No Issue is created by preview.

### Shared manuscript

Frozen manuscripts use the registered Workbench `paper/traceability/manifest.json` and its verified Markdown snapshot. New unfrozen working manuscripts use the existing private shared ledger. The existing
`/api/paper-manuscripts` endpoint layers chapter revisions and shared comments
on that source; the MCP does not keep a second manuscript database. Web and MCP
read the same API response. Chapter updates append one chapter revision and do
not create a whole-manuscript version. Registered experiment, method-version,
checkpoint and evaluation links are returned as registered evidence, not
claimed as live-verified results.

Read through `get_results`:

```json
{"view":"manuscripts"}
{"view":"manuscript","paper_id":"<paper_id>"}
{"view":"manuscript","paper_id":"<paper_id>","section_path":["摘要"]}
{"view":"manuscript_history","paper_id":"<paper_id>","section_path":["摘要"],"include_text":true,"offset":0,"limit":30}
{"view":"manuscript_comments","paper_id":"<paper_id>"}
```

When the frozen manifest and the local draft registry are both empty,
`{"view":"manuscripts"}` returns `ok: true` with `"papers": []`, `"total": 0`,
`"current_selection": "empty"`, and `"empty": true`.

To create and register a new working manuscript when the registry is empty
(or add a distinct paper), use `engineering_action(action="manuscript",
manuscript_operation="create")` with `manuscript_request` containing a unique
`paper_id`, `title`, and optional Markdown `text` (if omitted, an editable
outline is generated). Preview first; submit the same request with
`preview=false`, its `preview_sha256` and a unique `request_id`. Read back via
`get_results(view="manuscript", paper_id=...)`. The initial Markdown and
chapter changes are retained in the existing private Workbench ledger.
The response explicitly marks `source_kind="local_draft"` / `frozen=false`;
`paper_revision="draft:<sha256>"` is not a Git commit. Local drafts are shared
by Web and MCP, but are not registered frozen evidence. Duplicate IDs are
rejected; explicit future freezing requires a separate reviewed Git
registration, and does not overwrite a local draft.

```json
{"action":"manuscript","manuscript_operation":"create","request_id":"paper-create-preview-001","preview":true,"manuscript_request":{"paper_id":"paper-new","title":"新论文","text":"# 新论文\n\n## 摘要\n\n待撰写。\n"}}
```

For edits use the existing `engineering_action` tool with
`action="manuscript"`, `manuscript_operation="update"` and a
`manuscript_request` object containing the exact paper identity, current
`expected_working_sha256`, `section_path`, an operation (`text`, `replace`,
`edits`, or `rollback_revision_id`) and a nonempty `reason`. Preview is the
default. Submit the same request with `preview=false`, the preview's
`preview_sha256`, and a unique `request_id`. A stale base/working digest returns
`manuscript_conflict` (HTTP 409). Submission is never automatically retried;
accepted writes are read back and checked against the chapter and working-copy
hash. Comment create/update/delete uses `manuscript_operation="comment"`,
`preview=false`, a unique `request_id`, and the shared-comment fields supported
by `/api/paper-manuscripts/comments`.

Example preview (read current identity and hash first):

```json
{
  "action":"manuscript",
  "manuscript_operation":"update",
  "request_id":"paper-edit-preview-001",
  "preview":true,
  "manuscript_request":{
    "paper_id":"<paper_id from current read>",
    "revision_id":"<revision_id from current read>",
    "paper_revision":"<paper_revision from current read>",
    "manuscript_sha256":"<manuscript_sha256 from current read>",
    "expected_working_sha256":"<current working_sha256>",
    "section_path":["摘要"],
    "replace":{"find":"旧段落","replace":"新段落"},
    "reason":"说明本次章节修改"
  }
}
```

Replace each placeholder with the corresponding value returned by the current
manuscript read; never copy an assumed identity.

### Usage

- GPU inventory: `get_resources()`. A6000 is optional, not a failure of 4090/A100. Disk/inode information: `get_resources(view="storage",host="A100")`; registered directory browse/size use action/path. Health and loaded source: `get_resources(view="health")`.
- Read exact job: `get_experiments(view="detail",kind="training",job_id="...")`; native options: view=options with kind; benchmark inventory: view=benchmarks.
- Start any native training, inference, evaluation or benchmark: `preview_job(kind=...,request=...)`; then `control_job(kind=...,operation="start",parameters=<same request>,preview=false,preview_sha256=<returned digest>,request_id=<unique ID>)`.
- Existing job control: `control_job(kind=...,job_id=...,operation=...,parameters=...,preview=true)`. Submit with preview=false and a unique request_id; use matching preview_sha256 for continuations. Stop defaults to a read-only job detail when preview=true; stop, cancel and stop_at may explicitly submit without a digest. No arbitrary command or force kill.
- Same-run training recovery: operation=resume, kind=training, exact job_id, parameters={reason,discard_unsaved_steps}. Explicitly acknowledge actual unsaved steps; native checkpoint/source identity and queue recovery remain authoritative. Additional training requires explicit learning rate, scheduler and budget. Evaluation resume retains original budget; append supplies additional_episodes.
- Diagnostic data: `get_results(view="diagnostics",job_id=...)` lists episode keys; select episode_key/section/field. Registered configuration, metrics, checkpoints and log: view=artifact with kind/job_id/artifact. Training `artifact="train.log"` is a fixed alias for the registered job's bounded `train.log` tail; it accepts no path. Page via offset/limit. Missing evidence is not a measured zero.
- Git: `get_git_status()` remains a read-only snapshot, not a lock or live GitHub query; view=diff uses exact paths and scope (working/staged/unstaged/local_commits). After cloud commits invoke `sync_git(expected_commit=...,request_id=...)` and verify HEAD. Git synchronization never depends on GPU/device state. Deployment is separate: `engineering_action(action="deploy",expected_commit=...,request_id=...)`. CPU tests: action=test, suite=git/mcp/archive. Historical ledger: action=receipt, request_id.
- Agent: `agent_query(action="list")` or messages with session_id. `agent_control(action="send",session_id=...,message=...,request_id=...,track_result=true)`; `agent_query(action="wait",session_id=...,request_id=...,timeout_seconds=20)` reads the matching reply (max 25 seconds). Repeat only the wait on timeout. A finished reply is not proof an experiment passed. Create only when explicitly authorized.

Native Workbench validators, existing frozen-source/plan bindings, resource checks, stable job identity and persistent deduplication remain unchanged. Scope: A100 training/inference, local 4090 evaluation and native B1K2026 diagnostics. Inference IDs use pid:start_ticks. An accepted submission or stop request is not proof of readiness or completion; verify actual job state. Do not retry uncertain writes with a new request_id until reconciled. Every write uses a unique request_id; the same ledger and payload hashes preserve replay protection across this consolidation.

The service accepts no arbitrary shell command, URL or project path. Remote branch deletion is restricted to the registered MemoryVLA origin and the archived, leased workflow below. Agent sessions are restricted to the existing project. Stopping an Agent is not stopping a GPU worker. LFS filters are disabled for read-only Git compatibility. Reports and request receipts stay local.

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

### Isolated engineering scripts

Use engineering_action action=test, suite=isolated, exact branch and expected_commit, script=tests/engineering/probe.py, script_args=["--count","5"], artifacts=["metrics.json"]. Preview first and submit with matching hash and request ID. The CPU sandbox is offline with no host data/GPU mounts; write requested UTF-8 JSON/CSV/text outputs under MEMORY_VLA_RESULT_DIR. Four files maximum, 16 KiB each. Exit zero and all requested artifacts present are required for success. Retrieve the durable receipt by request ID. No GPU, live log streaming, cancellation or arbitrary host path access is introduced by this change.

### Local Agent MCP client (native discovery or official SDK)

Use native MCP tools when available. If model-native discovery is empty, use the fixed local CLI with the already installed pinned MCP environment. The CLI initializes an official SDK session to the same loopback 8767 endpoint, lists the exact ten-tool catalog, and permits five public read-only tools via query. It does not implement arbitrary write calls or a second service. No automatic write retries, proxy, redirect, alternate endpoint or permission changes.

```sh
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli tools
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli query get_resources --args '{"view":"health"}'
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli query get_experiments --args '{"view":"list","limit":3}'
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli query get_git_status --args '{"view":"status"}'
```

Use the pinned interpreter for all CLI commands below. Existing engineering preview/submit/receipt commands use the same SDK transport. Report the actual route and any SDK/permission failure; never treat a native discovery miss as service failure. Existing engineering authorization and cloud ownership of formal jobs stay unchanged.

Batch read-only polling: `batch --args '[{"tool":"get_resources","args":{"view":"health"}},{"tool":"get_experiments","args":{"view":"list","kind":"training","limit":3}}]'` on the same pinned CLI. One SDK session, 1–8 read-only items, bounded cumulative output; partial results are explicit. New sessions and tracked sends use the same request marker. A fresh persisted user message (or scoped steering acknowledgment) confirms submission; unconfirmed transport returns submission_unknown, submitted=null, redispatch_safe=false. Observe the original session/request rather than resubmit. The exact ten-tool service remains unchanged.

### Scoped Agent dispatch

Before sending, read agent_query(action=messages,session_id=...,limit=100). Review dispatch_context and the latest task, not only idle state. Send requires five leading lines: 【任务】short title, 【目的】purpose, 【范围】stable ASCII scope, 【衔接】continue or handoff, 【上下文】exact dispatch_context.sha256. Continue must match the previous explicit scope. Handoff explicitly changes context; it is not allowed while running. Legacy unbound conversations require a first handoff. Create uses the first three headers only and requires user authorization. Existing session model is preserved. Context rejection means no dispatch; review and use a new request id. Uncertain delivery never redispatches automatically. The existing request ledger retains the exact scoped Agent target without storing task text. External UI changes are not locked by MCP; a snapshot is a precondition, not an exclusive conversation lock.

### Agent rollover and lifecycle evidence

Long history (1000 messages or more) raises a review hint, not a token estimate or automatic session launch. When authorized to rotate, create with the usual three headers plus 【前序会话】exact prior session UUID, 【前序上下文】latest dispatch_context.sha256, and 【交接摘要】20–1500 characters of verified task/evidence/pending scope and restrictions. Verify predecessor is idle and visible. Existing scope must match; an unbound legacy session needs explicit current scope. Keep history; block duplicate successors and subsequent sends to a confirmed predecessor. Existing role bindings are derived from confirmed receipts; role_directory is not an availability proof. Missing sessions require explicit review, never invented context. No automatic dispatch.

Health now distinguishes a running unit, port reachability and observation failure, and reports installed systemd Restart policy and restart count. A completely unreachable MCP cannot restart itself through a tool call. Use installed service supervision or the existing protected restart preview when available; never restart GPU workers to fix control-plane health. `get_experiments(view="options",kind="evaluation",field="lifecycle_health")` provides queue state counts, stale reaper checks, historical review and unreleased-service errors without changing evaluation results or replaying jobs. Waiting checkpoints are normal. Dirty concurrent auto-evaluation source edits must be reconciled before modifying those modules.

Agent aliases are numbered per role (e.g. 工作台优化-1, 工作台优化-2). The request ledger reserves the next generation for a new session, preserves the alias across same-role continuation, and retains predecessor/successor UUIDs and version_history. Failed reservations are not reused. Native provider titles remain separately available as native_name; new sessions receive the alias in the initial summary. Never route a write by alias alone.

### Local Agent and Workbench share the same engineering jobs

Use the existing authorized MCP endpoint or run from the repository root:

```sh
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli preview -f engineering.json
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli submit -f engineering.json --digest PREVIEW_SHA256
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli history
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli status REQUEST_ID
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli log REQUEST_ID
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli cancel REQUEST_ID --confirm
```
Config fields: request_id, branch, expected_commit, script/test_files, script_args, artifacts, runtime_profile, timeout_seconds and optional registered data_id/data_split. CLI uses the same engineering_action endpoint and durable receipts; background mode is mandatory for CLI submissions. Preview and explicit digest required. No changes to Agent sandbox/network permissions; report denied loopback access instead of bypassing. Workbench top-right Engineering Status shows the latest 30 generic job metadata records; raw logs and artifacts remain in authorized MCP/CLI receipt access, not public browser status.

PNG test artifacts: flat `.png` names, up to 32 KiB per raster and 1024x1024 dimensions; receipt exposes base64, SHA-256, size and dimensions. Text limit remains 16 KiB. This is a small-image transport, not general video transport. Use the same MCP receipt or local CLI; do not create another artifact endpoint.

Checkpoint metadata query: get_resources(view=storage, action=browse, host=A100 or 4090, path=<canonical B1K2026 checkpoint directory>, checkpoint_sha256=<recorded full hash>). Only recorded run/step/hash and selected config scalars are returned; weights are not rehashed. Local CLI: ~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli checkpoint --host A100 --path PATH --sha256 HASH.

Local CUDA engineering: specify runtime_profile=gr00t_gpu and gpu_index=<explicit local index> with script, artifacts and exact commit in existing preview/submit. Preview binds GPU UUID/minor. No additional GPU allocation lock; use only trusted project scripts. Existing CPU profile remains unchanged. A100 remote generic scripts are not yet supported.
Storage compatibility: action=receipt, storage_operation=transfer_list/transfer_status/transfer_start (recipe_id; submit with matching preview digest), cleanup_preview/cleanup_status (cleanup_job_id). Transfer copies and verifies; does not clear source. No permanent deletion via MCP.

### Native evaluation full log pages

Use `get_results(view="artifact",kind="evaluation",job_id="<exact native ID>",artifact="log_pages")` to enumerate recorded evaluator and parent logs. Use `field` from that catalog, `offset=0`, `limit=50`; follow `next_offset` until null. Offsets are bytes and limit units are 128 bytes (1..200). Pages retain UTF-8 boundaries; logs can grow while running. Only fixed native log filenames within the registered job output are accepted. `log_tail` remains unchanged. No new tool schema required.

### Durable engineering output pages

Committed scripts may declare up to four existing allowed flat output names. Small outputs remain inline; larger UTF-8 text/JSON/CSV/log or PNG outputs up to 4 MiB each are retained in a per-request directory outside the sandbox, with SHA-256 and size in the receipt. PNG dimensions are limited to 4096×4096. Read exact declared output using `engineering_action(action="receipt",request_id=...,artifacts=["result.txt"],offset=0,limit=16384)`; follow `next_offset` until null. Each page is base64 of raw bytes (not independent UTF-8 text); concatenate decoded bytes and verify SHA-256. Local CLI: `~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli artifact REQUEST_ID result.txt --offset 0 --limit 16384`. Historical inline artifacts work too. No arbitrary host files, video, or browser rendering added. Retention is explicit; no automatic research output deletion.

### Runtime prerequisite inventory

`engineering_action(action="receipt",request_id="runtime-inventory",diagnostic_id="runtime_inventory")` or local CLI `runtimes` checks registered local and A100 Python profiles, executables and actual bubblewrap namespace smoke. It uses only the configured A100 host, no caller-supplied command or path. A successful inventory does not certify remote execution.

### A100 generic CPU scripts

Use isolated script mode, background=true, runtime_profile=a100_cpu (older tool schema: diagnostic_id=a100_script, runtime_profile=auto). The existing worker checks out the exact commit, sends only a bounded standalone script and literal arguments to the registered A100 native Python, and runs it in offline bubblewrap. No live project/data mounts, GPU devices or arbitrary remote command. Outputs are returned to existing receipt and artifact pages; logs are available after execution. The remote timeout and stdin-disconnect watchdog bound orphan risk; cancellation on disconnect is not proof of immediate remote termination. Multi-file repository execution and A100 GPU remain separate work.

A100 GPU standalone scripts use runtime_profile=a100_gpu (compatibility diagnostic_id=a100_gpu_script), explicit gpu_index. Selected physical UUID and driver minor are bound in preview and revalidated; existing compute processes on the selected GPU cause rejection. This is an idle check, not a new resource lock or guarantee against concurrent native dispatch. No live dataset mount, multi-file source import or arbitrary environment change.

A100 CUDA compatibility uses read-only PCI topology and NVIDIA driver metadata plus optional NVIDIA UVM tools character device, without exposing other GPU device nodes or a host filesystem root. Real CUDA acceptance is required.

### A100 CUDA environment diagnostic

For persistent CUDA initialization errors run the committed `tests/engineering/cuda_environment_probe.py` as a100_gpu with one explicitly idle GPU and background=true. The trusted runner runs a fixed host-side initialization probe (not caller code) and the committed isolated probe, recording both in the job log. It checks cuInit/visible device count, AppArmor label, Seccomp, own thread comm write, memfd and private shared-memory access. No model or training, no relaxation of isolation. A successful script exit is diagnostic transport success, not necessarily CUDA success; inspect both cuInit return codes.

### A100 multi-file Python execution

Use `runtime_profile=a100_repo_cpu` or `a100_repo_gpu` (compatibility diagnostic_id=a100_repo_script / a100_repo_gpu_script), background=true, exact branch/commit and committed tests/engineering entry script. The existing verified checkout packages only tracked Python source files in approved source directories, with path and SHA-256 checks, at most 1800 files / 12 MiB total. The remote copy is mounted read-only in the existing offline sandbox and PYTHONPATH includes /source and /source/src. Non-Python data/config, uncommitted files, .git, live project directories and weights are not transferred. No extra service or GPU lock. Existing standalone mode unchanged.

### Recorded evaluation episode notes

Read: `get_results(view="artifact", kind="evaluation", job_id="...", artifact="episode_notes")`.
Append: `control_job(kind="evaluation", job_id="...", operation="append", parameters={"episode_notes":[{"episode_index":1,"episode_key":"native:...","notes":"人工复核"}]}, preview=true)`.
Submit the same arguments with preview=false, preview_sha256 and unique request_id. Exact recorded key/index required; existing notes are preserved, identical append blocks are skipped, each result is read back. This branch does not append rollouts, change scores or start an evaluation. Never retry an unconfirmed write without reading the current notes first.

### Remote Git branch management

Use the existing engineering_action tool with action=receipt, storage_operation=git_branches, and script_args containing exactly one JSON object. Inventory: {"op":"list"}. The remote heads are live; merged_into_main=null means the required commit is absent locally, not that it is merged. Preview cleanup: {"op":"cleanup"} selects only branches proved ancestors of remote main. Explicit deletion: {"op":"delete","branches":["feature/example"]}. To include branches not proved merged, explicitly add "include_unmerged":true. Submit the identical request with preview=false, matching preview_sha256, and a unique request_id. Preview and execution protect main and the advertised remote default; changed tips invalidate the preview. Before any atomic leased remote deletion, a standalone private bare Git archive with verified commit refs and a manifest is kept under outputs/memory_vla_mcp/git-branch-archives. No working-tree checkout, local branch deletion, arbitrary remote, merge, or automatic deletion on a read call. Git archives contain Git objects, not a separate Git LFS payload backup. Keep archives until the user explicitly manages retention. Read back remote heads and inspect the receipt; never repeat an uncertain push blindly. After a verified merge, delete the temporary branch with the same preview/submit workflow rather than accumulating branches.

New branches require explicit user authorization and must follow `type/topic-YYYYMMDD` in lowercase ASCII with hyphenated words: `feature/`, `fix/`, `research/`, `evidence/`, `rollback/` or `release/`. The topic must describe one concrete purpose; do not use `feat`, `candidate`, `dot`, `ui`, dates alone, experiment numbers or personal names as the topic. Branch from current `main`, keep the branch short-lived, merge completed work back to `main`, then delete the branch through this workflow. Historical work must live in versioned `main` documentation or the controlled archive, not an accumulating branch.


### Evaluation media export

Use the existing `get_results(view="diagnostics", job_id=..., episode_key=..., section="media")`.
Select only an exact recorded terminal episode. Default field "metadata" returns
recording duration, resolution, FPS and frame count when available. For media bytes,
pass a plain query string as field (preferred for MCP clients that coerce JSON strings), or the existing JSON string format. Examples:

- `mode=clip&start_seconds=3&end_seconds=8&width=480&fps=12`
- `mode=frame&at_seconds=4.5&width=640&format=jpg`
- `mode=frame&frame_index=10&width=640&format=png`
- `mode=original`

Legacy JSON examples:

- `{"mode":"clip","start_seconds":3,"end_seconds":8,"width":480,"fps":12}`
- `{"mode":"frame","at_seconds":4.5,"width":640,"format":"jpg"}`
- `{"mode":"frame","frame_index":10,"width":640,"format":"png"}`
- `{"mode":"original"}`

Repeat the same selection with `offset=next_offset` until null; concatenate decoded
base64 pages, verify total_bytes and sha256. Offset is bytes, limit is KiB (page capped
at 24 KiB). Video clips are H.264 MP4, up to 30 seconds and 16 MiB; source files are
read-only. Requires ffmpeg/ffprobe. Time is **recording presentation time**, not
robot control steps; quick recordings may subsample control steps. No arbitrary
file path, active recording, or invented video mapping. Original mode is available
only for registered files within the export size limit.

### Exact episode contact evidence

Use `get_results(view="diagnostics",job_id=...,episode_key=...,section="contacts")` for per-episode contact coverage and the page catalog. Add `field="samples"` or `field="intervals"`, with `offset` and `limit` (1–200). Samples preserve exact controller ticks, robot/other link paths and external-pair lists; `[]` means a measured sample had no external contact, `null` means the sensor result is unknown. Unrecorded ticks are counted separately. Interval bounds identify observed sample ticks, not continuous contact or proven collision/obstruction. Self/ground contacts are excluded from this existing external-contact index. The sampled contact rate is divided by available contact samples only.


### Full public Task40: optional execution controls (#118 / #143)

For `make_microwave_popcorn` with a self-trained 23D GR00T policy, the following
JSON fields are supported by `preview_job` and the subsequent matching submission.
Specify the **same fields on the temporary inference service and evaluation**:

| JSON field | Workbench CLI option (infer/eval preview/start) | Default | Effect |
|---|---|---|---|
| `task40_gripper_open_confirm_ticks` | `--task40-gripper-open-confirm-ticks 2` (or 3) | 0 | Require 2 or 3 consecutive MODEL open commands before releasing a previously closed gripper. Applied independently to both grippers. |
| `task40_k16_ack` | `--task40-k16-ack` | false | Decode the 16-step plan once, advancing the per-connection cursor only after the evaluator acknowledges the post-safety action. |

Omit both (or specify 0/false) to keep the historical native path, including A/A.
Use either one alone or both. For example, add
`{"task40_gripper_open_confirm_ticks": 2, "task40_k16_ack": true}` to both ordinary
request objects. The evaluation requires `protocol:"b1k2026_websocket"`,
`model_role:"self_trained"`, `engineering_only:true`, and `use_existing_policy:true`.
Use the existing registered service, original task prompt and full public evaluation,
not `stage_selection`, `behavior_seed`, `action_mux` or a separate `execution_steps`.
Do not enable native diagnostics on these comparisons. Gripper-only keeps native
temporal ensembling: its one-step application acknowledgement is not K=1 replanning.

Preview, job, start receipt and evaluation archive identify the two effective
settings as `task40_controls` (inference: the fields in `serve_spec`).
A completed native worker writes `task40_control_receipts/<instance>_r<rollout>.json`
with applied and ACK counts and the SHA-256 of the per-step journal. Missing or
inconsistent evidence fails the worker rather than replaying an unconfirmed action.
Opt-in jobs are engineering-only, excluded from the research denominator, and cannot
be appended to a historical run. This is a transport/control contract, not a claim
of better task success.

### 手动评估展示归档（不改变原生作业）

- 列表：`get_experiments(view="display_archive", kind="evaluation", offset=0, limit=100)`。返回总数，按 offset 翻页；常规作业查询不排除归档记录。
- 预览：`control_job(kind="evaluation", operation="display_archive", parameters={"job_ids":["<明确登记的 ID>"],"reason":"历史实验"})`。不传 `preview` 相当于 `true`，不落盘；先检查 `changed/unchanged/skipped`。活跃、状态不确定或身份歧义的记录跳过。
- 提交：在完全相同的请求上显式加 `preview=false`、上一步的 `preview_sha256` 及新的唯一 `request_id`。已选记录或资格变化则拒绝写入并要求重新预览。结果不确定时先读取清单，不自动重发。
- 撤销：`operation="display_unarchive"`，`parameters={"job_ids":[...]}`，同样先预览再提交。仅从独立展示归档移除登记，不删除或移动实验结果、视频、权重，也不变更科研资格。

### Task40 full-task collision reports

`get_results(view="collision_report", job_id="<registered evaluation id>")` returns the batch summary, stage denominators, first-90-step and previous-stage exposure comparisons, and top pairs. External and self contact each expose separate brief/sustained counts and rates (task40-contact-spec-v2). Set `field="rows"|"stages"|"transitions"|"top_pairs"|"top_pairs_by_episodes"|"top_self_pairs"|"self_collision"|"unexpected_external"|"global_metrics"|"unclassified_external_objects"` with `offset` / `limit` for pages. A historical miss returns `pending`: retry the same read; no simulation is launched. `unknown` is not zero. `view="diagnostics", section="collision_report"` is an equivalent batch-only route.

The Workbench results panel loads only when expanded. Its API is `GET /api/task40-collisions?run=b1k2026/<id>`; repeat `run` for up to 32 distinct registered batches. Pooling sums underlying counts, not rates or truncated top lists, and waits for all reports. A single batch can request `rows=1`. The terminal worker publishes `diagnostics/task40_collision_report.json` alongside the ordered report. For explicit offline backfill on a *copy* of a historical job or experiment:

```sh
python -m workbench.artifacts.task40_collision_report /path/to/terminal-evaluation
python -m workbench.artifacts.task40_collision_report /path/to/experiment --experiment
```

The first positive sample after an empty/missing sample starts an event. The first 90 steps must all belong to the same stage; short stages are reported separately, not padded with the next stage. Cross-stage comparisons use the previous stage's samples only, require an observed handoff, and exclude unknown exposures / outcomes. Event counts are not contact forces, and descriptive completion rates are not causal effects.

#### Task40 client-only local whole-body avoidance (v1)

On a **new, local, engineering-only full Task40 evaluation**, use
`"task40_wb_avoidance": "v1"` in the evaluation preview/start request (or
`eval preview/start --task40-wb-avoidance v1`). Omit it or select `off` for
the original actions and original receipts. Do **not** put this field on an
inference request. For a K16 pair, keep the same ready endpoint, K16/gripper
settings, checkpoint and paired instance seeds in both arms; change only the
client field. Neither model weights nor the wire protocol changes.

The 30 Hz client reads the verified R1Pro URDF and this logical scene's world
link AABBs. Positive distances are outside the box; radii approximate the
robot, not its complete collision mesh. The current bag, robot, registered
floor and microwave door are excluded. The microwave casing remains active
for both cameras, elbows, torso and base. Only the distal hand sphere near
the casing (within 14 cm) is exempt when that hand holds the bag at the open
microwave or is within 12 cm of its native button marker. Fixed rigid bounds
are episode-local; moving links are refreshed before each 2 m local query.

The controller keeps the original action outside the activation band (6 cm
beyond a 2 cm clearance). Inside it, the solver targets the local clearance
deficit while penalizing both hands' translation and rotation. A candidate
must improve the nonlinear joint cost without worsening the worst clearance or
creating a new penetration of the safety margin. Grippers always pass through.
If the original command itself exceeds a feasible one-tick/URDF bound, its
mechanical fallback is tracked separately; accepted obstacle corrections are
limited to 0.45 rated ticks relative to the original command. This is not a
collision guarantee and does not certify that actions improve task outcomes.

Each worker writes one `task40_control_receipts/<instance>_r<rollout>.json`.
`intervened_ticks` counts activation checks inside the margin; `accepted_ticks`
counts accepted avoidance changes, `rate_limited_nominal_ticks` counts nominal
rate/limit fallback, and `obstacle_count` is the peak local box count. Timing
starts with live state/geometry reads, excluding one-time episode setup. K16
journals distinguish the unchanged server command (`a_final`) from the actual
post-controller command (`a_applied`); the cursor advances only after native
application. Terminal `evaluation.json:wb_avoidance_episodes` binds each selected
episode to its counters and receipt SHA; missing evidence is unknown, not zero.
