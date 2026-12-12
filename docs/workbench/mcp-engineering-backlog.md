# MemoryVLA MCP engineering execution backlog

Updated 2026-12-12. Scope: MemoryVLA only; keep existing native training/inference/evaluation paths. Cloud assistant authors code and tests; MCP runs; local agent is exceptional fallback. No unrestricted shell, host filesystem or credentials.

| ID | Priority | Capability | Status / acceptance |
|---|---|---|---|
| MCP-E01 | P0 | CPU exact-commit tests and arbitrary committed diagnostic scripts | VERIFIED fd3423ac: 16/16 tests, smoke JSON sum=10, receipt persisted |
| MCP-E02 | P0 | Bounded timeout, durable logs, history, scoped cancel | Regression VERIFIED c62545c: 19/19 tests, 15.726s, request eng-history-regress-20261212-01. Live history and full log verified at 1706b8a: 35 receipts, script sum=21, 15.682s. Independent worker cancel verified in MCP-E03 |
| MCP-E03 | P0 | Independent durable job execution | VERIFIED 55f68c4: 20/20 regression; real background submit/status/pass (15.625s, sum=36) and scoped cancel (13.996s), request eng-background-live-20261212-01 and eng-background-cancel-20261212-01. Reconnect/restart recovery during a live job still needs a separate acceptance. |
| MCP-E04 | P0 | GPU tests on local 4090 and remote A100 | OPEN: registered runtime, exact snapshot, reservation shared with native scheduler, no interference with running jobs, CUDA forward/backward smoke and busy-GPU rejection |
| MCP-E05 | P0 | Registered dataset/checkpoint access | PARTIAL VERIFIED 2eb80f8: 21/21 regression, real validation split manifest and 28,042,025-byte Parquet SHA-256 verified; 20 validation episodes, 16.012s, receipt eng-data-live-20261212-01. pyarrow unavailable in current b1k_cpu runtime: column decoding NOT verified. Register compatible native GR00T Python environment; verify action/state shape and normalization, then checkpoint/remote data and HDF5/NPZ. |
| MCP-E06 | P1 | Image/video artifact retrieval | OPEN: bounded registered output, PNG/JPEG metadata/keyframes, explicit binary transport and actual model-visible image verification |
| MCP-E07 | P1 | Workbench engineering job integration | OPEN: existing engineering panel displays status, version, runtime, resource usage, logs, results, cancellation; avoid duplicate pages and concurrent UI edits |
| MCP-E08 | P1 | Storage retention and cleanup | OPEN: quota/retention preview, safe cleanup only registered terminal outputs, no automatic deletion of research evidence |
| MCP-E09 | P1 | Official code/data/rollout consistency audit | OPEN: pinned upstream refs, preprocessing/action-chunk/control audit, report with exact file/line and evidence |

Acceptance rules: distinguish interface exposure, mock regression, real local execution and real GPU/model execution. Record commit, request ID, elapsed time and result. Keep the live checkout and unrelated dirty files untouched. Stop only owned test processes, do not cancel training. Use registered read-only data and explicitly authorized GPU resources.

Connector compatibility: existing sessions may cache the action enum. Use action=receipt with receipt_view=history/log/cancel_test and the corresponding pagination or request ID; cancellation requires preview=false. Preserve old receipts and old test defaults.

Known runtime blocker: registered b1k_cpu pytest bootstrap failed on Python 3.11 legacy py/apipkg (__spec__) in receipt 20261212-registered-torch-live-v3. Generic service CPU tests pass; real Torch/runtime-specific tests require a compatible registered harness.

Latest deployment: 2eb80f8f1531596cd08009c6f211f91acf16fd89 loaded by MCP; 8765/8767 available; 19 unrelated local changes preserved and zero Git conflicts. Engineering jobs in this revision used no local Agent, no training GPU. Next critical order: native runtime and data decode, GPU reservation and real CPU/GPU diagnostics, workbench display and binary artifacts. Do not declare untested capabilities complete.

User decision 2026-12-12: local Agent and cloud must reuse the same generic execution interface; no independently invented task launchers. Existing native training/inference/evaluation submission ownership stays with cloud. MCP-E07 implementation: shared engineering-status section and UI plus fixed local CLI for same MCP. Live Agent access and UI acceptance pending; no permission expansion.

Native runtime: gr00t_cpu profile uses only the existing pinned local GR00T venv interpreter and libraries, CPU/offline, no arbitrary mounts. Real data decoding acceptance required before marking it complete.

Acceptance 2026-12-12: shared Workbench engineering metadata and local fixed MCP CLI regression 34/34 (54af671c; eng-shared-ui-regress-20261212-01). Workbench restart maintenance receipt completed; 4 protected A100 inference identities retained. Agent rules now mandate common execution. Existing MCP service management Agent was dispatched read-only CLI/UI acceptance (eng-local-client-acceptance-20261212-02); no final response received yet, do not mark Agent network/browser acceptance passed. GR00T registered CPU script runtime: 35/35 regression (bd174b8), real Task40 validation Parquet decode passed, 64,360 rows, 8 sampled, state_dim=61, action_dim=23, 16.14 seconds, eng-gr00t-data-live-20261212-01. No new dependency installation. GPU reservation/remote execution, checkpoints, binary artifacts and UI detail/log controls remain open; browser exposes metadata only. Existing native training/inference/evaluation ownership unchanged.

MCP-E06 increment: bounded PNG artifacts (32 KiB, max 1024x1024) returned as base64 plus digest and dimensions through existing receipt. CPU Torch/autograd and PNG real probe pending. Added bounded sleep to existing smoke for separate MCP restart recovery acceptance. Full video and large binary artifacts remain open.

MCP-E03 completed live restart recovery: eng-restart-survival-20261212-01 survived MCP PID replacement (2021153 -> 2023980), same unit, correct sum=55, 60.274s. MCP-E06 small PNG transport and actual visual decode verified (199eaed, 36/36 regressions); native Torch 2.7.1+cu128 CPU gradient [2,4,6], loss 14, CUDA hidden, eng-torch-image-live-20261212-01, 17.332s. Larger images/video remain open. MCP-E05 adds canonical checkpoint recorded identity/config metadata read via existing resource browser; no tensor rehash or raw contents, real acceptance pending. Local CLI command checkpoint shares that MCP API.
