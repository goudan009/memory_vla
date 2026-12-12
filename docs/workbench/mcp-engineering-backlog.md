# MemoryVLA MCP engineering execution backlog

Updated 2026-12-12. Scope: MemoryVLA only; keep existing native training/inference/evaluation paths. Cloud assistant authors code and tests; MCP runs; local agent is exceptional fallback. No unrestricted shell, host filesystem or credentials.

| ID | Priority | Capability | Status / acceptance |
|---|---|---|---|
| MCP-E01 | P0 | CPU exact-commit tests and arbitrary committed diagnostic scripts | VERIFIED fd3423ac: 16/16 tests, smoke JSON sum=10, receipt persisted |
| MCP-E02 | P0 | Bounded timeout, durable logs, history, scoped cancel | Regression VERIFIED c62545c: 19/19 tests, 15.726s, request eng-history-regress-20261212-01. Live history and full log verified at 1706b8a: 35 receipts, script sum=21, 15.682s. Cancellation requires independent worker for reliable concurrent access |
| MCP-E03 | P0 | Independent durable job execution | VERIFIED 55f68c4: 20/20 regression; real background submit/status/pass (15.625s, sum=36) and scoped cancel (13.996s), request eng-background-live-20261212-01 and eng-background-cancel-20261212-01. Reconnect/restart recovery during a live job still needs a separate acceptance. |
| MCP-E04 | P0 | GPU tests on local 4090 and remote A100 | OPEN: registered runtime, exact snapshot, reservation shared with native scheduler, no interference with running jobs, CUDA forward/backward smoke and busy-GPU rejection |
| MCP-E05 | P0 | Registered dataset/checkpoint access | Partial implementation: local registered task40_native split read-only sandbox mount bound to manifest SHA; real smoke pending. Checkpoint/remote data, HDF5/NPZ and normalization roundtrip remain open. |
| MCP-E06 | P1 | Image/video artifact retrieval | OPEN: bounded registered output, PNG/JPEG metadata/keyframes, explicit binary transport and actual model-visible image verification |
| MCP-E07 | P1 | Workbench engineering job integration | OPEN: existing engineering panel displays status, version, runtime, resource usage, logs, results, cancellation; avoid duplicate pages and concurrent UI edits |
| MCP-E08 | P1 | Storage retention and cleanup | OPEN: quota/retention preview, safe cleanup only registered terminal outputs, no automatic deletion of research evidence |
| MCP-E09 | P1 | Official code/data/rollout consistency audit | OPEN: pinned upstream refs, preprocessing/action-chunk/control audit, report with exact file/line and evidence |

Acceptance rules: distinguish interface exposure, mock regression, real local execution and real GPU/model execution. Record commit, request ID, elapsed time and result. Keep the live checkout and unrelated dirty files untouched. Stop only owned test processes, do not cancel training. Use registered read-only data and explicitly authorized GPU resources.

Connector compatibility: existing sessions may cache the action enum. Use action=receipt with receipt_view=history/log/cancel_test and the corresponding pagination or request ID; cancellation requires preview=false. Preserve old receipts and old test defaults.

Known runtime blocker: registered b1k_cpu pytest bootstrap failed on Python 3.11 legacy py/apipkg (__spec__) in receipt 20261212-registered-torch-live-v3. Generic service CPU tests pass; real Torch/runtime-specific tests require a compatible registered harness.
