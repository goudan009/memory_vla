# Train005 framework acceptance — paused before training

2026-11-30 · Codex /root · 4090 Workbench8765 / A100 CPU audit · plan-v036.

Status: **WAITING_USER_AUTHORIZATION**. Latest user instruction supersedes v035 automatic launch. No GPU engineering, formal training, GPU validation or queue submission was performed. Train005 has no job ID, metrics or checkpoint; Train001 has no additive phase job.

Sampling uses a project adapter with upstream fixed at `ace36d935b376fbf25cd56371e23877b95407c40`. `ObservationStrideDataset` reduces valid logical anchors before native episode shuffle, subsequence splitting and shard balancing, then maps them to raw-frame positions. Phase0; contiguous action deltas0..15. Stride1 episode arrays and shard capacities exactly match native output. No external GR00T source, data, statistics or held-out sampling protocol changed. Spawn CPU prefetch remains; non-default sampling identity is bound to cursor state, while historical stride1 cursor-v1 stays compatible.

Actual180-episode evidence: `cpu-sampling-audit.json`, including dataset/source hashes, original episode IDs8000..8179, per-episode counts, every shard capacity and two-rank schedule. Raw frames583195; valid stride1 anchors580495.

| Stride | Effective anchors | Shards | 384000 decisions / anchors |
| --- | ---: | ---: | ---: |
| 1 | 580495 | 567 | 0.661504 |
| 2 | 290289 | 284 | 1.322820 |
| 4 | 145191 | 142 | 2.644792 |
| 8 | 72645 | 71 | 5.285980 |

Stride8 shard capacity1004–1039, mean1023.169, std11.067. First full cycle unique coverage100%; cross-rank same-cycle duplicate shards and consumed anchors0. Within6000steps all72645 anchors are covered:51870 appear5times,20775 appear6times. Each rank consumes192000decisions and187complete shards. Cross-cycle repetition is expected. No verified time-aligned door/grasp/place/close/button labels: stage coverage is unrecorded. This audits pinned native sharding/schedules and simulates consumed cursors; it does not measure GPU throughput or real DDP resume.

Strict resume keeps the original budget and model/optimizer/scheduler/RNG/cursor. Separate `mode=additional` requires a completed parent, its exact full checkpoint, explicit new steps/LR/scheduler/warmup. It retains model and Adam state, resets only scheduler/LR at the parent boundary, then strictly resumes its own phase state. Output `train001/continuations/append001` has a qualified Workbench job ID, unchanged canonical training run ID, cumulative checkpoint steps and parent hashes. Referenced parent output/checkpoint is protected. Original recipe/results remain. This iteration supports one additive phase per parent and immediate capacity, without additive queueing; an existing phase is inspected/resumed rather than duplicated.

`../workflow/train001-continuation-reservation.json` reserves6000+9000→15000, stride1/Batch64; LR/scheduler/warmup are null; launch unauthorized. `../workflow/train005-prepared-recipe.json` records Train001's actual scientific recipe plus stride8, without a claimed hardware winner. Both are configuration records, not dispatch requests.

Shared Workbench form/detail exposes stride(default1), anchor counts, cumulative decisions, sample-equivalent epochs and microbatch/accumulation. Actual shard-traversal Epoch remains separate. Missing historical values remain null. Editable fields survive refresh; scope drafts/confirmations stay isolated. New fields participate in source/config identity. Existing automatic archive collects sampling summaries, additive lineage, terminal phases and their evaluations; no extra service/timer was added.

Validation:105 focused Python cases (104-case suite plus new parent-reference protection case),26 Node adapter cases, isolated Firefox N1.7 preview/resume/additive-submit tests, and shared three-benchmark/five-viewport tests passed. All browser write APIs mocked. Compilation, JavaScript syntax and diff checks passed. Additional regression selection:25passed/7skipped and3failures in old engineering-cleanup fixtures; the same3failures reproduce with unmodified HEAD code (missing fixture job.json and older cleanup protocol). Seven native-chain cases require unavailable local upstream/environment support. Real CPU AdamW tests verify retained moments, scheduler choices and exact mid-phase resume; GR00T GPU numerics remain untested.

Code deployed through existing training sync, autosync disabled. After checking no active Workbench training/evaluation jobs, only8765 HTTP was reloaded with `KillMode=process`; independent device processes retained. Live digest `5f730b5c19180437505011b9b2d93b95de8010407786578e48c0c7771be65dcc` (127files) includes final training code. Live options advertise stride/additive scheduling. Live Train001 detail offers checkpoint6000/default9000 with null LR/scheduler. Read-only Firefox verified defaults, editable hardware, additive entry and1440/390layouts; no preview or submission invoked.

| Candidate | GPUs | Microbatch | Accumulation | Effective batch | VRAM / throughput |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 2 | 8 | 4 | 64 | Not measured in this task |
| B | 2 | 16 | 2 | 64 | Not executed; first future candidate |
| C | 2 | 32 | 1 | 64 | Not executed; conditional on B evidence |

Pending authorization: measured shard-transition performance, optional checkpointing-off numerics/memory, actual two-rank pause/resume, final hardware choice, Train005 preview/start, checkpoints2000/4000/6000, fixed validation and native closed-loop videos/success/Q. No training success or stability claim follows from framework acceptance.

Final publication: implementation commit `bb3a3af`, merged remote main as `73eeef6` and pushed through the existing archive publisher. Shared three-benchmark/five-viewport browser checks passed again after merging peer UI changes; all writes mocked. Final Workbench sync at2026-11-30T16:13:28 returned digest `11e5e03ad862090d92c72fa697f5ab62561efbb3a2629e11a89b64ed9ce5e0dd`,127files,autosync disabled. The earlier digest above identifies the initial code acceptance deployment. No training dispatch occurred.
