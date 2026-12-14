# V0.2 FK pilot execution

## identity / route / inference — passed, 2026-12-08 22:05 CST

- Request: `20261208-v02-fk-closedloop-eval-2152`; existing Agent session `01a23928-9bf7-75d0-9cbf-485ebfccc74c` (`/root`). Category 科研; topic `rg-v02-whole-body-fk`, scheme `rg-v02-train009-fk-pilot`; current plan `workflow/plan-v002.json`.
- Training `b1k2026__v0__v02__train001` has completed 2000 optimizer updates. Final checkpoint `train001/step002000/checkpoint` is fully published, parameter-update verified, SHA256 `5442efc9c1943576ae58c74168ddf5c5b5caeeb3ad1bd7e230230a08a55e997f`. Parent Train009 original step020000 SHA256 `2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8`; fresh optimizer, constant LR1e-5, FK lambda1.714586107630376, effective batch64. No new training.
- Actual inference preview initially failed HTTP400 `'V_0_2'`: published identity supported V0.2 but existing evaluator version-path mappings only supported v00/v01. Added v02 to existing mappings/options/artifact access and canonical evaluation bookkeeping, preserving shared diagnostic edits. No network/training implementation change. Relevant 23 CPU tests passed twice. Management-only 8765 restart with KillMode=process and no active Workbench evaluation; existing remote GPU2 inference retained.
- Official inference/start now ready: A100 GPU3, `172.28.62.17:5586`, PID371830, start_ticks1507805261, exact final SHA above. Frozen adapter snapshot `aa0fc87c08dd7721e9c992f941cbc8b9ed2ea17454abd412ba018cab4e23b2c5`; full receipt `workflow/eval-2152-inference-receipt.json`.
- Checked no existing same-final-weight evaluation before launch. Matched parent grasp-stage job `b0ded3c75cd8`, `v00/train009/step020000/eval/task040/eval003`, 0 successes/10 valid. Formal diagnostic-stage-v1, not FUR/full-task score: exact native8180/frame1377–1840 state, task language, seed42–51, hold3,926 physical-step budget,16 valid action steps, TE/RTC-off. One4090 GPU0 with two environments ×5 episodes,10 total. Workbench preview passed, engineering_smoke=false, research_denominator_eligible=true; same-request start pending confirmation. Requests/preview archived under workflow/eval-2152-*.json. No VLM or changes to others' jobs.

## evaluate — RUNNING, 2026-12-08 22:07 CST

- Formal 8765 start accepted at22:04:33, job `d8829542a518`, total10 units,4090 GPU0. Real supervisor PID4128772, environment PIDs4128773/4128774; output `train001/step002000/eval/task040/eval001`. Child evaluator logs confirm native4090 CUDA/OmniGibson initialization. First physical step and completed units remain pending at this observation; submission is not a result.
- Actual startup receipt `workflow/eval-2152-start-receipt.json`; immutable `job.json`, `evaluation.json`, `runner.json` and child runner/spec records remain in output. New CPU regression verifies V0.2 discovery and rejects a conflicting V0.1 identity (1 passed), in addition to23 existing tests.
- Research graph revision86 saved/re-read: existing topic/scheme now say2000-step training complete and this exact10-unit evaluation running. Original training linkage preserved. No new session/branch/Git synchronization, no VLM or new training.

## evaluate — first physical execution accepted, 2026-12-08 22:13:31 CST

- Both env01/seed42 and env02/seed43 passed native scene roundtrip and stability receipts and executed real model actions. First physical control_tick=1 in both; observed latest ticks71/60, nonempty23-dimensional actions, post-step physical states and grasp kinematics. No zero-step or restore-only success claim.
- Full first-step/restore/identity evidence `workflow/eval-2152-first-physical-step.json`. Parent unit definitions, certified bundle/state, language, seeds, budgets, hold condition and TE/RTC-off match exactly;16 valid action steps both. Execution source hashes retained and4 changed adapter/recording files explicitly listed in `workflow/eval-2152-protocol-comparison.json`; core physical backend and success predicates hashes match. This is an exploratory comparison with existing parent baseline, no no-FK2000-step continuation control.
- Real parent traces independently re-read:9260 actual steps,0/10 held episodes,0 unknown-grasp steps. Parent traces lack EEF distance samples, so matched min-distance delta cannot be fabricated. Current observer measures EEF to bag object origin, not a certified grasp/contact target. Direct touch/contact-force records are unavailable in this trace contract; held status is recorded separately.

## evaluate — 4/10 valid complete, 2026-12-08 22:27:51 CST

- Same job `d8829542a518` remains running. Seeds42–45 completed valid,0 successes/4 valid,0 invalid; each926 physical steps, `stage_timeout`. Seeds46/47 have begun native restore; no additional job submitted.
- First pair minimum right-EEF-to-bag-origin distances: seed42=23.8235cm at tick210, seed43=22.1603cm at tick244; no held steps. These are object-origin distances, not grasp contact errors. Final all10 summary pending.

## evaluate — 6/10 valid complete, 2026-12-08 22:36:59 CST

- Job `d8829542a518` continues,0/6 successes,0 invalid; seeds42–47 each926 steps andstage_timeout. Seeds48/49 restoring; seeds50/51 remain planned. No budget/configuration change or new jobs. First4 completed videos already verified readable through existingartifact API (206 Range).

## evaluate — 8/10 valid complete, 2026-12-08 22:46:22 CST

- Same job remains running,0/8 successes,0 invalid; seeds42–49 each926 steps andstage_timeout. Last planned pair seeds50/51 restoring. Full10-unit metrics, videos, action digest and service release remain pending.

## evaluate / archive — DONE, 2026-12-08 22:59 CST

- Job `d8829542a518` complete/returncode0,10/10 valid,0 success,0 invalid attempts, remaining0. All seeds42–51 each926 actual physical steps, total9260. All failures stage_timeout; held_steps0, unknown_grasp_steps0, final bag remains on_bar. Matched parent0/10: no observed grasp success improvement. Wilson95% interval0–27.75%; full-task success not evaluated.
- RightEEF-to-bag-origin per-episode minima20.0381–43.1710cm, mean26.1607cm. Full per-seed distances/ticks/base-frame offsets/events/trace/video paths in `workflow/eval-2152-physical-results.json`; direct contact not recorded. Parent has noEEF distance, so no fabricated distance delta.
- Existing CPU action-digest module exit0,10/10 traces analyzed,9260steps,180 unit-joint rows,missing0; output `train001/step002000/eval/task040/eval001/diagnostics/review_digest.json`. Right6 maximum submitted overshoot0.285711rad (parent0.267654);3750/9260overshoot steps(parent1273), raw residualMAE0.010622(parent0.007408), clip-referenceMAE0.000205(parent0.000158). Right4 measured second-difference P95 median0.020831rad(parent0.019193); descriptive, no jitter diagnosis.
- All10 videos ffprobe/readability passed:H264672×448,926frames each,artifactRange206; manual content reviews0,VLM0. Full objective report `evaluation-report.md`; actual terminalAPI receipt `workflow/eval-2152-final-job.json` and video receipt `workflow/eval-2152-video-acceptance.json`. No no-FK continuation control; no isolated causalFK claim.
- Official inference/stop only PID371830/start_ticks1507805261/5586/exact checkpoint; jobs re-readstopped. Final workbench GPU3memory36MiB and4090GPU0memory1042MiB. Other trainingGPU0/1 untouched. Duration3058.91s (~11.77valid episodes/h), noOOM; recorded memory below occupancy targets because fixedtwo-env budget, no extra work to fill memory.
- Research graph saved/re-readrevision88, existingtopic/scheme“已有结果”; parenttraininglink preserved. This task complete, user manual video review pending. No extra experiments, sessions,branches,commits,force-sync or device restarts.

## source — passed, 2026-12-08

- User request: 20261208-v02-actual-launch-41c3f57.
- Cloud source commit: 41c3f5788717b058d94e01b292bcce38adea5a65. Exact 15-file deployment, no Git HEAD/index changes or full-repository synchronization.
- Reused 7/7 CPU tests and real Train009 decoder / 48-configuration NumPy FK parity from fa13650 verification.
- New pinned overlay render/materialize/hash validation passed. Executed the actual extracted dataset, processor, collator, model prepare_input and action-head forward methods on CPU. Raw61 survives state dropout as FP32; episode mask remains bool; neither enters backbone; FK hook runs only in training. Heavy visual/model components were stubbed for this interface test, no model weights or GPU loaded.
- GPU3 available; GPU0/1 belong to another user and remain untouched. A100 nvme3 free 119.35 GiB; three parent-sized full checkpoints estimate 71.37 GiB, with additional space retained for publication/model/log/cache overhead.
- Actual A100 geometry reference exists and is hash-verified: outputs/artifact-93a57250ac2dff277e971e07/geometry-manifest.json, SHA256 d5e06dfcf29bfb7c0adf7ef966710375354b3ac9c62ef320b13ca33610b72f5e.
- Detailed temporary evidence: /tmp/mvla-v02-launch-41c3f57-wZZwGb/verify_overlay.py.

## train — blocked before submission

- Existing HTTP Agent binding in workbench/api/server.py:702 accepts only v00/v01; line706 resolves only v00/v01 plan directories. The cloud deployment file set did not include this file.
- Do not remove initiator=agent, change identity, bypass binding, or start CUDA directly. Await cloud-authored HTTP binding update; preserve the deployed source and completed validation.
- No V0.2 training process started, no new baseline or evaluation submitted.
- Formal request passed the cloud `validate_recipe` function. Actual HTTP preview at 2026-12-08T18:33:45.841765+08:00 returned HTTP 400: `Agent 新训练必须绑定规范 run_id 和 agent_plan（version、node）`. No start attempt followed.
- Proposed workbench identity: `b1k2026__v0__v02__train001` (not submitted/reserved). GPU3-only request retained at `/tmp/mvla-v02-launch-41c3f57-wZZwGb/formal-request.json`.
- Deployment, file SHA256, snapshot and error evidence: `workflow/launch-41c3f57-receipt.json`. All 15 deployed files match the isolated exact cloud version; 24 unrelated dirty files remain byte-identical.

## train — HTTP fix deployed, formal start accepted

- User request: 20261208-v02-http-fix-launch-06e2d16. Exact cloud HTTP file 06e2d16f43224c0bf64bb0b59a20f60a2576473d deployed under the shared lock after verifying the original file matched 41c3f57. No additional source edits.
- Management-only 8765 reload, PID 3871927; no active workbench jobs at reload, KillMode=process. No 8767 reload or other task control.
- Reused validated source snapshot, formal request and prior acceptance; no repeated CPU/parity/overlay tests. Preview HTTP 200; same request start HTTP 202, actual worker PID 4139830, run b1k2026__v0__v02__train001, GPU3 only, 2000 steps and saves 500/1000/2000.
- Submitted/starting is not yet actual first-step acceptance. Runtime evidence to follow in workflow/launch-06e2d16-receipt.json.

## train — running, first-step acceptance passed

- At 2026-12-08T18:55:15+08:00, actual A100 worker PID 4139830 is running at step32. Observed optimizer steps increased 8 → 16 → 24 → 32; 8765 detail independently confirmed running/worker_alive at step24. Existing queue supervisor remains active.
- Real step1 and subsequent recorded steps use LR 1e-5. Step1 observed seven trainable-module samples with finite nonzero gradients and parameter deltas approximately 1e-5. Later updates remain finite and nonzero. No model architecture, inference, data or algorithm edits were made locally.
- First actual microbatch: FM 0.010444097220897675, raw FK 0.000052871895604766905, weighted FK 0.00009065341768801688, total 0.010534750297665596. Calibration fixed lambda 1.714586107630376; FM/FK output gradient norms 0.00376700796186924 / 0.00016477772442158312; weighted ratio exactly 0.075. 64 valid prefix positions in this microbatch.
- GPU3 only, UUID GPU-1bf501ca-0d49-a508-ea75-17e5c5a35e82; observed GPU memory 36283 MiB. GPU0/1 and other jobs untouched. Latest measured compute windows roughly 2.5–2.7 seconds/step, 24–25 decisions/s; extrapolated remaining compute around85 minutes, excluding checkpoint save and data stalls. This is a provisional startup estimate, not a completion claim.
- Fixed budget remains2000 new optimizer steps, saves500/1000/2000, no baseline or evaluation. Canonical output on A100: /nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001; checkpoint targets step000500/checkpoint, step001000/checkpoint, step002000/checkpoint (not yet created at this acceptance).
- Category: 科研. Topic rg-v02-whole-body-fk / 全身运动学辅助监督; scheme rg-v02-train009-fk-pilot / 原20k权重FK短续训. Actual train linkage saved and re-read through /api/research-graph revision81. Purpose: evaluate the already-approved FK objective, not a new engineering run.
- Permanent request and launch/runtime/first-step receipts saved under workflow/. Only cloud HTTP fix deployed this turn; no additional mechanical adaptation was needed. No commit/push or full Git synchronization performed.

## train004 — running, GPU1 first-step acceptance passed, 2026-12-10 20:06 CST

- User request `20261210-v02-train004-gpu1-q-fk-b16`; current plan `workflow/plan-v005.json`, node `train`. WorkBench preview and start accepted formal job `b1k2026__v0__v02__train004` with Agent binding v005. The already-published entrance locks single-card microbatch to 8; 16x4 required a source/commit/deploy change unavailable in this read-only Git workspace, so the authorized legal fallback was used: 1x8x8=64.
- Real worker PID `3724247`, GPU1 UUID `GPU-a9b38e95-c9d0-2d81-d4cc-793682058936`, `CUDA_VISIBLE_DEVICES=1`; GPU0 Train011 and GPU2 DYD remained untouched. Actual status advanced to running and step16 with finite nonzero parameter deltas in all sampled trainable modules.
- Recipe is official generic N1.7 step0 SHA `6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d`, fresh optimizer, `relative_quantile_v1`, same Task40 180/20 manifest SHA `2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786`, geometry SHA `d5e06dfcf29bfb7c0adf7ef966710375354b3ac9c62ef320b13ca33610b72f5e`, seed42, LR1e-4 cosine, warmup5%, FK target ratio15%. `max_steps=20000` is the scheduler horizon; actual execution uses `stop_after_steps=5000`, with checkpoint steps 2000/5000.
- FK calibration completed over 8 initial microbatches: fixed weight `30.324049588581712`, FM/FK output-gradient norms `0.11638621240854263` / `0.0005757124163210392`, and effective quantile bounds SHA `1c4cfd2d46960b6772c23fb4e94b73769b326290458a0a6c14e74777ef7904fb`. The runtime processor verification passed before training; recent FK loss is finite.
- Recent step median is `2.759715 s`; GPU peak allocated `36,937,123,840` bytes (34.40 GiB), peak reserved `37,453,037,568` bytes (34.88 GiB). At step16 the provisional remaining ETA to stop5000 is about `13,754 s` (3.82 h), excluding checkpoint publication overhead.
