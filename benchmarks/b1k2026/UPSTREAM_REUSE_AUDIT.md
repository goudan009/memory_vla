# B1K-2026 upstream reuse audit (initial pass)

Audited 2026-12-12 against project main 0cfe29733d84bb7fde3c36aa362995649a0f5672.
This is a source audit, not a passed runtime migration. No existing outputs,
checkpoints or dirty working-tree files are to be removed as part of it.

## Authoritative upstream

- [Official evaluation contract](https://github.com/StanfordVL/BEHAVIOR-1K/blob/main/docs/challenge/evaluation.md)
- [Official datasets](https://github.com/StanfordVL/BEHAVIOR-1K/blob/main/docs/challenge/dataset.md)
- [Official baselines](https://behavior.stanford.edu/challenge/baselines.html)
- [Official data playback API](https://github.com/StanfordVL/BEHAVIOR-1K/blob/main/docs/tutorials/demo_collection.md)

Official documentation currently recommends v3.9.3. Existing workbench
pins BEHAVIOR revision a8247a8cc1633fe1ca0cc66aa07243d46c64f155 and
stage_scene labels it 3.9.3-post2. Verify tag/commit and actual installed
package before changing anything. Never silently change a historical protocol.

## Source findings and migration order

| Capability | Existing project source inspected | Finding / action |
|---|---|---|
| Full task evaluation and parallel environments | evaluation/evaluator.py, evaluation/runner.py, evaluation/workbench.py | Already delegates to omnigibson.eval.eval and BatchedEvaluator. Keep process supervision. Audit custom per-environment scheduling versus official --num-envs and --policy-endpoints; do not delete diagnostic-stage support. |
| Native transport and action chunks | evaluation/evaluator.py, evaluation/runner.py | Official WebsocketPolicy and optional --replay-action-chunk-size exist. Audit actual policy server return contract, reset and replanning boundary first. Do not replace temporal ensembling with open-loop replay. |
| Video output | evaluation/evaluator.py | Official --video-fps exists. Local wrapper additionally decimates writes and publishes preview; verify frame cadence and time semantics before eliminating redundant settings. Preview is not redundant. |
| Goal score and efficiency | evaluation/progress.py, evaluation/evaluator.py | Official Q/efficiency remains authoritative for official runs. Local ever-satisfied progress and stage success are different diagnostic quantities; label separately, not substitutes. Check local timeout override versus pinned default before removing. |
| Dataset view/statistics | data/manifest.py | Calls upstream modality config and stats. Local materialized split preserves train/validation separation; retain manifest/provenance until official dataset loader can provide an equivalent filtered split and stats without leakage. |
| Raw demonstration playback | simulation/official_replay.py, simulation/behavior_acceptance.py | Both use HDF5PlaybackWrapper and official replay helpers. Consolidate duplicated initialization only after comparing callback/frame semantics. Native action replay vs recorded-state playback are not equivalent. |
| Native scene and controller reconstruction | simulation/stage_scene.py | Calls official Environment and DefaultWrapper; additional identity/asset/state validation supports custom stage starts. No official evidence yet of equivalent arbitrary-stage restoration/certification. Retain. |
| Object states and grasp | evaluation/task40_predicates.py, simulation/semantic_trace.py, simulation/behavior_capture.py | Already use OmniGibson object states, candidate-specific is_grasping, contact API and native poses. Consolidate duplicate state extraction, keep unknown states unknown. Task-specific stage criteria are not identical to official full-task goal score. |
| Grasp reference geometry | diagnostics/grasp_reference.py, evaluation/behavior_diagnostics.py | Research-only object-relative distributions, not known upstream feature. Keep measured frame identity, train-only fit, validation coverage; existing trace gaps prevent full historic analysis. No guessed TCP or fabricated reference. |
| Robot FK | model training and offline diagnostic paths (not fully audited) | Native end-effector observation for diagnostics where frame/units verified; differentiable FK for action loss is not replaced by simulator readback. Validate reference frames before removing any offline FK. |
| Camera geometry and skills | local data diagnostics paths have uncommitted edits | Prefer official metadata, camera poses, intrinsics and skill annotations. Audit after local edits preserved; never delete based on filenames. |

## Acceptance gate before deletion

1. Identify exact upstream API at the pinned revision and all project callers,
   including launchers, tests, and workbench front end.
2. Record input/output shape, units, coordinate frame, seed, control frequency,
   reset/action-chunk semantics and error handling.
3. Replace the duplicate with a thin upstream adapter in a separate change.
4. Run unit/contract tests, then same-instance native smoke tests; distinguish
   official full-task evaluation from research stage protocol.
5. Retain diagnostic-only simulator truth outside the policy observation path.
6. Remove only proven unreachable duplicate code after caller migration and
   passing acceptance. Preserve experiment records, raw data and checkpoints.
7. Record exact commits and results. Missing evidence blocks deletion, not
   independent read-only analysis.

## First implementation target

Offline demo geometry: reuse official annotations and dataset mapping;
use native pose and object-state APIs via existing replay where needed.
Cache provenance, frame convention and coverage. Prefer already recorded
observations over repeated simulation only where their frame is equivalent.
Do not expose simulator-only fields to challenge-track policy at evaluation.

No whole-file removal is justified by this initial source audit alone.


## Migration record — 2026-12-12

- PR #5, merge `919b1bbefbd814671051e017f6a4d67c4f4a7a4f`: split materialization copies the verified challenge fork's `examples/b1k/r1pro.json` bytes instead of synthesizing metadata. Local dimensions remain contract assertions. Native statistics and split isolation unchanged. Direct MCP receipt `official-reuse-direct-mcp-20261212`: 15/15 passed. No existing dataset regenerated.
- PR #6, merge `5677a6c3ceded3d917f7750f6a724c8042129a3c`: shared native HDF5 playback initialization for official replay and expert readback. Preserve RGB/224px and contact-only modes, existing camera settings, render iteration counts, raw episode selection and callbacks. Direct MCP receipt `official-playback-focused-20261212`: 10/10 passed. Expanded test set: 13 passed, 2 failed because the CPU sandbox lacks torch; same two tests fail on the previous main (12 passed, 2 failed). These are mock/contract tests, not actual simulator equivalence.
- Both merge commits were synchronized through MCP. Existing datasets, saved snapshots and historical evaluation protocols were not rewritten. No real simulation acceptance has been run for these two migrations.
- Next: audit native WebsocketPolicy and replay-action-chunk contract against the pinned server, official video and timeout settings, and native batched execution. Local uncommitted ACT changes in evaluation/runner.py and evaluation/workbench.py must be reconciled before editing those files. Do not change the current 1.5 timeout multiplier, video cadence, action semantics or evaluation population as a side effect of refactoring.
