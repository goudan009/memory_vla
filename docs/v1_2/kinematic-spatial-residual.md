# V0.1 revised candidate: kinematic spatial residual (2026-12-04)

User approved replacing the six-group candidate and pausing the existing
Train008 continuation. This is a **candidate**, not yet a registered runnable
method or a completed native training integration. Keep V0.0 and existing
checkpoints untouched. Earlier spatial_residual.py is a separate ablation.

## Mechanism and scope

Reference: BSP, arXiv:2611.22713, places joint/link/global tokens on a
kinematic tree, learns screw-feature transport and conditions on/off-tree
commands differently. Here we retain the pretrained N1.7 DiT, use observed
physical FK and explicit bidirectional relative-pose graph messages, and add
a zero-initialized residual to the native normalized FM velocity. This is
not an implementation of BSP's neural screw operator.

1. Nodes are actual joint and link frames on an ordered tree plus one
   global token. Static attributes include verified types/axes/limits;
   dynamic inputs include physical observed state and validity. Off-tree
   controller commands use global context; composite gripper mapping is
   explicit.
2. Query all available calibrated current image tokens. Soft learned
   attention bias uses ray/robot relative angle, distance, along-ray
   coordinate and lateral distance. This is 2D-ray geometric conditioning,
   NOT an inferred 3D object position. No target pose from the simulator.
3. Exchange visual contexts along the tree and pool a global context.
   Cache observation-conditioned context once per real decision.
4. Per flow step combine the action-channel graph context, native DiT
   hidden state, noisy action, native velocity, continuous flow time.
   Zero output projection preserves initial native function. Native FM
   targets/masks, RTC integration, action encoding and decoding unchanged.
   Padded action columns unchanged. Native state dropout disables the
   geometry residual for those samples rather than leaking state.

## Files

- benchmarks/b1k2026/kinematic_spatial_residual.py: graph + calibrated view
  retrieval + per-channel flow residual.
- benchmarks/b1k2026/kinematic_spatial_overlay.py: opt-in source rendering
  for pinned native ace36d935b376fbf25cd56371e23877b95407c40; default off.
- tests/test_b1k2026_kinematic_spatial_residual.py: synthetic CPU contract
  and source-identity tests, not native physical calibration certification.

## Critical data contract before launching

The original native processor consumes 25 selected state dimensions, while
raw 61D proprio and 23D controller commands have distinct order and semantics.
Do not reuse old 2025 82D mapping. Get the real robot asset and exact physical
joint states/limits, calibrations and processor crop/resize/merge grid
mapping. Compute joint and link poses in a single robot-base coordinate
frame. Use actual observation-only state/calibration on both training and
inference. Ensure training augmentation and original pixel coordinates
are accounted for; no simulator object poses or hidden states.

Supply kinematic_spatial_config with parents (topological order), node_attrs,
action_to_node (exact 23 effective columns, -1 for off-tree), dynamic_dim,
width/head/layer settings. The enabled model requires kinematic_geometry
with pose [B,N,4,4], dynamic [B,N,F], ray_origin/direction [B,S,3],
ray_valid [B,S] bool, body_valid [B] bool. Each ray must correspond to the
native contextualized visual token's actual patch/receptive field; no
assumption that all image tokens lie on a guessed square grid. Preserve
physical geometry FP32 in native input preparation. Reject missing
geometry rather than silently training a no-op. Measure geometry coverage.
If necessary calibration/state/token mapping is unavailable, stop and
report the specific gap to cloud author; do not guess or change scientific
architecture locally.

## Acceptance and training

Local only: run
R1PRO_NATIVE_SOURCE=/verified/upstream python -m pytest -q tests/test_b1k2026_kinematic_spatial_residual.py
on an isolated revision. Verify exact native anchors and source overlay.
Cloud author implements geometry/data plumbing once real contract is known.
Never modify canonical upstream or active worker. Load original N1.7 base,
materialize then explicitly reset_fresh_adapter() only for a fresh candidate;
verify original parameters and native trainable flags unchanged. Compare
fixed inputs/noise native vs disabled and zero residual full integrated
actions, train loss, two-step gradients, BF16 stability, save/reload, static
schema buffers, actual geometry coverage. Report evidence before launch.

Proposed first scientific experiment: original pretrained N1.7 (not random,
not 00920k or 40k), exact 008 grab phase data/split and original recipe:
effective batch64, seed42, state_dropout0.2, frozen vision/LLM, native
projector/diffusion/VLLN tuning, actual horizon40/16 supervised, matched
optimizer and schedule. 20000-step primary budget (user approved 2026-12-04); save complete states at
4k, 6k, 12k, 20k. Use the matched existing Train008 4k/6k/12k checkpoints
and its new 20k continuation on the same ten certified held-out states.
4k/6k are early checks, not grounds to declare the final method ineffective;
stop early only for demonstrable invalid behavior, safety or training failure.
Compare effective examples, initialization, LR history and actual optimizer
updates; matching the final step alone does not prove identical recipes.
Recover the existing Train008 pause checkpoint using the original optimizer,
RNG and data cursor and set its total target to 20k (not 24k and not 20k
additional steps), retaining the original 12k checkpoint and all results.
Do not start a duplicate worker if the existing continuation is still active;
use the standard workbench pause/retarget/restart path and verify receipts.
Full new-method registration and launch only after native validation. Use
A100 GPU3 for Train008 and GPU2 for the new method if available; protect other
users and active evaluations, prioritize 4090 simulation after verified
recovery. Never resume 008 with changed architecture. Formal results
require video review.
No history/state supervision yet. Graph-only vs calibrated geometry vs
old six-group ablations remain separate hypotheses, not proven gains.

## Real geometry data-path follow-up

The isolated data plumbing and reproduction entry are described in
[real geometry acceptance](kinematic-geometry-acceptance.md). The graph/action
residual and matched 20k plan above remain unchanged. Real calibration,
real training/inference sample receipts, native BF16 action identity,
gradients and reload must pass before formal launch. No active deployment
or Train008 is to be synchronized/modified during this acceptance.
