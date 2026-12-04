# B1K-2026 current-view spatial residual candidate

Status: cloud-authored research candidate, **not enabled in V0_0, not a registered
method version, and not authorized to launch a new training job**. Native GR00T
and the current 008/009 jobs are unchanged.

## Scientific hypothesis

Condition each institution's correction of the native flow velocity on current
image tokens. The normalized body state selects the visual information; it is
not concatenated as an independent correction-value path. Current-view context
is computed once per decision. The original DiT hidden sequence is retained,
and six zero-initialized projections correct only the 23 valid action columns.
The native FM loss, action decoding, RTC strength, state dropout and integration
are retained. An empty image mask yields zero correction.

This is a first, intentionally small candidate. Contextualized visual tokens
are not metric 3D points. No FK, no ground-truth object pose, no history bank,
no task-state labels, no auxiliary loss. FK is a later independent ablation
after the 2026 R1Pro physical joint/link and camera calibration are verified.
The 2025 82D state, Eagle grid and 50-step horizon must not be reused.

## Training comparison (proposal, not launch permission)

Primary: original N1.7 pretrained initialization (not random), compare native
baseline with candidate using identical Task40 data/split, sampler, seed,
effective batch, optimizer and old parameter tuning policy. Match steps and
assess early closed-loop at matched checkpoints. Keep the existing 009 20k as
a *separate* adapter-only quick diagnostic if desired, with a 20k same-source
control and fresh optimizer; do not present it as the primary comparison.
009 30k was judged worse by human video review; 40k is not yet evaluated.
The ongoing 008 continuation must not load this code.

## Local validation only

1. Fetch this cloud commit without overwriting local uncommitted changes. Use
   the already pinned upstream commit ace36d935b376fbf25cd56371e23877b95407c40.
2. In the existing native environment, run:
   `R1PRO_NATIVE_SOURCE=/path/to/pinned/native python -m pytest -q tests/test_b1k2026_spatial_residual.py`
   The overlay function verifies Git blob identities, seven exact anchors, and
   parses all generated Python sources. Do not modify the original checkout.
3. Render into a **new isolated output**:
   `python -m benchmarks.b1k2026.spatial_residual --source-root /path/to/pinned/native --output /path/to/new/overlay`
   Use the project's existing frozen-source deployment procedure to apply
   these three files in an isolated candidate runtime. Keep default config
   flag false. Do not edit active worker code or upstream files.
4. Test the actual native config/processor: R1Pro packed 25 state columns,
   action groups 23, action labels first 16 time indices; image_mask and
   attention_mask must match native backbone feature sequence. Confirm the
   model hidden/action horizon and dtype from the real loaded checkpoint.
   Only enable the flag on this verified embodiment. No other embodiment.
5. Real fresh-base load: opt in with config.r1pro_spatial_residual=True before
   construction. After HF has materialized the adapter, explicitly call
   model.action_head.spatial_residual.reset_parameters() on the newly added
   branch ONLY before creating the optimizer. Never reset a learned/resumed
   adapter. Prove all six output weights are zero and that old loaded tensors
   and trainable flags exactly match the original.
6. Using identical real inputs/noise in eval mode, prove disabled overlay equals
   native and enabled zero-residual equals native full integrated action,
   not just one decoder step. Compare FM loss under the same RNG in training
   mode. Check BF16/FP32 finiteness, output shape, first head gradient and later
   nonzero upstream gradients, image mask isolation and no-image bypass.
   Save/reload a tiny candidate checkpoint; confirm flag and adapter tensors
   persist and output is identical. Verify no original checkpoint overwritten.
7. Report exact test results, source hashes, real shapes, counts and any
   blockers. No tuning or architecture redesign by the execution agent.
   If a contract fails, send its evidence to the cloud author. No formal
   training until native load/save/forward/backward validation is complete
   and method identity/recipe are explicitly approved.

The packed state grouping is derived from pinned r1pro.py and native processor
concatenation, not the raw 61D offsets. The residual operates on normalized FM
velocity, not physical joint angular velocity. The module is not itself a
kinematic constraint or a proven solution for initial localization.
