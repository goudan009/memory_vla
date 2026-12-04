# V0.1 real geometry data path — isolated acceptance, 2026-12-04

## Scope / execution status

This change is **data plumbing**, not a new architecture or training recipe.
The existing graph, action residual, native FM target/mask, flow integration,
RTC/TE, normalization and 20k paired comparison are retained. V0.0 / Train008
and service 5583 are not changed or deployed. Do not sync the shared
`deployments/b1k2026_live` directory, restart management services or submit
20k. All code/data tests must be in a new isolated directory. Use the original
research Agent under Dot. There is still no registered formal V0.1 launch
route in the workbench; the worker opt-in requires a separate V0.1 identity.

Historical result: 16/16 CPU regressions passed at main
2e112f4ca0ee9162553ac895f90aecf0705bd12a (Agent v081).
That is **not** a pass on the new revision or real calibration.
New code must be validated locally; do not report unexecuted tests as passed.

## Native interfaces

Pinned upstream: `ace36d935b376fbf25cd56371e23877b95407c40`.
`kinematic_geometry_overlay.py` reuses `kinematic_spatial_overlay.render`,
pins eight additional upstream source blobs (Qwen backbone is checked,
not replaced), and materializes a new gr00t package. The canonical upstream
stays unchanged. Actual raw rows are read by native LeRobot loader before
state normalization; `VLAStepData.metadata` carries only observation state
and camera poses. Native processor retains the original state dropout draw.
Actual per-view spatial operations are traced without resampling.
The native Qwen collator packs rays using actual image token positions,
grids and installed merge size. The unchanged backbone image_mask is checked
against that packed mask. The model and policy preserve geometry FP32.
Inference wrapper captures raw proprio and exact resize_with_pad inverse
before native processing; native policy unbatch and metadata preserve
association even when selecting a replanning sub-batch.

## Required genuine local inputs (no placeholder matrices)

1. Use the actual Train008 job and original data manifest. Read-only snapshot
   `/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/job.json`
   and retain its SHA256. Use the exact approved grasp-stage binding and train
   split; do not alter either split. The native stage dataset selects actual
   anchors. The original generic base checkpoint and digest are read from
   that plan, never Train008 weights as initialization. The existing 12k
   checkpoint is used **only** for the original processor configuration and
   statistics.
2. Actual R1Pro URDF and USD camera asset (or actual robot-only USD stage
   camera mounts if sensors are installed at runtime), with SHA256; include
   dependent assets at their actual resolved paths. Verify robot-base root,
   physical joints, axis/units, and action controller mapping against the
   official simulator robot source. Keep raw 61D observation ordering.
   A required movable joint missing from observed state is a genuine
   blocker; do not set it to zero. R1Pro native state slices:
   base_qvel 0:3, left_arm 3:10, left_gripper 24:26,
   right_arm 28:35, right_gripper 49:51, torso 53:57.
   These group slices alone do not establish exact URDF joint names.
3. Actual camera calibration export JSON (SHA256) from the real sensor
   calibration API/source. Each view/resolution must have a 3x3 intrinsic,
   source and resolution evidence. Record both actual encoded training RGB
   sizes and actual raw serving observation sizes. If deriving calibration
   across a known resize, document its exact pixel transform. Do not use
   the misnamed CAMERA_EXTRINSICS array. Do not use object poses.
4. Actual serving observation captured from one independent, certified
   restored simulator state before action execution, using the same native
   observation interface as the real evaluation client. Save all four
   real arrays to NPZ with the exact original observation keys (not
   a reconstructed training frame), allow_pickle=False on read. The JSON
   receipt must contain source="native_simulator_observation",
   source_job, snapshot_sha256, sha256 (of NPZ), capture time and actual
   observation dimensions. Preserve the actual prompt and wrapper obs_size.
   No modification or use of 5583 is needed.
5. Actual installed Qwen processor evidence. Inspect the real class and
   image preprocess implementation for resize-only / merged row-major
   layout. Record transformers version, image_processor_class,
   image_processor_module, SHA256 of inspect.getfile(type(image_processor)),
   patch_size, merge_size, image_token_id from its tokenizer and image_token.
   The input acceptance independently checks full actual merged-cell
   pixel_values order numerically, using real resized pixels, for every view.

The manifest is a reviewed calibration/data contract, not a guessed config.
Create the real manifest from those sources, in the isolated scratch
directory. Required field layout:

- schema: r1pro-geometry-v1
- urdf, usd: objects {path, sha256}, relative to manifest or actual absolute
  asset paths. Asset contents must match on the two machines.
- base_link: actual robot base URDF link.
- links: actual selected upper-body link names; the provider takes the
  ancestor closure to the base and inserts physical joint/link nodes.
- joint_state_indices: exact verified movable joint name -> raw 61D index.
  Use physical joint values; mimic source must be observed.
- action_to_node: exactly 23 entries in native command order
  (base3, torso4, left_arm7, left_gripper1, right_arm7, right_gripper1).
  Base three entries are null (global off-tree command).
  Other entries use "joint:<actual joint name>" or "link:<actual link name>"
  or null for an explicitly verified off-tree/composite command.
  Do not guess gripper joint correspondence.
- pose_tolerance_m, pose_tolerance_deg: explicit real comparison tolerances
  justified by calibration evidence, bounded by 0.02 m / 3 degrees.
- cameras: exactly head, left_wrist, right_wrist. Each:
  link, usd_link_prim, usd_camera_prim, link_from_optical (4x4),
  recorded_direction (base_from_camera or camera_from_base),
  quaternion_order (xyzw or wxyz),
  recorded_camera_from_optical (4x4),
  intrinsics_by_hw (actual "HxW" -> 3x3).
  For USD camera local axes, optical convention is +X right, +Y down,
  +Z forward; the verified static mounting uses actual USD relative transform
  times diag(1,-1,-1,1), with stage meters-per-unit conversion.
  Select recorded direction/order/basis from actual source and multi-state
  FK agreement. The input check compares candidate conventions and rejects
  ambiguity rather than selecting the minimum error without a pass.
- evidence: state_mapping, camera_mounts, pose_convention, token_order with
  actual source/file/line evidence; camera_intrinsics is {path, sha256} of
  actual calibration export. Export format:
  cameras -> view -> "HxW" -> {intrinsic, source, resolution_evidence}.
- qwen: transformers_version, image_processor_class, image_processor_module,
  image_processor_sha256, patch_size, merge_size, image_token_id,
  layout="single-frame-resize-only-merged-row-major" only after real source
  inspection. The actual pixel-order test must still pass.

No populated template with invented q, K, poses or camera calibration is
provided. If any required real value cannot be obtained, preserve the
specific file/key/shape/error and return it to cloud author.

## Reproduce, in a new non-running source directory

Use the authorized environment and locally available HF cache, without
installing packages or downloading new weights. Freeze the exact main
commit and check blob contents. Do not modify the active source or git
working tree if it contains other work. Set the following variables to
verified local paths:
```bash
# From the isolated MemoryVLA source root, not shared deployment:
UP=/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9
PY="$UP/.venv/bin/python"
export HF_HUB_CACHE=/nvme3/models/.hf-cache/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export R1PRO_NATIVE_SOURCE="$UP"
"$PY" -m pytest -q -p no:cacheprovider \
  tests/test_b1k2026_kinematic_camera_geometry.py \
  tests/test_b1k2026_kinematic_spatial_residual.py \
  tests/test_b1k2026_spatial_residual.py \
  tests/test_b1k2026_kinematic_geometry_overlay.py

# NEW isolated directory only; refuse an existing destination.
"$PY" -m benchmarks.b1k2026.kinematic_geometry_overlay \
  --source-root "$UP" --output "$ISOLATED_NATIVE"
```

On 4090, use the actual already installed simulation Python with pxr,
and the actual asset/calibration manifest. No inference service or training:
```bash
GEOM_SHA=$(sha256sum "$GEOM_MANIFEST" | cut -d' ' -f1)
"$SIM_PY" -m benchmarks.b1k2026.validate_kinematic_geometry \
  --mode assets --manifest "$GEOM_MANIFEST" --manifest-sha256 "$GEOM_SHA" \
  --output "$ASSET_OUT"
```

On A100 CPU using the same actual manifest/assets/calibration export and
asset receipt; original source is untouched. TRAIN_JOB is a read-only
copy of the real job JSON, PROC points to the actual native Train008
step012000/checkpoint (processor only), MODALITY is the real serving r1pro
modality JSON, OBS is the actual simulator raw capture and OBS_RECEIPT its
receipt; PROMPT is the exact actual task language. Set WRAPPER_H and
WRAPPER_W from the real serving wrapper. The real input check uses the
existing worker native_config and actual stage dataset, not a toy dataset.
```bash
GEOM_SHA=$(sha256sum "$GEOM_MANIFEST" | cut -d' ' -f1)
ARGS=(--manifest "$GEOM_MANIFEST" --manifest-sha256 "$GEOM_SHA"
      --source-root "$UP" --overlay "$ISOLATED_NATIVE"
      --train-job "$TRAIN_JOB" --processor-checkpoint "$PROC"
      --obs-npz "$OBS" --obs-receipt "$OBS_RECEIPT"
      --modality-config "$MODALITY" --prompt "$PROMPT"
      --obs-size "$WRAPPER_H" "$WRAPPER_W"
      --asset-receipt "$ASSET_OUT/receipt.json")
"$PY" -m benchmarks.b1k2026.validate_kinematic_geometry \
  --mode inputs "${ARGS[@]}" --output "$INPUT_OUT"
```

Require a passing real inputs receipt. It records source episode/frame,
three per-view image_grid_thw / image tokens / valid rays, raw camera
resolution and actual inverse transforms, recorded-pose FK errors,
convention alternatives, actual Qwen merged-cell order and exact original
native encoding equality. A pass requires real calibration AND real
training and inference observations. Native augmentation differences are
not tolerated; use the actual same random seeds for the comparison.

Only after inputs pass, on a specifically assigned free A100 with adequate
memory and scratch disk, without stopping 5583 or touching GPU3:
```bash
# CUDA_VISIBLE_DEVICES must be assigned by the existing resource rules.
"$PY" -m benchmarks.b1k2026.validate_kinematic_geometry \
  --mode model "${ARGS[@]}" --input-receipt "$INPUT_OUT/receipt.json" \
  --device cuda:0 --output "$MODEL_OUT"
```
This loads the original generic base, compares the unchanged native path
before attachment and zero-residual candidate after attachment at BF16,
including physical decoded actions through the actual Gr00tPolicy. It
reloads original base for two real diagnostic backward passes at native
training precision, updates **only** the candidate adapter in the isolated
test, saves and reloads the isolated candidate model and processor, checks
state/geometry/action consistency again. This is not a formal training run.
Do not call train(), experiment.run(), workbench start or publish to Train008.

## Report and next gate

Return exact main SHA, actual executed pytest counts, asset/inputs/model
receipt paths and hashes, per-camera numeric counts/errors, first/second
gradient results, zero-residual/reload actual max differences, real missing
input and raw error if any. Include actual process and disk/GPU resource
evidence. No 20k until cloud author and user have reviewed the real results
and a legal new method identity is separately accepted. Do not change
network architecture, action mapping, training budget, or current deployed
workers to make an acceptance test pass.


## Bounded native capture entry (follow-up)

The real-input blocker from v082 is addressed by a new mode on the existing
`b1k2026_stage_restore` preview/start lifecycle:
```json
{"kind":"b1k2026_stage_restore","mode":"native_geometry_capture","episode":8180,
 "gpu":0,"max_actions":1,"capture_job":"<actual completed 8180 certification job>",
 "notes":"V0.1 real geometry acceptance: pre-action observation and camera calibration"}
```
Select an actually idle authorized 4090 (not necessarily GPU0). Here
`capture_job` specifically means an already completed **physical certification**
job, not an unverified playback capture. Use the existing stage catalog
pointer and verify the exact bundle. The request's budget 1 is an existing
interface constraint; the mode executes **zero control actions**. No policy
service is contacted. Keep existing resource/preview gates.

New `geometry_capture.py` restores the certified grasp occurrence using
the existing load_raw_scene/OfficialSceneStore path, verifies preconditions,
refreshes the renderer and exports native four-array NPZ, actual live K and
projection/view matrices, real joint index and controller mappings, and
robot-only USD mounting evidence. A second independent process uses the
pinned official replay_obs camera config (read from the actual source),
measures the actual 720/480 recording-resolution calibration and exits
at the first before-action callback. Combined calibration is emitted
only if both children pass. This is calibration of the reconstructed
official recording profile, not proof of historical encoded dataset optics:
verify recorded dataset provenance and multi-state recorded poses/FK before
using it. No old hard-coded K or assumed resize scaling is used.

Outputs in the engineering job directory:
- native_observation.npz + native_observation_receipt.json
- native_camera_calibration.json (serving)
- native_robot_evidence.json + robot-only.usda
- recording_camera_calibration.json (official recording profile)
- geometry_camera_calibration.json (combined, with explicit historical
  calibration not-yet-verified flag)
- restore.native_geometry_capture.json,
  restore.native_geometry_recording_calibration.json, restore.json.

New regression:
```bash
R1PRO_BEHAVIOR_SOURCE=/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8 \
python3 -m pytest -q -p no:cacheprovider tests/test_b1k2026_geometry_capture.py
```

Cloud changes touch only routing in restore_workbench.py and restore_probe.py
and add the capture module/test. These two routing files may have local
held-out-exact extensions not present in GitHub main. Integrate the small
geometry-specific additions into the existing local source without replacing
other changes or modifying physical certification implementations. Check all
source hashes/actual routes, use the registered Workbench lifecycle, and
do not overwrite any live remote deployment, restart active jobs, or
modify existing bundles. If control service reload is required, only use
the existing safe management-only reload when it preserves all active jobs;
otherwise report the exact blocker. Do not fabricate capture evidence.
