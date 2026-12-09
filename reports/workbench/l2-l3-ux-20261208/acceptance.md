# L2/L3 interaction repair — 2026-12-08

Request: `l2-l3-ux-repair-20261208-0900`. Production change is confined to `workbench/ui/result_viewer.html`; no Git synchronization/commit, service reload, GPU job, training or evaluation operation was performed.

## Change

The original renderer explicitly displayed original RGB beside each attention image (six images) and put all network measurements in an advanced foldout. Its matrix also changed scale with the selected component.

L2 now displays exactly three camera images in fixed cards. A shared original/heatmap selector replaces the images in place. Queries are global / left endpoint / right endpoint (actual link7); right endpoint fused remains the default. Actual camera mass sits directly beneath each camera title. Global semantic/fused is collapsed only after identical image identity or exact PNG bytes, camera mass and scale are verified. Byte comparison uses the existing manifest-hash-verifying image endpoint. Left/right semantic and fused remain distinct. Historical composites retain a single-image fallback. Explanation and missing-mask information are folded away; no invented target metrics are shown.

L3 now shows six effective-residual/native-flow ratios and a selected body's paired absolute RMS curves on a common axis. Ratio is `sqrt(sum(effective_rms²)/sum(native_rms²))`, with a zero denominator explicitly unavailable. Body selection still drives the existing shared R1Pro 3D association. Raw/effective/native matrices remain advanced, with one maximum across all components at the same tick. The UI distinguishes normalized flow from physical joint velocity and does not infer improvement.

## Actual acceptance

- Real 8765 Eval016 job `0a6bbff6ca16`, source8187, unit `ep8187-f1808-f2229-r001-a01`, sampled control tick420 (43/85), Train001 step020000.
- System Firefox at viewport widths1440 and1920: three figures/images, default right endpoint fused, verified global single attention option, distinct endpoint modes, original/heatmap switching, default paired network curves, body selection, advanced expansion and unchanged component scale. No horizontal overflow; tick/video time/video source/3D orbit retained. Eight screenshots are in this directory.
- Browser runtime errors/unhandled rejections recorded after page initialization: none. Inline syntax checked separately (12 scripts).
- Historical-composite/missing-data/zero-denominator renderer checks use explicitly synthetic UI fixtures; they are not new scientific episode evidence.
- `python3 tests/workbench_l2_l3_live.py`: passed. Machine-readable evidence: `browser-acceptance.json`.
- `python3 -m pytest -q tests/test_workbench_diagnostic_presentation.py tests/test_workbench_episode_diagnostics.py`: 11 passed.
- GET `http://127.0.0.1:8765/`: HTTP200, byte-identical to local HTML; SHA256 `485baba86880c67495c81c6d7eb36420f2efcf4bb63e0dba69290721504b8bba`. Static serving took effect without restart.

## Scope and handoff

`ui-task-only.diff` compares against the exact pre-task local file `/tmp/result-viewer-before-l2-l3-20261208-0900.html`, preserving the pre-existing dirty changes. Browser acceptance code is `tests/workbench_l2_l3_live.py`. Existing L1/shared3D/timeline code was retained.

Optional opacity blending and entropy/TV publication are not implemented. Original/heatmap same-position switching is available; no new NPZ publishing path or historical metric backfill was introduced. Existing figures are displayed as published, without pseudo-difference images or per-camera recoloring.
