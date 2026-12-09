# Results UX polish acceptance — 2026-12-08

Request: `results-ux-polish-20261208-0937`.

Applied the supplied Python script without business-code changes beyond its exact replacements. All anchors matched exactly once. Checked the current active CloudCLI session before editing; no other active editor session was listed. Preserved the previous independent task diff at `../l2-l3-ux-20261208/ui-task-only.diff` (SHA256 `4885facc2793c7f031eb62cc67cd96b468bb7b1c7f75de8d1d9b894808134470`).

## Patch and live delivery

- Script: `apply_exact_patch.py`, SHA256 `9d6e35d49309c0208e12dab96dcbccb4084dc902091f9f35586be16639554974`.
- Task-only changes relative to the pretask local file: `exact-patch.diff`, SHA256 `b0f81715544b866f1748e538b2631ccffb5d334933c7109b462c0e525132cf08`.
- Updated `workbench/ui/result_viewer.html` SHA256: `14004cc5d3ae4b6ea5d148e2024084bb6acb56b2262566ffb4d94c3348efa915`.
- Real `GET http://127.0.0.1:8765/` returned HTTP 200 and bytes identical to that file. Static delivery took effect without restarting or reloading the service.

## Verification

- Syntax check: all 12 inline JavaScript blocks passed Node syntax checks.
- `python3 -m pytest -q tests/test_workbench_diagnostic_presentation.py tests/test_workbench_episode_diagnostics.py`: **11 passed**.
- Existing real browser regression `tests/workbench_l2_l3_live.py`: passed at 1440 and 1920; evidence in `browser-acceptance.json`.
- Supplemental `python3 tests/results_ux_polish_live.py`: passed at both widths; evidence in `interaction-acceptance.json`.
- Both final browser reports have no captured JavaScript errors.

The existing browser test initially expected the deliberately removed `返回热图` control. Updated only corresponding control selectors and label assertions to the new unified controls. A supplemental test initially set an internal tick while the video retained a different position; corrected its setup to operate the real shared timeline and await seeking. Neither issue required further business-code changes.

## Real episode acceptance

Eval016 job `0a6bbff6ca16`, source 8187, unit `ep8187-f1808-f2229-r001-a01`, V0.1 Train001 step020000, checkpoint SHA256 `925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da`.

At both widths, verified exactly three camera images, unified original/semantic/fused controls, validated global deduplication to original/attention, and no attention percentages or scale in original mode. The shared timeline appears once immediately below video and before the persistent 3D view. Tick, video source and 3D orbit remain stable during diagnostic switches. Keyboard controls retain equivalent focus after redraw, including sample navigation from tick 420 to 430. Selecting the L3 left-arm group updates its paired curves and the persistent 3D group indication. L1 task/spatial/action-quality controls remain functional.

Real historical group `c6ca0e819d1c`, episode 8182 → 8188: retained the network tab, reset tick 37 → 0, and loaded independent target/data identities without carrying old data. Missing network evidence displays the missing-evidence message; the episode still has physical diagnostic data. Legacy composite, missing-data and zero-denominator renderer cases were also tested as explicit UI fixtures, not presented as new episode evidence.

Representative screenshots:

- `polish-1440-original.png`
- `L2-1920-global-deduplicated.png`
- `polish-1920-network-linked.png`
- `polish-1440-L1.png`
- `polish-historical-network.png`

No GPU work, evaluation submission, training changes, service restart, Git synchronization, commit or push was performed. Previous local source changes remain present. The initial outdated-label browser run wrote a failure result into the previous task's browser-output location; the final complete acceptance evidence is exclusively in this directory, and the previous independent source diff remains preserved.
