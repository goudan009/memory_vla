# Task40 Action Mux screening and held-out seeds

Fixed split `task40-action-mux-screening-v1` (`screening_splits.py`), for the existing full Task40 `paired_instance_seeds` request. Each split has ten complete, independent-seed rollouts of the public scene IDs supported by `full_scene_protocol.py`.

| Public instance | Screening Split (practice) | Held-out Validation Split (final) |
|---|---:|---:|
| 301 | 760301 | 960301 |
| 302 | 760302 | 960302 |
| 303 | 760303 | 960303 |
| 304 | 760304 | 960304 |
| 305 | 760305 | 960305 |
| 306 | 760306 | 960306 |
| 307 | 760307 | 960307 |
| 308 | 760308 | 960308 |
| 309 | 760309 | 960309 |
| 310 | 760310 | 960310 |

The screening table reuses the established paired-seed convention (`760000 + instance_id`). The held-out seeds are newly **reserved** for the final validation panel; these are configuration values, not observations or a claim of completed evaluations. They must not be used to select modes, activation ticks, thresholds, optimization budgets or planning horizons. Freeze those selections on the screening panel before opening the held-out panel. Keep identical checkpoint, execution protocol, initial scene instance, per-instance seed and activation tick across the three compared groups. Record the exact seed mapping and the rest of the configuration in each evaluation receipt; do not regenerate seeds on retry.

The current native paired Task40 route requires exactly scene IDs 301–310 in both panels. This provides disjoint **rollout seeds**, not a held-out-scene or new-environment generalization result. Truly disjoint scenes would require separately validating an expanded native protocol, not silently changing the current one.

Prefix verification is separate from a matching seed: compare ordered client `action_mux_applied` receipts using `workbench.artifacts.failure_timeline.compare_action_mux_prefix` (or its `compare_episode_action_mux_prefix` wrapper on aligned episode diagnostic results). The actual `applied_action` plus pre-step `q_actual` and post-step `measured_q_actual` must match exactly on every control tick 1…T0−1. Any missing, invalid, duplicate, out-of-order or diverged prefix is non-paired. Server-only intended actions cannot prove execution. T0=1 has no prefix evidence and cannot alone certify pairing. Later differences are expected, and separately report the excluded non-paired count instead of silently combining them with verified pairs. A matching numeric prefix is evidence about the recorded robot actions/states only; it does not certify all hidden state, task physics or post-gate equivalence.


## Comparison boundaries

* The existing `paired_instance_seeds` fixes the simulator's rollout seed; it is **not evidence** of identical GR00T sampling noise across services. Before any later experiment, verify the actual pre-gate prefix and report the number that passes. If no pairs pass, do not pool them or claim a causal comparison; the inference RNG contract still needs proof.
* Both experimental modes require identical frozen `activate_at_tick` and common threshold values, including the solver budget. Only `future_hand_kinematic_guide` may add `H_plan`. They use the existing full-task, single-logical-environment Action Mux service, not independent stage restoration or manual control.
* A guide's accepted correction has hard nonlinear first-dual-wrist verification, normalized base and joint command bounds, physical URDF position/velocity limits, and cumulative L1 deviations from the native decoded command. Failure returns the native MODEL action through the existing final safety gate; that action is not guaranteed to obey the *correction* slew bound, so diagnostics include `native_model_slew_ok`. It is not a collision or physical precision certificate.
* The CPU timing budget is cooperative, checked during optimization and again before applying a correction; a blocking numerical call can exceed the deadline. Constructed moving H=16 was not real-time in cloud CPU testing. Do not promote this framework to formal 30 Hz evaluation based on static or short-window unit tests. Issue #95 and pinned-runtime checks remain necessary.
