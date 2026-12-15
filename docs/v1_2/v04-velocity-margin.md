# V0.4 candidate — task-conditioned velocity margin

- Status: isolated candidate, not yet a formal Workbench training route.
- Native relative representation is **anchor-relative**, not stepwise accumulated. Reuse Q01/Q99 realized-qnext decoder. Base action is nominal body twist.
- Augmented SE(2) + torso/dual-arm FK; 21 kinematic controls, grippers excluded. Exact terminal LP and active-set envelope derivative, no new learned parameters.
- \(C=\max(C_{\rm act},C_{\rm end})\). Current sequence uses actual predicted velocity demand, terminal LP uses next observed task velocity. Out-of-range positions have an explicit recovery branch; exact legal-state definition is unchanged. Finite denominator floor is numerical protection, not a new scientific term.
- Data reference uses measured raw joint states; integrate measured base_qvel in local anchor axes (not absolute ground-truth odometry). Validate frame convention. Base box represents nominal command range, not measured dynamic capabilities. URDF speed limits are nominal, not controller tracking limits.
- Initial pilot: 8 valid steps plus one observed lookahead, 30 Hz; reserve time 8/30 s. Native model has 16 valid action steps. No 50-step assumption. No contact/collision claims.
- Exact LP when feasible. Scaled task velocity tolerance can be explicitly configured to handle singularity; report as relaxed metric, not exact directional ratio. CPU LP cost must be benchmarked. Primal-dual thresholds MUST come from a baseline run (same loss definition, data, horizon, FM sampling). Do not silently assign arbitrary loss weights. Persist multipliers in checkpoint and update once per optimizer step.
- Next gate: verify gradient against real R1Pro geometry and data, then integrate observation metadata/optimizer step hook into isolated native training route. No production baseline changes before this gate.

Numerical training implementation: use the exact forward R score but precondition its active gradient by b/rated_speed and 1/max(1,r); this is a bounded constraint-gradient surrogate, not the exact derivative of the sample-averaged objective. No new fixed loss weight. Log the exact score for reporting. The terminal LP envelope gradient is unchanged.
