# B1K-2026 virtual flexoelectric sensing (v1)

Research-only branch. R1Pro receives exactly four virtual scalar patches, one on
 each left/right gripper finger (left/right_gripper_finger_link1/2). The whole-robot
 link set is retained only to exclude self-contact; wrist, arm, base and wheel
 channels are not sampled. The existing native contact view supplies loads; no USD asset, collision geometry,
controller, official observation, or success metric is changed. No task-specific
object list is required. This is a lumped surrogate, not a calibrated sensor,
pressure image, finite-element model, or physical flexible layer.

## Physics

For an ideal rectangular cantilever with a tip load F (N), coordinate x from
the clamp, length L, width w and thickness t:
I = w*t^3/12; kappa(x) = F*(L-x)/(E*I).
The magnitude of the through-thickness strain gradient equals curvature.
Average over full-length electrodes: kappa_bar = F*L/(2*E*I).
Direct flexoelectric polarization P = mu*kappa_bar, ideal collected charge
Q = P*w*L (C). The default effective parameters L=5 mm, w=10 mm, t=1 mm,
E=2 GPa, mu=1e-8 C/m are illustrative, not a measured material specification.
The output is magnitude only; no polarity, local surface normal, shear, charge
amplifier/leakage, dynamic frequency response or saturation model is claimed.
The linear small-deflection approximation must be calibrated and its operating
range validated before quantitative comparison to hardware.

F is the sum of the magnitudes of pairwise resultant external forces reported
on a selected finger (whole-robot self contact excluded). The four-patch layout
is fixed; an unexpected robot link mapping yields unavailable rather than a fallback.
It is an equivalent bending input, not resolved patch normal force. In
particular, multiple contact points on the same pair may cancel. Contacts
unreported by PhysX cannot be sensed. A cached contact with zero live force
is marked unknown rather than inventing a signal for a sleeping body.
The pinned OmniGibson private view is isolated in flexoelectric.py; force
conversion uses physics dt, not the elapsed control interval. A live last-step
sample can miss short inter-step impacts. No extra physics step is executed.

## Integration

- Full task: existing TaskProgressMetric motion recorder, every recorded control
  tick, outside Task40-specific logic. Requires existing capture_motion=True.
- Independent stages: stage_native record_event, at every recorded physical
  state tick (quick-video trace may be subsampled).
- Both store spatial_truth.flexoelectric in existing JSONL trace. Its schema,
  load_n, charge_c, availability, patch parameters, prim paths and unreported links
  are explicit. An unreported link has no numeric value.
- Branch default enabled; set B1K_FLEXOELECTRIC=0 in the evaluation process to
  disable sampling. Main workbench reads only the four finger channels (including
  historical full-body recordings). Current policy does not consume the
  new signal. Future use as policy input is a nonofficial benchmark extension.

## Verification

CPU: tests/test_b1k2026_flexoelectric.py (physical formula, mapping, unknown
and opt-out). Before claiming real simulator readiness, run a fresh isolated
Task40 stage or full rollout using this branch; check contact-free, known
contact and release ticks, simultaneous joint/action/charge trace, missing
channels, elapsed overhead, and paired original success criterion. Then
check another task (e.g. Task0). No new demonstration dataset is required
for this sensing-only smoke test.

## References

- Zubko/Tagantsev et al., flexoelectric coupling literature; review:
  Flexoelectricity in solids: Progress, challenges, and perspectives,
  Prog. Mater. Sci. 106 (2019), 100570, doi:10.1016/j.pmatsci.2019.05.003.
- Fundamentals of Flexoelectricity, Materials and Emerging Opportunities
  Toward Strain-Driven Nanocatalysts, doi:10.1002/smll.202406726.
- Pinned source: StanfordVL/BEHAVIOR-1K commit
  a8247a8cc1633fe1ca0cc66aa07243d46c64f155,
  OmniGibson/omnigibson/utils/usd_utils.py (RigidContactAPIImpl).
