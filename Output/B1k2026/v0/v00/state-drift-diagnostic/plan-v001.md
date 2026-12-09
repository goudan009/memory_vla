# V0.0 state-drift diagnostic v001

Purpose: distinguish stationary target tracking bias, normalization/codec error,
and weak state-conditioned correction, without changing any trained weights.

P0: certified Task40 grasp intervals (199), split train 8000–8179 and held-out
8180–8199. Axis-specific stationary windows require both absolute command and
actual q peak-to-peak <=0.1 degrees over 16 frames. Report signed physical and
normalized labels, clipping, native processor apply/unapply on 3 real anchors.
P1: existing real Eval017 observations (episode 8187 ticks 0,60), Train009
20k SHA 2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8.
Same noise, frozen RGB/language/camera poses, independently perturb raw q of
left_arm_joint6 and torso_joint4 +/-0.5 and +/-2 degrees. 20 native forwards
maximum (A, A_repeat, 8 perturbations per anchor). Actual model state, normalized
prediction, native absolute chunk and returned first action recorded.
Slope -1/0 (relative/absolute) would maintain a fixed target; 0/1 is an
insensitive relative prediction, not by itself proof of instability.
The camera/other raw channels are not physically updated: this is a local
counterfactual sensitivity check, not closed-loop physical recovery.

MCP preview/start_inference uses the existing diagnostic selector
visual_grounding="train009-state-drift-v001", A100 GPU2, port 5588, exact
Train009 checkpoint. This new mode is diagnostic-only and refuses simulator
connections. No arbitrary input or path. Existing visual mode unchanged.
The one-shot diagnostic runs when the native wrapper is loaded, writes p0.json
and result.json plus per-forward NPZs to its unique native-pairs directory,
and emits STATE_DRIFT_P0/P1/RESULT in the native inference log. After results
use exact pid:start_ticks with stop_job; verify terminal state.
If certified registry/data/anchor artifacts are absent, record a blocker rather
than fabricate data. No additional training, no closed-loop evaluation.
