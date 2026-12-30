"""Stage runner adapter over the pinned, existing single-env BatchedEvaluator.

No simulator launch, policy replacement, private task-step mutation or official
result writer. A native restoration receipt and the original task prompt are
required. Multi-env stage restore and skill language remain unverified.
"""
from .stage_runner import InvalidStageState


# Diagnostic completion, deliberately separate from the official task's
# permissive Open boolean. Do not alter native full-task metrics.
DOOR_OPEN_STAGE = "task040_8f4e844fcf43"
DOOR_CLOSE_STAGE = "task040_ffd654eaff30"
DOOR_OPEN_FRACTION = 0.90
DOOR_CLOSED_FRACTION = 0.05
DOOR_HOLD_TICKS = 15  # 0.5 s at the pinned 30 Hz control rate.


def door_open_fraction(position, lower, upper, direction):
    import math
    if direction not in (-1, 1) or not all(math.isfinite(x) for x in (position, lower, upper)) or upper <= lower:
        raise InvalidStageState("invalid microwave door hinge limits/direction")
    closed, opened = (lower, upper) if direction == 1 else (upper, lower)
    return (position - closed) / (opened - closed)


def microwave_door_readback(microwave):
    # Same asset metadata / direction resolver as Open in the pinned
    # BEHAVIOR revision, but use actual measured hinge position.
    from omnigibson.object_states.open_state import _get_relevant_joints
    from omnigibson.utils.constants import JointType
    both_sides, joints, directions = _get_relevant_joints(microwave)
    if both_sides or len(joints) != 1 or len(directions) != 1 or joints[0].joint_type != JointType.JOINT_REVOLUTE:
        raise InvalidStageState("Task40 microwave requires one unambiguous openable revolute joint")
    joint = joints[0]
    pos = joint.get_state()[0]
    if pos.numel() != 1:
        raise InvalidStageState("Task40 microwave hinge must have one DOF")
    angle, lower, upper = float(pos.item()), float(joint.lower_limit), float(joint.upper_limit)
    return dict(angle_rad=angle, lower_rad=lower, upper_rad=upper,
                direction=int(directions[0]), fraction=door_open_fraction(angle, lower, upper, directions[0]))


def door_goal(stage_id, truth, fraction, *, angle_rad=None, completion=None):
    if stage_id == DOOR_OPEN_STAGE and completion is not None:
        import math
        target, start, tol = (completion[k] for k in ("target_rad","start_rad","tolerance_rad"))
        if angle_rad is None or not math.isfinite(angle_rad) or abs(target-start)<=tol:
            raise InvalidStageState("invalid recorded door target/readback")
        direction = 1 if target>start else -1
        return truth["open"] and direction*(angle_rad-target)>=-tol
    if stage_id == DOOR_OPEN_STAGE:
        return truth["open"] and fraction >= DOOR_OPEN_FRACTION
    if stage_id == DOOR_CLOSE_STAGE:
        return (not truth["open"] and fraction <= DOOR_CLOSED_FRACTION
                and truth["inside"] and not truth["held"])
    raise ValueError("not a door manipulation stage")


def rgb_fingerprints(observation):
    """Identify the actual camera buffers read at the restoration boundary."""
    import hashlib
    return {key: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for key, value in observation.items() if key.endswith('::rgb')}



def apply_door_condition(store, predicates, entry, condition):
    """Change only the microwave articulation before the first policy observation.

    Reject an unintended change to scene or robot pose, or other task truths.
    Open controls use the unchanged captured open state. This is a diagnostic
    intervention, not a claim of an expert-certified counterfactual.
    """
    from benchmarks.b1k2026.simulation.official_replay import pose_inventory, pose_errors
    if condition not in ('open', 'closed') or entry['source']['stage_id']!='task040_1967bff4ce71':
        raise InvalidStageState('unsupported door intervention')
    scene, robot = store.env.scene, store.robot
    microwave = predicates.objects['microwave']
    door = microwave.states[predicates.states[0]]
    before = store.observe(entry)
    pose_before = pose_inventory(scene, robot)
    joints_before = microwave.get_joint_positions().detach().cpu().tolist()
    if not before['open'] or not before['on_bar'] or before['held'] or before['inside'] or before['toggled_on'] or before['grasp_unknown']:
        raise InvalidStageState('intervention requires captured open-door grasp starting state')
    if condition == 'closed':
        if not door.set_value(False):
            raise InvalidStageState('native microwave close operation failed')
        for obj in scene.objects:
            obj.clear_states_cache()
    after = store.observe(entry)
    pose_after = pose_inventory(scene, robot)
    joints_after = microwave.get_joint_positions().detach().cpu().tolist()
    errors = pose_errors(pose_before, pose_after)
    # 5 mm max component displacement, 5e-3 rad robot-joint drift,
    # 5e-3 quaternion component difference. No other scene mutation allowed.
    if any(not 0 <= v <= 0.005 for v in errors.values()):
        raise InvalidStageState('door intervention changed robot or scene pose')
    if after['open'] != (condition=='open') or any(
            after[k]!=before[k] for k in before if k!='open'):
        raise InvalidStageState('door condition or independent task truths changed unexpectedly')
    if len(joints_before)!=len(joints_after) or not joints_before:
        raise InvalidStageState('missing microwave articulation readback')
    import math
    if not all(math.isfinite(x) for x in joints_before+joints_after):
        raise InvalidStageState('nonfinite microwave articulation')
    delta=max(abs(a-b) for a,b in zip(joints_before,joints_after))
    if condition=='closed' and delta < 0.01:
        raise InvalidStageState('closed door truth without articulation change')
    return dict(condition=condition,truth_before=before,truth_after=after,
        microwave_joint_before=joints_before,microwave_joint_after=joints_after,
        pose_errors=errors,pose_tolerance=0.005,expert_replay_verified=False)

class StageGripperIntervention:
    """One bounded open-gripper diagnostic, reset per independent stage unit.

    Empty-retry uses only measured finger openings, known stage, and the
    model's command. Oracle release additionally uses privileged native door
    angle/current microwave grasp; neither sends truth into policy input.
    """
    def __init__(self, config):
        from .stage_runner import validate_stage_gripper_intervention
        self.config = validate_stage_gripper_intervention(config)
        self.saw_open = False
        self.closed_streak = 0
        self.fired = False
        self.returned = False
        self.remaining = 0
        self.unknown_reported = False

    def decide(self, action, measurement):
        import math
        mode = self.config["mode"]
        fingers = measurement.get("right_fingers_m")
        measured = (isinstance(fingers, (list, tuple)) and len(fingers) == 2
                    and all(type(x) in (int, float) and math.isfinite(x) and -0.001 <= x <= 0.051 for x in fingers))
        width = sum(max(0., x) for x in fingers) if measured else None
        event = None
        request = float(action[22])
        angle = measurement.get("opened_angle_deg")
        held = measurement.get("microwave_held_right")
        available = measured and (mode != "oracle_release" or
            (type(angle) in (int, float) and math.isfinite(angle) and type(held) is bool))
        if not self.fired and available:
            if width > 0.02:
                self.saw_open = True
            if mode == "empty_retry":
                # Champion-like measured-empty candidate, not proof of grasp
                # failure. Never infer empty from unknown state. No GT gate.
                self.closed_streak = self.closed_streak + 1 if self.saw_open and width < 0.001 and request <= 0 else 0
                trigger = self.closed_streak >= 3
            else:
                # Explicit positive native grasp state, not proximity or an
                # angle alone. Leave an already normal model release alone.
                trigger = held is True and angle >= self.config["release_angle_deg"] and request <= 0
            if trigger:
                self.fired = True
                self.remaining = self.config["hold_ticks"]
        elif not self.fired:
            self.closed_streak = 0
            if not self.unknown_reported:
                self.unknown_reported = True
                event = dict(mode=mode, status="measurement_unknown", privileged_truth=mode == "oracle_release")
        if self.remaining:
            first = self.remaining == self.config["hold_ticks"]
            self.remaining -= 1
            result = action.clone()
            result[22] = 1.0
            event = dict(mode=mode, status="trigger" if first else "hold",
                privileged_truth=mode == "oracle_release", original_gripper=request,
                final_gripper=1.0, right_fingers_m=list(fingers) if measured else None,
                right_width_m=width, opened_angle_deg=angle, microwave_held_right=held,
                remaining_ticks=self.remaining)
            return result, event
        if self.fired and not self.returned:
            self.returned = True
            event = dict(mode=mode, status="return_model", privileged_truth=mode == "oracle_release",
                original_gripper=request, final_gripper=request, right_width_m=width,
                remaining_ticks=0)
        return action, event


class IsaacStageBackend:
    def __init__(self, evaluator, store, snapshots, predicates, *, task_prompt,
                 render, cancelled=lambda: False, record_event=lambda event, **data: None,
                 require_certified=True, video_stride=1):
        if evaluator.num_envs != 1 or not task_prompt:
            raise InvalidStageState('stage restore currently requires one isolated native environment')
        self.evaluator, self.store = evaluator, store
        self.snapshots, self.predicates = snapshots, predicates
        self.task_prompt, self.cancelled = task_prompt, cancelled
        self.record_event = record_event
        self.render = render
        self.require_certified = require_certified
        self.door_condition = None
        self.video_stride = max(1, int(video_stride))
        self.control_ticks = 0
        self.gripper_intervention = None
        self.gripper_intervention_receipts = []
        self.timing = {key: [0, 0.0] for key in ("observe", "infer", "step")}

    def configure_gripper_intervention(self, config):
        self.gripper_intervention = StageGripperIntervention(config) if config is not None else None
        self.gripper_intervention_receipts = []

    def _gripper_measurement(self):
        # Use the same verified 61-element native proprioception mapping as
        # the ordinary action-Mux post-step journal. Readback is never passed
        # to the model, and unknown fields never become false grasp evidence.
        import math
        result = {}
        robot = self.predicates.robot
        try:
            measured, _ = robot.get_proprioception()
            if measured.numel() == 61:
                fingers = measured.detach().cpu().reshape(-1)[49:51].tolist()
                if all(math.isfinite(x) and -0.001 <= x <= 0.051 for x in fingers):
                    result["right_fingers_m"] = fingers
        except (AttributeError, RuntimeError, ValueError, TypeError, KeyError):
            pass
        if self.gripper_intervention.config["mode"] == "oracle_release":
            try:
                from omnigibson.controllers.controller_base import IsGraspingState
                from .task40_predicates import read_candidate_grasps
                microwave = self.predicates.objects["microwave"]
                grasp = read_candidate_grasps(robot, microwave).get("right")
                result["microwave_held_right"] = (True if grasp == IsGraspingState.TRUE else
                    False if grasp == IsGraspingState.FALSE else None)
                reading = microwave_door_readback(microwave)
                result["opened_angle_deg"] = math.degrees(reading["fraction"] *
                    (reading["upper_rad"] - reading["lower_rad"]))
            except (ImportError, AttributeError, RuntimeError, ValueError, TypeError, KeyError):
                pass
        return result

    def _call(self, function, *args, **kwargs):
        if self.cancelled():
            raise KeyboardInterrupt('stage job paused')
        try:
            return function(*args, **kwargs)
        except InvalidStageState:
            raise
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.record_event('backend_error', error=str(exc))
            raise InvalidStageState('native stage backend: '+str(exc)) from exc

    def _timed(self, name, function):
        import time
        start = time.monotonic()
        try:
            return self._call(function)
        finally:
            row = self.timing[name]
            row[0] += 1
            row[1] += time.monotonic() - start

    def restore(self, state_ref):
        def restore():
            self.control_ticks = 0
            for row in self.timing.values():
                row[:] = [0, 0.0]
            entry = self.snapshots[state_ref]
            if entry['state_ref'] != state_ref or (self.require_certified and entry.get('restore_verified') is not True):
                raise InvalidStageState('unverified or mismatched native state reference')
            # Public env.reset clears task termination/counters only at a unit
            # boundary. The complete native physical state is restored after it.
            self.evaluator.env.reset()
            receipt = self.store.restore(entry)
            if hasattr(self.store,'refresh_predicates'):
                self.predicates=self.store.refresh_predicates(self.predicates)
            if self.door_condition is not None:
                receipt=dict(receipt,door_intervention=apply_door_condition(self.store,self.predicates,entry,self.door_condition))
                self.record_event('door_intervention',**receipt['door_intervention'])
            state = self.evaluator.instance_eval_states[0]
            for metric in state.metrics:
                metric.reset()
            before, _ = self.evaluator.env.get_obs()
            before_rgb = rgb_fingerprints(self.evaluator._preprocess_obs(before[0], state))
            # Native restore + physics-only stability checks do not refresh
            # renderer annotator buffers. Match the pinned evaluator's visual
            # refresh: render only, with no extra control or physics step.
            for _ in range(3):
                self.render()
            obs, _ = self.evaluator.env.get_obs()
            state.obs = self.evaluator._preprocess_obs(obs[0], state)
            self.record_event('observation_refresh', render_steps=3,
                before_rgb_sha256=before_rgb, after_rgb_sha256=rgb_fingerprints(state.obs))
            self.record_event('restored', state_ref=state_ref, receipt=receipt)
        return self._call(restore)

    def reset_policy(self, prompt):
        if prompt != self.task_prompt:
            raise InvalidStageState('only the frozen original task prompt is verified')
        def reset():
            result = self.evaluator.policy.reset()
            self.record_event('policy_reset', prompt=prompt)
            return result
        return self._call(reset)

    def change_prompt(self, prompt):
        raise InvalidStageState('native skill language/buffer switching not verified')

    def observe(self):
        return self._timed("observe", self.evaluator._batch_obs)

    def infer_chunk(self, observation, prompt):
        def infer():
            import torch
            if prompt != self.task_prompt:
                raise InvalidStageState('native policy prompt mismatch')
            actions = self.evaluator.policy.forward(obs=observation)
            if isinstance(actions, torch.Tensor) and actions.ndim == 1:
                actions = actions.unsqueeze(0)
            if (not isinstance(actions, torch.Tensor) or tuple(actions.shape) != (1, 23)
                    or not torch.isfinite(actions).all()):
                raise InvalidStageState('expected one finite native R1Pro control action')
            self.record_event('model_action', action=actions[0].detach().cpu().tolist())
            from benchmarks.b1k2026.inference.action_safety import clamp_position_targets
            actions, clipped = clamp_position_targets(actions)
            self.record_event('action_safety_gate', clipped_values=clipped,
                              action=actions[0].detach().cpu().tolist())
            # Query on each control tick; the official policy owns temporal
            # ensembling/history. Never replay an inferred chunk as extra ticks.
            return [actions[0]]
        return self._timed("infer", infer)

    def step(self, action):
        def step():
            import torch
            if tuple(action.shape) != (23,) or not torch.isfinite(action).all():
                raise InvalidStageState('invalid R1Pro action')
            from benchmarks.b1k2026.inference.action_safety import clamp_position_targets
            event = None
            if self.gripper_intervention is not None:
                if getattr(self, "active_stage", None) != DOOR_OPEN_STAGE:
                    raise InvalidStageState("stage gripper intervention outside independent door opening")
                action_for_step, event = self.gripper_intervention.decide(action, self._gripper_measurement())
            else:
                action_for_step = action
            safe_action, clipped = clamp_position_targets(action_for_step)
            self.record_event('action_safety_gate', clipped_values=clipped,
                              action=safe_action.detach().cpu().tolist())
            terminated, truncated, _ = self.evaluator._apply_actions(safe_action.unsqueeze(0), [0])
            state = self.evaluator.instance_eval_states[0]
            self.control_ticks += 1
            if event is not None:
                # This receipt is emitted only after the native apply returned.
                # The existing step event retains the complete actual action.
                post = self._gripper_measurement()
                event = dict(event, applied_tick=self.control_ticks,
                    native_step_returned=True, actual_gripper=float(safe_action[22]),
                    post_right_fingers_m=post.get("right_fingers_m"))
                self.gripper_intervention_receipts.append(event)
                self.record_event("stage_gripper_intervention", **event)
            if state.video_writer is not None and (self.control_ticks == 1 or self.control_ticks % self.video_stride == 0):
                self.evaluator._write_video(state)
            done = bool(terminated[0] or truncated[0])
            self.record_event('step', action=safe_action.detach().cpu().tolist(),
                              terminated=bool(terminated[0]), truncated=bool(truncated[0]))
            return done
        return self._timed("step", step)

    def navigation_window_readback(self, nav_ref):
        """Optional raw diagnostic readback; never supplied to policy/control."""
        def read():
            import math
            row = {}
            def observe(key,function):
                try:row[key]=function()
                except (AttributeError,ValueError,TypeError,KeyError,ImportError):
                    row[key]=None
            microwave=self.predicates.objects["microwave"]
            bag=self.predicates.objects["bag"]
            Open,Inside,_,ToggledOn=self.predicates.states
            try:
                from .task40_predicates import stage_goal
                truth=self.predicates.truth(nav_ref)
                row["strict_navigation"]=stage_goal(self.predicates.goals[nav_ref]["stage_id"],truth)
                row["held"]=truth["held"]
            except InvalidStageState as exc:
                if str(exc)!="unknown candidate-specific grasp truth":raise
                row["strict_navigation"]=row["held"]=None
            def state_bool(value):
                if type(value) is bool:return value
                if type(value).__module__=="numpy" and type(value).__name__ in ("bool","bool_"):return bool(value)
                return None
            observe("native_open",lambda:state_bool(microwave.states[Open].get_value()))
            observe("toggled_on",lambda:state_bool(microwave.states[ToggledOn].get_value()))
            observe("inside",lambda:state_bool(bag.states[Inside].get_value(microwave)))
            try:
                hinge=microwave_door_readback(microwave)
                row["raw_hinge_deg"]=math.degrees(hinge["angle_rad"])
                row["opening_deg"]=math.degrees(hinge["fraction"]*(hinge["upper_rad"]-hinge["lower_rad"]))
            except (InvalidStageState,AttributeError,ValueError,TypeError,KeyError,ImportError):
                row["raw_hinge_deg"]=row["opening_deg"]=None
            self.record_event("navigation_window_readback",**row)
            return row
        return self._call(read)

    def goal_hold_steps(self, stage, default):
        return max(default, DOOR_HOLD_TICKS) if stage["stage_id"] in (DOOR_OPEN_STAGE, DOOR_CLOSE_STAGE) else default

    def goal(self, goal_ref):
        def check():
            stage_id = self.predicates.goals[goal_ref]["stage_id"]
            if stage_id not in (DOOR_OPEN_STAGE, DOOR_CLOSE_STAGE):
                return self.predicates.goal(goal_ref)
            truth = self.predicates.truth(goal_ref)
            reading = microwave_door_readback(self.predicates.objects["microwave"])
            completion = self.predicates.goals[goal_ref].get("door_completion")
            if stage_id==DOOR_OPEN_STAGE and not completion:
                raise InvalidStageState("recorded opening endpoint calibration required")
            reached = door_goal(stage_id, truth, reading["fraction"],
                                angle_rad=reading["angle_rad"], completion=completion)
            self.record_event("door_goal_readback", stage_id=stage_id,
                              reached=reached,
                              threshold_rad=(completion["target_rad"]-(1 if completion["target_rad"]>completion["start_rad"] else -1)*completion["tolerance_rad"]) if completion else None,
                              threshold=DOOR_CLOSED_FRACTION if stage_id == DOOR_CLOSE_STAGE else None,
                              **reading)
            return reached
        return self._call(check)

    def precondition(self, stage):
        self.active_stage=stage["stage_id"]
        if self.door_condition is not None:
            def intervention_precondition():
                if stage['stage_id']!='task040_1967bff4ce71':
                    raise InvalidStageState('door intervention is restricted to grasp')
                truth=self.predicates.truth(stage['goal_ref'])
                return (truth['open']==(self.door_condition=='open') and truth['on_bar']
                        and not truth['held'] and not truth['inside'] and not truth['toggled_on'])
            return self._call(intervention_precondition)
        return self._call(self.predicates.precondition, stage)
