"""Display metrics from existing goal-status info; official Q scoring is untouched."""
import json
from pathlib import Path
import time
from .legacy_progress import LegacyProgress

TIMEOUT_MULTIPLIER = 1.5
PROGRESS_DEFINITION = 'ever_satisfied_task_conditions_v1'


class TaskProgressMetric:
    """Duck-types the native metric interface, one instance per logical environment."""

    def __init__(self, env_accessor, state, output, rollout, human_steps, *, capture_motion=False,
                 native_diagnostics=None, initial_scene_valid=None):
        self.env_accessor = env_accessor
        self.episode = state
        self.output = Path(output)
        self.rollout = rollout
        self.human_steps = human_steps
        self.legacy = LegacyProgress(env_accessor)
        self.capture_motion=capture_motion
        self.native_diagnostics=native_diagnostics
        self.initial_scene_valid=initial_scene_valid
        self.native_journal=None
        self.native_masks=None
        self.motion=None
        self.full_tactile=None
        self.full_tactile_error=None
        self.performance=None

    def _close_native_masks(self):
        if self.native_masks is not None:
            try:self.native_masks.close()
            except Exception:pass
            self.native_masks=None

    def reset(self, env=None):
        self._close_native_masks()
        if self.native_journal is not None:
            try:self.native_journal.finish()
            except Exception:pass
        self.native_journal=None
        if self.native_diagnostics:
            try:
                from .native_diagnostic_client import Journal
                cfg=self.native_diagnostics
                self.native_journal=Journal(self.output,cfg['job_id'],
                    f'full-i{int(self.episode.instance_id)}-r{int(self.rollout())}',1,
                    cfg['checkpoint_sha256'],cfg['configuration'])
                # Full-task evaluation must not mutate the live render graph.
                # Instance/semantic annotators are reserved for isolated,
                # explicitly requested stage/target-mask diagnostic runs.
                # Keep native requests, RGB observations, motion and other
                # diagnostics; do not fabricate unavailable target evidence.
                def full_task_mask_unavailable(_request):
                    raise RuntimeError("full-task target masks disabled: renderer isolation")
                self.native_journal.mask_capture=full_task_mask_unavailable
            except Exception as error:
                print('NATIVE_DIAGNOSTIC_JOURNAL_UNAVAILABLE '+type(error).__name__,flush=True)
        task = self.env_accessor.shared_env.task
        self.labels = list(task.activity_natural_language_goal_conditions)
        from .task40_contact_spec import DoorOperation
        self.contact_operation = DoorOperation()
        self.legacy.reset()
        self.ever = set()
        self.current = None
        self.steps = 0
        self.started = time.monotonic()
        self.termination_reason = None
        self.action_clock = None
        if self.capture_motion:
            try:
                import math
                import omnigibson as og
                dt = float(og.sim.get_sim_step_dt())
                if math.isfinite(dt) and .001 <= dt <= 1.0:
                    self.action_clock = dict(source="omnigibson_sim_step_dt", seconds_per_tick=dt)
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
                pass
        self.max_steps = task._termination_config.get('max_steps')
        self.timeline = f'progress/{self.episode.instance_id}_{self.rollout()}.jsonl'
        self.last_event = None
        if self.motion is not None and self.motion.stream is not None:
            self.motion.abort(RuntimeError("reset before terminal receipt"))
        self.motion=None
        if self.full_tactile is not None and self.full_tactile.stream is not None:
            try:self.full_tactile.abort("reset before terminal receipt")
            except OSError:pass
        self.full_tactile=None
        self.full_tactile_error=None
        if self.capture_motion:
            try:
                from .full_task_tactile import FullTaskTactile
                self.full_tactile=FullTaskTactile(self.output,self.episode.instance_id,self.rollout())
            except Exception as error:
                self.full_tactile_error=f"{type(error).__name__}: {error}"[:240]
        if self.capture_motion:
            try:
                from .common_motion import MotionRecorder
                self.motion=MotionRecorder(self.output,self.episode.instance_id,self.rollout())
            except Exception as error:
                print(f'COMMON_MOTION_UNAVAILABLE {error}',flush=True)

    def snapshot(self):
        total = len(self.labels)
        return dict(
            task_progress=100 * len(self.ever) / total if total and self.current is not None else None,
            current_task_progress=100 * len(self.current) / total if total and self.current is not None else None,
            task_conditions=[dict(id=i, label=str(label), satisfied=i in self.current,
                                  ever_satisfied=i in self.ever) for i, label in enumerate(self.labels)]
                            if self.current is not None else [],
            task_progress_definition=PROGRESS_DEFINITION,
            **self.legacy.snapshot(),
            action_steps=self.steps, duration_s=time.monotonic() - self.started,
            termination_reason=self.termination_reason,
            evaluation_protocol=dict(timeout_multiplier=TIMEOUT_MULTIPLIER, max_steps=self.max_steps,
                                     human_demo_mean_steps=self.human_steps),
            progress_timeline=self.timeline, action_clock=self.action_clock,
        )

    def step(self, env=None, action=None, obs=None, reward=None, terminated=None, truncated=None, info=None):
        profile = self.performance() if self.performance is not None else None
        if profile is None:
            return self._step_impl(env, action, obs, reward, terminated, truncated, info)
        with profile.measure('workbench_diagnostic_metric'):
            return self._step_impl(env, action, obs, reward, terminated, truncated, info)

    def _step_impl(self, env, action, obs, reward, terminated, truncated, info):
        self.steps += 1
        self.legacy.step()
        # This is the already-executed native metric action. Read robot state
        # only; never issue a new simulation step, mutate action or affect Q.
        if self.motion is not None and self.motion.stream is not None:
            try:
                robot=getattr(self.env_accessor,"robot",None)
                if robot is None:
                    # Preserve actual commands even if this accessor version
                    # has no verified logical-environment robot property.
                    self.motion.record(self.steps,action)
                else:
                    pose=None
                    eef={}
                    try:pose=robot.get_position_orientation()
                    except (AttributeError,RuntimeError,ValueError):pass
                    try:eef={str(arm):robot.get_eef_position(arm) for arm in robot.arm_names}
                    except (AttributeError,RuntimeError,ValueError):pass
                    spatial=None
                    try:
                        from .spatial_truth import (robot_spatial,task40_targets,
                            task40_scope_objects,task40_interaction,runtime_joint_names,recorded_robot_contacts)
                        spatial=robot_spatial(robot)
                        if self.motion.steps==0:
                            names=runtime_joint_names(robot)
                            if names is not None:spatial["joint_names"]=names
                        objects=task40_scope_objects(self.env_accessor)
                        if objects is not None:
                            spatial["targets"]=task40_targets(getattr(robot,"scene",None),objects=objects)
                            spatial["task40_interaction"]=task40_interaction(robot,objects,self.legacy)
                            if self.steps==1 or self.steps%6==0:spatial["contacts"]=recorded_robot_contacts(
                                robot,targets=spatial.get("targets"),eef_poses=spatial.get("eef_poses"),
                                stage=self.contact_operation.stage if self.contact_operation.tick == self.steps-1 else None)
                            self.contact_operation.observe(self.steps,
                                (self.legacy.current or {}).get("robot_near_microwave"),
                                spatial["task40_interaction"],(self.action_clock or {}).get("seconds_per_tick"))
                    except Exception:pass
                    self.motion.record(self.steps,action,robot.get_joint_positions(),robot.get_joint_velocities(),robot_pose=pose,eef_world=eef,spatial_truth=spatial)
            except Exception as error:
                self.motion.abort(error)
        goal = (info or {}).get('done', {}).get('goal_status')
        if goal is not None and self.labels:
            self.current = {int(i) for i in goal['satisfied']}
            self.ever.update(self.current)
        if getattr(self.env_accessor, 'success', False):
            self.termination_reason = 'success'
        elif truncated:
            self.termination_reason = 'timeout'
        elif terminated:
            self.termination_reason = 'terminated'
        # Sample the same post-action robot pose and control tick, without
        # injecting policy observations or stepping/resetting the simulator.
        if self.full_tactile is not None and self.full_tactile.stream is not None:
            try:
                self.full_tactile.sample(self.steps,getattr(self.env_accessor,"robot",None),
                                         terminal=self.termination_reason is not None)
            except Exception as error:
                try:self.full_tactile.abort(error)
                except OSError:pass
        # Record transitions, including lost conditions, rather than thousands of identical frames.
        event_key = (tuple(sorted(self.current)) if self.current is not None else None, self.termination_reason,
                     self.legacy.status, tuple((self.legacy.current or {}).items()))
        if event_key != self.last_event:
            self.last_event = event_key
            path = self.output / self.timeline
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(self.snapshot(), ensure_ascii=False) + '\n')
            except OSError as error:
                print(f'TASK_PROGRESS_WRITE_ERROR path={path} error={error}', flush=True)

    def aggregate(self, env=None):
        self._close_native_masks()
        snapshot=self.snapshot()
        if self.initial_scene_valid is not None:
            initialized = self.initial_scene_valid()
            terminal_valid = self.termination_reason in ('success', 'timeout') and self.steps > 0
            snapshot['valid'] = bool(initialized is True and terminal_valid)
            snapshot['validity_reason'] = (
                'valid_terminal_and_initial_scene' if snapshot['valid'] else
                'invalid_initial_scene' if initialized is not True else
                'invalid_execution_termination')
        if self.motion is not None:
            receipt=self.motion.finish(self.steps)
            if receipt:snapshot["common_motion"]=receipt
            elif self.motion.error:snapshot["common_motion_error"]=self.motion.error
        if self.full_tactile is not None:
            # Some native terminal paths do not pass a terminal flag to the
            # metric's step. Sample the last state in place, before reset.
            if self.steps > self.full_tactile.last and self.full_tactile.stream is not None:
                try:self.full_tactile.sample(self.steps,getattr(self.env_accessor,"robot",None),terminal=True)
                except Exception as error:
                    try:self.full_tactile.abort(error)
                    except OSError:pass
            tactile=self.full_tactile.finish(self.steps)
            if tactile:snapshot["full_task_tactile"]=tactile
            elif self.full_tactile.error:snapshot["full_task_tactile_error"]=self.full_tactile.error
        elif self.full_tactile_error:snapshot["full_task_tactile_error"]=self.full_tactile_error
        if self.native_journal is not None:
            try:snapshot['native_capture_journal']=self.native_journal.finish()
            except Exception:pass
        profile = self.performance() if self.performance is not None else None
        if profile is not None:
            snapshot['evaluation_performance'] = profile.snapshot()
        return {'workbench':snapshot}


def native_episode_metrics(result, *, validity=None):
    """Keep native efficiency fields and explicit missing values for legacy episodes."""
    extra = result.get('workbench') or {}
    episode_validity = extra.get('valid', result.get('valid'))
    if not isinstance(episode_validity, bool) and isinstance(validity, bool):
        episode_validity = validity
    return dict(instance_id=result.get('instance_id'), rollout_id=result.get('rollout_id'),
                **({'seed': result['seed']} if 'seed' in result else {}),
                valid=episode_validity,
                steps=result.get('steps'), success=result.get('success'),
                q_score=(result.get('q_score') or {}).get('final'),
                time=result.get('time'), agent_distance=result.get('agent_distance'),
                normalized_agent_distance=result.get('normalized_agent_distance'),
                **{key: extra.get(key) for key in (
                    'task_progress', 'current_task_progress', 'task_progress_definition',
                    'task_conditions', 'duration_s', 'termination_reason', 'evaluation_protocol',
                    'progress_timeline', 'legacy_task_progress', 'legacy_task_progress_definition',
                    'legacy_task_progress_source', 'legacy_task_progress_status',
                    'legacy_task_progress_error', 'legacy_task_checks', 'evaluation_performance')})


def derive_task40_validity(result, episode_directory):
    """Evidence-only compatibility for Task40 episodes written before valid existed.

    This reads immutable native output and initialization receipts; it never edits
    an episode or promotes an unknown attempt without a matching passed reset.
    """
    if isinstance(result.get('valid'), bool):
        return result['valid']
    workbench = result.get('workbench')
    if not isinstance(workbench, dict):
        return None
    if isinstance(workbench.get('valid'), bool):
        return workbench['valid']
    reason = workbench.get('termination_reason')
    steps = result.get('steps')
    if reason not in ('success', 'timeout') or type(steps) is not int or steps <= 0:
        return False
    if (reason == 'success') != (result.get('success') is True):
        return False
    instance = result.get('instance_id')
    rollout = result.get('rollout_id')
    if type(instance) is not int or type(rollout) is not int:
        return None
    receipt_path = Path(episode_directory) / 'initial-scene-checks.jsonl'
    try:
        receipts = [json.loads(line) for line in receipt_path.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return None
    rollout_receipt = any(
        row.get('event') == 'rollout' and row.get('rollout_id') == rollout
        and instance in row.get('instance_ids', []) for row in receipts)
    if not rollout_receipt:
        return None
    checks = [check for row in receipts if row.get('event') == 'initial_scene'
              and row.get('rollout_id') == rollout
              for check in row.get('checks', []) if check.get('instance_id') == instance]
    if not checks:
        return None
    return any(check.get('passed') is True for check in checks)
