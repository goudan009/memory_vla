"""Stage runner adapter over the pinned, existing single-env BatchedEvaluator.

No simulator launch, policy replacement, private task-step mutation or official
result writer. A native restoration receipt and the original task prompt are
required. Multi-env stage restore and skill language remain unverified.
"""
from .stage_runner import InvalidStageState


class IsaacStageBackend:
    def __init__(self, evaluator, store, snapshots, predicates, *, task_prompt,
                 cancelled=lambda: False, record_event=lambda event, **data: None):
        if evaluator.num_envs != 1 or not task_prompt:
            raise InvalidStageState('stage restore currently requires one isolated native environment')
        self.evaluator, self.store = evaluator, store
        self.snapshots, self.predicates = snapshots, predicates
        self.task_prompt, self.cancelled = task_prompt, cancelled
        self.record_event = record_event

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

    def restore(self, state_ref):
        def restore():
            entry = self.snapshots[state_ref]
            if entry['state_ref'] != state_ref or entry.get('restore_verified') is not True:
                raise InvalidStageState('unverified or mismatched native state reference')
            # Public env.reset clears task termination/counters only at a unit
            # boundary. The complete native physical state is restored after it.
            self.evaluator.env.reset()
            receipt = self.store.restore(entry)
            if hasattr(self.store,'refresh_predicates'):
                self.predicates=self.store.refresh_predicates(self.predicates)
            state = self.evaluator.instance_eval_states[0]
            for metric in state.metrics:
                metric.reset()
            obs, _ = self.evaluator.env.get_obs()
            state.obs = self.evaluator._preprocess_obs(obs[0], state)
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
        return self._call(self.evaluator._batch_obs)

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
            # Query on each control tick; the official policy owns temporal
            # ensembling/history. Never replay an inferred chunk as extra ticks.
            return [actions[0]]
        return self._call(infer)

    def step(self, action):
        def step():
            import torch
            if tuple(action.shape) != (23,) or not torch.isfinite(action).all():
                raise InvalidStageState('invalid R1Pro action')
            terminated, truncated, _ = self.evaluator._apply_actions(action.unsqueeze(0), [0])
            state = self.evaluator.instance_eval_states[0]
            if state.video_writer is not None:
                self.evaluator._write_video(state)
            done = bool(terminated[0] or truncated[0])
            self.record_event('step', action=action.detach().cpu().tolist(),
                              terminated=bool(terminated[0]), truncated=bool(truncated[0]))
            return done
        return self._call(step)

    def goal(self, goal_ref):
        return self._call(self.predicates.goal, goal_ref)

    def precondition(self, stage):
        return self._call(self.predicates.precondition, stage)
