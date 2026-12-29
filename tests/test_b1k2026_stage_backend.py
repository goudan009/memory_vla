import unittest
from types import SimpleNamespace

from benchmarks.b1k2026.evaluation.isaac_stage_backend import IsaacStageBackend
from benchmarks.b1k2026.evaluation.stage_runner import run_stage_unit
from test_b1k2026_stage_runner import unit

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'native torch required; no simulator is launched')
class IsaacBackendContractTests(unittest.TestCase):
    def backend(self):
        calls = []
        state = SimpleNamespace(obs=None, metrics=[], video_writer=None)
        def apply(actions, indices):
            self.assertEqual(tuple(actions.shape), (1, 23))
            self.assertEqual(indices, [0])
            calls.append('step')
            return [False], [False], {}
        evaluator = SimpleNamespace(num_envs=1, instance_eval_states=[state],
            env=SimpleNamespace(reset=lambda: calls.append('reset'),
                                get_obs=lambda: ([{'camera': 1}], {})),
            _preprocess_obs=lambda observation, state: observation,
            _batch_obs=lambda: state.obs, _apply_actions=apply,
            policy=SimpleNamespace(reset=lambda: calls.append('policy_reset'),
                forward=lambda obs: (calls.append('infer') or torch.zeros(1, 23))))
        predicates = SimpleNamespace(goals={"a": {"stage_id": "a"}, "b": {"stage_id": "b"}},
            precondition=lambda stage: True,
            goal=lambda ref: calls.count('step') >= {'a': 2, 'b': 4}[ref])
        backend = IsaacStageBackend(evaluator,
            SimpleNamespace(restore=lambda entry: calls.append('restore')),
            {'snapshot': dict(state_ref='snapshot', restore_verified=True)},
            predicates, task_prompt='task', render=lambda: calls.append('render'))
        return backend, calls

    def test_native_control_tick_and_continuous_state(self):
        backend, calls = self.backend()
        result = run_stage_unit(unit(), backend, execution='continuous', budgets={'a': 4, 'b': 4})
        self.assertTrue(result['sequence_success'])
        self.assertEqual(calls.count('step'), 4)
        self.assertEqual(calls.count('infer'), 4)
        self.assertEqual(calls.count('restore'), 1)
        self.assertEqual(calls.count('reset'), 1)
        self.assertEqual(calls.count('policy_reset'), 1)

    def test_restore_refreshes_visual_buffers_before_first_policy_observation(self):
        backend, calls = self.backend()
        view = {'pixel': 0, 'renders': 0}
        def render():
            view['renders'] += 1
            if view['renders'] == 3:
                view['pixel'] = 1
        backend.render = render
        events = []
        backend.record_event = lambda event, **data: events.append((event, data))
        backend.evaluator.env.get_obs = lambda: ([{'camera': view['pixel'],
            'robot::head::rgb': torch.full((2, 2, 3), view['pixel'], dtype=torch.uint8)}], {})
        backend.restore('snapshot')
        self.assertEqual(backend.observe()['camera'], 1)
        self.assertEqual(view['renders'], 3)
        self.assertEqual(calls.count('step'), 0)
        refresh = next(data for event, data in events if event == 'observation_refresh')
        self.assertNotEqual(refresh['before_rgb_sha256'], refresh['after_rgb_sha256'])

    def test_refresh_fingerprints_use_native_preprocessed_nested_observation(self):
        backend, calls = self.backend()
        view = {'pixel': 0}
        backend.render = lambda: view.update(pixel=1)
        backend.evaluator.env.get_obs = lambda: ([{'robot': {'head': {
            'rgb': torch.full((2, 2, 3), view['pixel'], dtype=torch.uint8)}}}], {})
        processed = []
        def preprocess(observation, state):
            # Match the pinned evaluator: get_obs is nested, _preprocess_obs
            # returns the official flatten_obs_dict camera keys.
            processed.append(observation)
            return {'robot::head::rgb': observation['robot']['head']['rgb']}
        backend.evaluator._preprocess_obs = preprocess
        events = []
        backend.record_event = lambda event, **data: events.append((event, data))
        backend.restore('snapshot')
        refresh = next(data for event, data in events if event == 'observation_refresh')
        self.assertEqual(set(refresh['before_rgb_sha256']), {'robot::head::rgb'})
        self.assertEqual(set(refresh['after_rgb_sha256']), {'robot::head::rgb'})
        self.assertNotEqual(refresh['before_rgb_sha256'], refresh['after_rgb_sha256'])
        self.assertEqual(len(processed), 2)
        self.assertEqual(backend.observe()['robot::head::rgb'][0, 0, 0].item(), 1)
        self.assertEqual(calls.count('step'), 0)

    def test_transport_and_unverified_restore_are_invalid(self):
        backend, calls = self.backend()
        backend.evaluator.policy.forward = lambda obs: torch.full((1, 23), float('nan'))
        result = run_stage_unit(unit(), backend, execution='continuous', budgets={'a': 4, 'b': 4})
        self.assertFalse(result['valid'])
        self.assertEqual(calls.count('step'), 0)
        backend.snapshots['snapshot']['restore_verified'] = False
        result = run_stage_unit(unit(), backend, execution='continuous', budgets={'a': 4, 'b': 4})
        self.assertFalse(result['valid'])
        self.assertIn('unverified', result['invalid_reason'])

    def test_evidence_records_reset_and_actual_model_control(self):
        backend, calls = self.backend()
        events = []
        backend.record_event = lambda event, **data: events.append((event, data))
        result = run_stage_unit(unit(), backend, execution='continuous', budgets={'a': 4, 'b': 4})
        self.assertTrue(result['sequence_success'])
        self.assertEqual([e for e, _ in events[:4]],
            ['observation_refresh', 'restored', 'policy_reset', 'model_action'])
        predictions = [data['action'] for event, data in events if event == 'model_action']
        actual = [data['action'] for event, data in events if event == 'step']
        self.assertEqual(predictions, actual)
        self.assertEqual(len(actual), result['steps'])
        self.assertEqual(sum(event == 'restored' for event, _ in events), 1)
        self.assertEqual(sum(event == 'policy_reset' for event, _ in events), 1)


    def test_one_shot_oracle_requires_current_grasp_and_closed_model(self):
        from benchmarks.b1k2026.evaluation.isaac_stage_backend import StageGripperIntervention
        ctl = StageGripperIntervention(dict(mode="oracle_release", hold_ticks=3, release_angle_deg=25))
        action = torch.arange(23, dtype=torch.float64); action[22] = -1
        for sample in ({"right_fingers_m":[.01,.001],"opened_angle_deg":30,"microwave_held_right":False},
                       {"right_fingers_m":[.01,.001],"opened_angle_deg":22,"microwave_held_right":True},
                       {"right_fingers_m":[.01,.001],"opened_angle_deg":30,"microwave_held_right":None}):
            out, _ = ctl.decide(action, sample); self.assertIs(out, action)
        grasp = dict(right_fingers_m=[.01,.001], opened_angle_deg=26, microwave_held_right=True)
        natural = action.clone(); natural[22] = 1
        out, event = ctl.decide(natural, grasp); self.assertIs(out, natural); self.assertIsNone(event)
        for i in range(3):
            out, event = ctl.decide(action, grasp)
            self.assertEqual(event["status"], "trigger" if i == 0 else "hold")
            self.assertTrue(event["privileged_truth"]); self.assertEqual(float(out[22]), 1)
            self.assertTrue(torch.equal(out[:22], action[:22]))
            self.assertEqual(float(action[22]), -1)
        out, event = ctl.decide(action, grasp); self.assertIs(out, action); self.assertEqual(event["status"],"return_model")

    def test_empty_retry_uses_width_only_after_open_and_stable_close(self):
        from benchmarks.b1k2026.evaluation.isaac_stage_backend import StageGripperIntervention
        ctl = StageGripperIntervention(dict(mode="empty_retry", hold_ticks=2))
        action = torch.zeros(23); action[22] = -1
        empty = dict(right_fingers_m=[.0003,.0004])
        for _ in range(5): self.assertIs(ctl.decide(action, empty)[0], action)
        self.assertIs(ctl.decide(action, dict(right_fingers_m=[.03,.03]))[0], action)
        for _ in range(2): self.assertIs(ctl.decide(action, empty)[0], action)
        self.assertIs(ctl.decide(action, {})[0], action)  # unknown resets close streak
        for _ in range(2): self.assertIs(ctl.decide(action, empty)[0], action)
        out, event = ctl.decide(action, empty)
        self.assertEqual(float(out[22]), 1); self.assertFalse(event["privileged_truth"])
        self.assertEqual(event["status"], "trigger")
        self.assertEqual(float(ctl.decide(action, empty)[0][22]), 1)
        for _ in range(5): self.assertIs(ctl.decide(action, empty)[0], action)

    def test_intervention_applied_receipt_follows_native_actuation_and_gate(self):
        from benchmarks.b1k2026.evaluation.isaac_stage_backend import DOOR_OPEN_STAGE
        backend, calls = self.backend()
        backend.active_stage = DOOR_OPEN_STAGE
        backend.configure_gripper_intervention(dict(mode="oracle_release", hold_ticks=2, release_angle_deg=25))
        backend._gripper_measurement = lambda:dict(right_fingers_m=[.01,.001], opened_angle_deg=26,
                                                  microwave_held_right=True)
        events, issued = [], []
        backend.record_event = lambda event, **data:events.append((event, data))
        def apply(actions, indices):
            issued.append(actions.clone()); self.assertFalse(any(e[0] == "stage_gripper_intervention" for e in events))
            return [False], [False], {}
        backend.evaluator._apply_actions = apply
        action = torch.zeros(23); action[3] = 99; action[22] = -1
        backend.step(action)
        self.assertEqual(float(issued[0][0,22]), 1)
        self.assertLess(float(issued[0][0,3]), 2)
        receipt = next(d for e,d in events if e == "stage_gripper_intervention")
        self.assertEqual(receipt["applied_tick"], 1)
        self.assertTrue(receipt["native_step_returned"])
        self.assertEqual(receipt["actual_gripper"], 1)
        self.assertEqual(receipt["post_right_fingers_m"], [.01,.001])
        self.assertEqual(backend.gripper_intervention_receipts, [receipt])
        self.assertEqual(next(d for e,d in events if e == "step")["action"], issued[0][0].tolist())
        backend.configure_gripper_intervention(None)
        events.clear(); backend.step(action)
        self.assertEqual(float(issued[-1][0,22]), -1)
        self.assertFalse(any(e == "stage_gripper_intervention" for e,_ in events))
