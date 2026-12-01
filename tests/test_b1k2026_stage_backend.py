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
        predicates = SimpleNamespace(precondition=lambda stage: True,
            goal=lambda ref: calls.count('step') >= {'a': 2, 'b': 4}[ref])
        backend = IsaacStageBackend(evaluator,
            SimpleNamespace(restore=lambda entry: calls.append('restore')),
            {'snapshot': dict(state_ref='snapshot', restore_verified=True)},
            predicates, task_prompt='task')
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
        self.assertEqual([e for e, _ in events[:3]], ['restored', 'policy_reset', 'model_action'])
        predictions = [data['action'] for event, data in events if event == 'model_action']
        actual = [data['action'] for event, data in events if event == 'step']
        self.assertEqual(predictions, actual)
        self.assertEqual(len(actual), result['steps'])
        self.assertEqual(sum(event == 'restored' for event, _ in events), 1)
        self.assertEqual(sum(event == 'policy_reset' for event, _ in events), 1)
