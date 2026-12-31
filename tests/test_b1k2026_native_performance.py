import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks.b1k2026.evaluation.performance import RolloutPerformance


class NativePerformanceTests(unittest.TestCase):
    def test_inclusive_timing_and_exception(self):
        tick = [0.]
        profile = RolloutPerformance(clock=lambda:tick[0])
        with profile.measure('native_step'):
            tick[0] += 1
            with profile.measure('policy'):
                tick[0] += 2
            tick[0] += 1
        with self.assertRaises(ValueError):
            with profile.measure('policy'):
                tick[0] += 1
                raise ValueError()
        report = profile.snapshot()
        self.assertEqual(report['scopes']['native_step']['total_s'],4)
        self.assertEqual(report['scopes']['policy']['calls'],2)
        self.assertEqual(report['scopes']['policy']['total_s'],3)
        self.assertEqual(report['elapsed_wall_s'],5)

    def test_wrapping_does_not_add_policy_or_sim_steps(self):
        from benchmarks.b1k2026.evaluation import evaluator as e
        calls=[]
        class Policy:
            def forward(self, obs):
                calls.append('policy')
                return 'action'
        class Native:
            def __init__(self):
                self.policy=Policy()
                self.instance_eval_states=[SimpleNamespace(
                    obs={'task_id':SimpleNamespace(item=lambda:40)},instance_id=1,metrics=[])]
                self.robot_camera_names={}
            def _batch_obs(self):
                calls.append('batch')
                return 'obs'
            def _apply_actions(self, action, active):
                calls.append(('apply',action))
                return 'done'
            def _step_fn(self, active):
                return self._apply_actions(self.policy.forward(self._batch_obs()),active)
            def _write_video(self,state):
                calls.append('video')
            def run(self, instances, **kwargs):
                for _ in range(3):
                    self._step_fn([0])
                    self._write_video(self.instance_eval_states[0])
                return 'native_result'
        publisher=Mock()
        publisher.requested.return_value=False
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0'}), \
                patch.object(e,'PreviewPublisher',return_value=publisher),patch('builtins.print') as printer:
            e.configure_recording(Native,steps_per_frame=2,seed=42,seed_stride=1,
                seed_everything=Mock(),output=Path('/tmp/eval'))
            native=Native()
            original=native.policy.forward
            self.assertEqual(native.run([1],rollout_id=0),'native_result')
            self.assertEqual(native.policy.forward,original)
        self.assertEqual(calls.count('policy'),3)
        self.assertEqual(calls.count('batch'),3)
        self.assertEqual(calls.count(('apply','action')),3)
        self.assertEqual(calls.count('video'),2)
        report=json.loads(printer.call_args.args[0].split(' ',1)[1])
        self.assertEqual(report['batch_steps'],3)
        self.assertEqual(report['scopes']['policy_forward_including_transport']['calls'],3)
        self.assertEqual(report['scopes']['apply_actions_sim_render_metrics']['calls'],3)
        self.assertEqual(report['scopes']['video_write']['calls'],2)
        self.assertTrue(report['final'])
        publisher.close.assert_called_once()

    def test_native_startup_reset_retry_and_first_step_keep_original_order(self):
        from benchmarks.b1k2026.evaluation import evaluator as e, full_scene_protocol as scene
        tick = [0.]
        calls = []
        class Env:
            def reset(self):
                calls.append('reset')
                tick[0] += 4
        class Policy:
            def reset(self):
                calls.append('policy_reset')
                tick[0] += 2
            def forward(self):
                calls.append('policy')
                tick[0] += 3
        class Native:
            def __init__(self):
                self.env = self.load_env()
                self.policy = self.load_policy()
                self.instance_eval_states = [SimpleNamespace(
                    obs={'task_id': SimpleNamespace(item=lambda: 40)}, instance_id=301, metrics=[])]
            def load_env(self):
                calls.append('import')
                tick[0] += 6
                return Env()
            def load_policy(self):
                calls.append('connect')
                tick[0] += 2
                return Policy()
            def _load_instance_state(self, *_args):
                calls.append('restore')
                tick[0] += 2
            def _settle_and_finalize(self, _env_indices):
                calls.append('settle')
                tick[0] += 1
            def load_batch(self, indices):
                self._load_instance_state(indices[0], self.instance_eval_states[0])
                self._settle_and_finalize([0])
                obs = self.env.reset()
                self.policy.reset()
                return obs
            def _step_fn(self, _active):
                self.policy.forward()
                calls.append('action')
                tick[0] += 5
            def _write_video(self, _state):
                pass
            def run(self, instances, **_kwargs):
                self.load_batch({0: instances[0]})
                self._step_fn([0])
                self._step_fn([0])
        publisher = Mock()
        publisher.requested.return_value = False
        inspected = Mock(side_effect=[{'passed': False}, {'passed': True}, {'passed': True}])
        new_profile = lambda: RolloutPerformance(clock=lambda: tick[0])
        with patch.object(e, 'RolloutPerformance', new_profile), \
                patch.object(e, 'PreviewPublisher', return_value=publisher), \
                patch.object(scene, 'restore_clean_kitchens'), patch.object(scene, 'inspect_initial_scene', inspected), \
                patch.object(scene, 'append_receipt'), patch('builtins.print') as printer:
            e.configure_recording(Native, steps_per_frame=24, seed=42, seed_stride=1,
                seed_everything=Mock(), output=Path('/tmp/eval'), public_task40_ids=(301, 302),
                startup_profile=new_profile())
            native = Native()
            native.run([301], rollout_id=0)
            native.run([301], rollout_id=1)
            inspected.side_effect = None
            inspected.return_value = {'passed': False}
            with self.assertRaisesRegex(RuntimeError, 'invalid official Task40 initial scene'):
                native.run([301], rollout_id=2)
            self.assertNotIn('reset', vars(native.env))
            self.assertEqual(native.policy.reset.__func__, Policy.reset)
        self.assertEqual(calls[:21], ['import', 'connect', 'restore', 'settle', 'reset',
            'restore', 'settle', 'reset', 'policy_reset', 'policy', 'action', 'policy', 'action',
            'restore', 'settle', 'reset', 'policy_reset', 'policy', 'action', 'policy', 'action'])
        self.assertEqual(calls[21:], ['restore', 'settle', 'reset'] * 3)
        first, later, refused = (json.loads(call.args[0].split(' ', 1)[1]) for call in printer.call_args_list)
        self.assertEqual(first['startup']['scopes']['cold_environment_creation']['total_s'], 6)
        self.assertEqual(first['startup']['scopes']['policy_initialization']['total_s'], 2)
        self.assertEqual(first['scopes']['batch_instance_setup']['total_s'], 16)
        self.assertEqual(first['scopes']['policy_reset_including_transport']['total_s'], 2)
        self.assertEqual(first['scopes']['environment_reset']['calls'], 2)
        self.assertEqual(first['scopes']['environment_reset']['total_s'], 8)
        self.assertEqual(first['scopes']['instance_state_load']['total_s'], 4)
        self.assertEqual(first['scopes']['physics_settle_and_finalize']['total_s'], 2)
        self.assertEqual(first['scopes']['first_policy_forward_including_transport']['total_s'], 3)
        self.assertEqual(first['scopes']['first_native_step']['total_s'], 8)
        self.assertEqual(first['scopes']['native_step']['calls'], 2)
        self.assertEqual(first['milestones_wall_s']['first_native_step_completed'], 24)
        self.assertNotIn('startup', later)
        self.assertEqual(later['scopes']['environment_reset']['calls'], 1)
        self.assertEqual(refused['batch_steps'], 0)
        self.assertNotIn('milestones_wall_s', refused)
        self.assertNotIn('first_native_step', refused['scopes'])

    def test_native_result_preserves_performance(self):
        from benchmarks.b1k2026.evaluation.progress import native_episode_metrics
        report={'schema':'native-wall-time-v1'}
        self.assertEqual(native_episode_metrics({'workbench':{'evaluation_performance':report}})['evaluation_performance'],report)
        self.assertIsNone(native_episode_metrics({})['evaluation_performance'])
