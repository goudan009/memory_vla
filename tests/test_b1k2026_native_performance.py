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

    def test_native_result_preserves_performance(self):
        from benchmarks.b1k2026.evaluation.progress import native_episode_metrics
        report={'schema':'native-wall-time-v1'}
        self.assertEqual(native_episode_metrics({'workbench':{'evaluation_performance':report}})['evaluation_performance'],report)
        self.assertIsNone(native_episode_metrics({})['evaluation_performance'])
