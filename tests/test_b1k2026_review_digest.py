import unittest
import numpy as np
from scripts.b1k2026_review_digest import joint_evidence, recommend, aggregate


class ReviewDigestTests(unittest.TestCase):
    def test_limit_clipping_separate_from_tracking(self):
        data = dict(prediction=np.array([[0.], [2.], [2.]]), command=np.array([[0.], [2.], [2.]]),
                    qpos=np.array([[0.], [1.], [1.]]), tick=np.arange(1, 4))
        row = joint_evidence(data, [(0, 0, 'right_arm', 'j')], {0: (-1., 1.)})[0]
        self.assertEqual(row['command_outside_steps'], 2)
        self.assertEqual(row['near_limit_at_overshoot_steps'], 2)
        self.assertEqual(row['peak_overshoot_tick'], 2)
        self.assertEqual(row['clipped_reference_mae_rad'], 0.)
        self.assertAlmostEqual(row['raw_residual_mae_rad'], 2/3)

    def test_single_step_not_classified_as_smooth(self):
        data = dict(prediction=np.zeros((1, 1)), command=np.zeros((1, 1)),
                    qpos=np.zeros((1, 1)), tick=np.array([1]))
        row = joint_evidence(data, [(0, 0, 'torso', 'j')], {0: (-1., 1.)})[0]
        self.assertIsNone(row['measured_second_diff_p95_rad'])
        self.assertIsNone(row['peak_overshoot_tick'])

    def test_prediction_command_distinct(self):
        data = dict(prediction=np.array([[2.]]), command=np.array([[1.]]),
                    qpos=np.array([[1.]]), tick=np.array([1]))
        row = joint_evidence(data, [(0, 0, 'torso', 'j')], {0: (-1., 1.)})[0]
        self.assertEqual(row['prediction_outside_steps'], 1)
        self.assertEqual(row['command_outside_steps'], 0)
        self.assertEqual(row['prediction_command_max_rad'], 1.)

    def test_aggregate_separates_stages_and_checkpoints(self):
        def make(ident, stage, checkpoint, command):
            c = np.array(command, dtype=float).reshape(-1, 1)
            data = dict(prediction=c, command=c, qpos=np.clip(c, -1, 1), tick=np.arange(1, len(c)+1))
            return dict(id=ident, stage=stage, checkpoint_sha256=checkpoint, success=False,
                        joints=joint_evidence(data, [(0, 0, 'right_arm', 'j')], {0: (-1., 1.)}))
        groups = aggregate([make('a', 'open', 'x', [2., 2.]), make('b', 'open', 'x', [0.]),
                            make('c', 'close', 'x', [0.]), make('d', 'open', 'y', [0.])])
        self.assertEqual(len(groups), 3)
        row = next(g for g in groups if g['checkpoint_sha256']=='x' and g['stage']=='open')['joints'][0]
        self.assertEqual((row['affected_units'], row['analyzed_units'], row['samples']), (1, 2, 3))
        self.assertAlmostEqual(row['raw_residual_mae_rad'], 2/3)
        self.assertEqual(row['peak_unit'], 'a')
        self.assertIsNone(row['median_unit_measured_second_diff_p95_rad'])

    def test_examples_unique_bounded_and_existing(self):
        units = [dict(id=str(i), seed=i, stage=str(i%2), success=i==2,
                      video=f'{i}.mp4' if i!=0 else None, joints=[dict(max_overshoot_rad=i)]) for i in range(10)]
        examples = recommend(units)
        self.assertEqual(len(examples), 6)
        self.assertEqual(len({x['id'] for x in examples}), 6)
        self.assertNotIn('0', {x['id'] for x in examples})
        self.assertIn('2', {x['id'] for x in examples})
        self.assertEqual(recommend([], 6), [])


if __name__ == '__main__':
    unittest.main()
