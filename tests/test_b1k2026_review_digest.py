import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from scripts.b1k2026_review_digest import joint_evidence, recommend, aggregate, digest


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


class ReviewDigestIntegrationTests(unittest.TestCase):
    """Exercise the CLI and native trace adapter, including evidence exclusions."""

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        pairs = dict(zip(range(3, 7), range(6, 10)))
        pairs.update(zip(range(7, 14), range(10, 24, 2)))
        pairs.update(zip(range(15, 22), range(11, 24, 2)))
        channels = []
        for i in range(23):
            group = 'torso' if 3 <= i < 7 else 'left_arm' if 7 <= i < 14 else 'right_arm' if 15 <= i < 22 else 'other'
            channels.append(dict(action_index=i, group=group,
                simulation_qpos_indices=[pairs[i]] if i in pairs else [],
                physical_unit='rad', sim_control='absolute joint position',
                physical_joints=[f'joint{i}'], joint_position_limits_rad=[-1., 1.]))
        self.mapping = self.root/'mapping.json'
        self.mapping.write_text(json.dumps(dict(action_channels=channels)))
        self.env = self.root/'env01'
        (self.env/'progress').mkdir(parents=True)
        (self.env/'videos').mkdir()
        self.record = dict(unit_id='u', valid=True, seed=42, attempt=1, attempt_index=1,
            steps=3, sequence_success=False, stages=[dict(stage_id='open')], video_ref='videos/u.mp4')
        self.index = dict(plan=dict(checkpoint_sha256='a'*64,
            units=[dict(unit_id='u', seed=42, attempt=1)]), records=[self.record])
        self.rows = [dict(event='unit_start', unit_id='u', seed=42, attempt=1,
            monotonic_s=0, checkpoint_sha256='a'*64),
            dict(event='restored', physical_state=dict(joint_positions=[0.]*28))]
        for tick in range(1, 4):
            self.rows.extend([
                dict(event='model_action', control_tick=tick-1, action=[2.]*23),
                dict(event='step', control_tick=tick, monotonic_s=tick, action=[2.]*23,
                    physical_state=dict(frame=tick, joint_positions=[1.]*28, joint_velocities=[0.]*28))])
        self.rows.append(dict(event='unit_stop', paused=False))
        self.trace = self.env/'progress/u.jsonl'
        # Only existence is tested here; real video readability is checked on existing evaluations.
        (self.env/'videos/u.mp4').touch()
        self.save()

    def save(self):
        (self.env/'stage_diagnostics.json').write_text(json.dumps(self.index))
        self.trace.write_text('\n'.join(map(json.dumps, self.rows)))

    def cli(self):
        return subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1]/'scripts/b1k2026_review_digest.py'),
            str(self.root), '--verified-mapping', str(self.mapping)], text=True, capture_output=True)

    def test_cli_reads_children_once_and_separates_invalid_records(self):
        self.index['records'].append(dict(self.record, unit_id='invalid', valid=False))
        self.save()
        # A merged parent is a summary, not a second population to count.
        (self.root/'stage_diagnostics.json').write_text(json.dumps(self.index))
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report['valid_records'], report['analyzed_records'], report['invalid_records']), (1, 1, 1))
        self.assertEqual(report['missing'], [])
        self.assertEqual(report['review_examples'][0]['video'], 'env01/videos/u.mp4')
        self.assertEqual(len(report['groups'][0]['joints']), 18)
        row = report['groups'][0]['joints'][0]
        self.assertEqual((row['samples'], row['command_outside_steps'], row['near_limit_at_overshoot_steps']), (3, 3, 3))
        self.assertEqual((row['raw_residual_mae_rad'], row['clipped_reference_mae_rad']), (1., 0.))

    def test_missing_trace_is_not_counted_as_clean_and_cli_fails(self):
        self.trace.unlink()
        result = self.cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report['valid_records'], report['analyzed_records']), (1, 0))
        self.assertEqual(len(report['missing']), 1)
        self.assertEqual(report['groups'], [])

    def test_checkpoint_and_seed_conflicts_are_excluded(self):
        for key, bad_value, message in [('checkpoint_sha256', 'b'*64, 'checkpoint identity mismatch'),
                                         ('seed', 99, 'seed mismatch')]:
            with self.subTest(key=key):
                original = self.rows[0][key]
                self.rows[0][key] = bad_value
                self.save()
                report = digest(self.root, self.mapping)
                self.assertEqual(report['analyzed_records'], 0)
                self.assertIn(message, report['missing'][0]['reason'])
                self.rows[0][key] = original

    def test_retry_uses_selected_attempt_and_missing_video_is_explicit(self):
        self.record.update(attempt_index=2)
        self.trace.rename(self.env/'progress/u-retry002.jsonl')
        self.trace = self.env/'progress/u-retry002.jsonl'
        self.record['video_ref'] = 'videos/missing.mp4'
        self.save()
        report = digest(self.root, self.mapping)
        self.assertEqual(report['units'][0]['id'], 'env01/u-retry002')
        self.assertIsNone(report['units'][0]['video'])
        self.assertEqual(report['review_examples'], [])


if __name__ == '__main__':
    unittest.main()
