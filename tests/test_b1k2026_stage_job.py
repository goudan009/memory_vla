import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.b1k2026.evaluation.stage_job import execute_stage_plan
from benchmarks.b1k2026.evaluation.workbench import stage_job_summary, v12_artifacts
from test_b1k2026_stage_runner import FixtureBackend


class StageJobTests(unittest.TestCase):
    def plan(self):
        return dict(protocol='diagnostic-stage-v1', units=[dict(unit_id='u1-attempt1-seed42',
            source_episode_id=8180, state_ref='native-state:bound', execution='independent',
            stages=[dict(stage_id='a', occurrence_id='a', goal_ref='a', prompt='task')],
            budgets={'a': 4}, hold_steps=1, seed=42, attempt=1)])

    def test_restart_preserves_terminal_units_and_native_scores(self):
        plan, starts, stops = self.plan(), [], []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            backend = FixtureBackend({'a': 2})
            kwargs = dict(initialize_unit=lambda unit: starts.append(unit['seed']),
                          finalize_unit=lambda unit: stops.append(unit['unit_id']))
            summary = execute_stage_plan(root, plan, backend, **kwargs)
            self.assertEqual(summary['remaining_units'], 0)
            self.assertEqual(execute_stage_plan(root, plan, backend, **kwargs), summary)
            self.assertEqual((starts, len(stops), backend.restores), ([42], 1, 1))
            self.assertFalse((root/'json').exists())
            self.assertIsNone(stage_job_summary(root, {}))
            job = dict(stage_protocol=plan['protocol'], stage_plan=plan)
            self.assertEqual(stage_job_summary(root, job), summary)
            self.assertNotIn('q_score', summary)
            self.assertNotIn('stage_diagnostics.json', [a['path'] for a in v12_artifacts(root)])
            (root/'job.json').write_text(json.dumps(job))
            self.assertIn('stage_diagnostics.json', [a['path'] for a in v12_artifacts(root)])

    def test_paused_unfinished_unit_is_not_published_and_plan_changes_rejected(self):
        plan = self.plan()
        with tempfile.TemporaryDirectory() as root:
            backend = FixtureBackend({'a': 2})
            def paused():
                raise KeyboardInterrupt('pause')
            backend.observe = paused
            stopped = []
            with self.assertRaises(KeyboardInterrupt):
                execute_stage_plan(root, plan, backend, initialize_unit=lambda _: None,
                                   finalize_unit=lambda _: stopped.append(True))
            self.assertEqual(stopped, [True])
            data = json.loads((Path(root)/'stage_diagnostics.json').read_text())
            self.assertEqual(data['records'], [])
            plan['units'][0]['seed'] = 43
            with self.assertRaisesRegex(ValueError, 'plan mismatch'):
                execute_stage_plan(root, plan, backend, initialize_unit=lambda _: None,
                                   finalize_unit=lambda _: None)

    def test_partial_initialization_failure_closes_native_owner(self):
        with tempfile.TemporaryDirectory() as root:
            closed = []
            def fail(_):
                raise RuntimeError('native writer setup failed')
            with self.assertRaisesRegex(RuntimeError, 'writer setup'):
                execute_stage_plan(root, self.plan(), FixtureBackend({'a': 2}),
                    initialize_unit=fail, finalize_unit=lambda _: closed.append(True))
            self.assertEqual(closed, [True])
            self.assertEqual(json.loads((Path(root)/'stage_diagnostics.json').read_text())['records'], [])

    def test_pause_between_units_resumes_only_remaining_with_fresh_backend(self):
        plan = self.plan()
        first = plan['units'][0]
        second = dict(first, unit_id='u2-attempt1-seed43', seed=43)
        plan['units'].append(second)
        starts, stops = [], []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = FixtureBackend({'a': 2})
            kwargs = dict(initialize_unit=lambda u: starts.append(u['unit_id']),
                          finalize_unit=lambda u: stops.append(u['unit_id']))
            summary = execute_stage_plan(root, plan, original,
                cancelled=lambda: bool(stops), **kwargs)
            self.assertEqual(summary['remaining_units'], 1)
            terminal = json.loads((root/'stage_diagnostics.json').read_text())['records'][0]
            resumed = FixtureBackend({'a': 2})
            summary = execute_stage_plan(root, plan, resumed, **kwargs)
            records = json.loads((root/'stage_diagnostics.json').read_text())['records']
            self.assertEqual(summary['remaining_units'], 0)
            self.assertEqual(records[0], terminal)
            self.assertEqual(starts, [first['unit_id'], second['unit_id']])
            self.assertEqual(stops, starts)
            self.assertEqual((original.restores, original.resets, original.ticks), (1, 1, 2))
            self.assertEqual((resumed.restores, resumed.resets, resumed.ticks), (1, 1, 2))
            self.assertEqual([r['steps'] for r in records], [2, 2])
