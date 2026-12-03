"""CPU-only plan/receipt/supervisor regressions; no real Agent or GPU launch."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from scripts import night_coordinator as c


class NightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.now = datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc)
        self.path = self.root/'plan.json'
        self.plan = dict(mode='night', plan_id='night-test',
                         approval=dict(status='approved', scope='fixture'),
                         valid_until=(self.now+timedelta(hours=2)).isoformat(),
                         nodes=[dict(id='a', title='A', after=[], priority=0, acceptance='A'),
                                dict(id='b', title='B', after=['a'], acceptance='B'),
                                dict(id='c', title='C', after=[], acceptance='C')])
        c.atomic(self.path, self.plan)
        self.plan, self.digest = c.load_plan(self.path)
        self.directory = self.root/'outputs/shared/night-coordinator/night-test'

    def mark(self, ident, state, **extra):
        c.atomic(self.directory/'receipts'/f'{ident}.json',
                 dict(plan_sha256=self.digest, node_id=ident, state=state,
                      summary='fixture', **extra))

    def states(self, now=None):
        return {r['id']:r['state'] for r in
                c.view(self.plan, self.digest, self.directory, now or self.now)}

    def test_local_blocker_does_not_block_independent_node(self):
        self.mark('a', 'blocked')
        self.assertEqual(self.states(), {'a':'blocked','b':'waiting_dependency','c':'ready'})

    def test_resource_wait_rechecks_after_due_time(self):
        self.mark('a', 'waiting', retry_at=(self.now+timedelta(minutes=5)).isoformat())
        self.assertEqual(self.states()['a'], 'waiting')
        self.assertEqual(self.states(self.now+timedelta(minutes=5))['a'], 'ready')

    def test_evidence_required_before_dependent_node(self):
        self.mark('a', 'complete')
        self.assertEqual(self.states()['a'], 'blocked')
        self.assertEqual(self.states()['b'], 'waiting_dependency')
        self.mark('a', 'complete', evidence=['real-fixture'])
        self.assertEqual(self.states()['b'], 'ready')

    def test_deadline_never_invokes_agent(self):
        with patch.object(c, 'utcnow', return_value=self.now+timedelta(hours=3)), \
                patch.object(c.subprocess, 'run') as run:
            self.assertEqual(c.tick(self.root, self.path, None), 0)
            run.assert_not_called()
        self.assertEqual(self.states(self.now+timedelta(hours=3))['c'], 'expired')

    def test_missing_agent_config_explicit(self):
        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run') as run:
            self.assertEqual(c.tick(self.root, self.path, None), 1)
            run.assert_not_called()
        row = json.loads((self.root/'reports/training/night-test/status.json').read_text())
        self.assertEqual(row['coordinator'], 'agent_command_not_configured')

    def test_agent_failure_reconciles_before_normal_dispatch(self):
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=60))
        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run', side_effect=[
                    SimpleNamespace(returncode=1), SimpleNamespace(returncode=0),
                    SimpleNamespace(returncode=0)]) as run:
            self.assertEqual(c.tick(self.root, self.path, config), 1)
            self.assertEqual(c.tick(self.root, self.path, config), 0)
            self.assertIn('不允许本轮提交任何新GPU操作', run.call_args.kwargs['input'])
            self.assertEqual(c.tick(self.root, self.path, config), 0)
            self.assertNotIn('恢复巡检：', run.call_args.kwargs['input'])

    def config(self, **extra):
        path = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(path, dict(argv=['fixture-agent'], timeout_seconds=60, **extra))
        return path

    def test_healthy_running_is_silent_for_half_hour(self):
        self.mark('a', 'running', job_ids=['job-a'])
        self.mark('c', 'complete', evidence=['fixture'])
        config = self.config()
        with patch.object(c.subprocess, 'run') as run, patch.object(c, 'observe_running') as observe:
            for minute in range(0, 31, 3):
                observe.return_value = {'job-a': dict(state='running', step=minute+1)}
                with patch.object(c, 'utcnow', return_value=self.now+timedelta(minutes=minute)):
                    self.assertEqual(c.tick(self.root, self.path, config), 0)
            run.assert_not_called()

    def test_terminal_event_wakes_once_and_not_claimed_complete(self):
        self.mark('a', 'running', job_ids=['job-a'])
        self.mark('c', 'complete', evidence=['fixture'])
        config = self.config()
        with patch.object(c.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run, \
                patch.object(c, 'observe_running', return_value={'job-a': dict(state='complete')}):
            for minute in (0, 3, 6):
                with patch.object(c, 'utcnow', return_value=self.now+timedelta(minutes=minute)):
                    self.assertEqual(c.tick(self.root, self.path, config), 0)
            self.assertEqual(run.call_count, 1)
        self.assertEqual(self.states()['a'], 'running')
        self.assertEqual(self.states()['b'], 'waiting_dependency')

    def test_blocker_diagnosis_is_bounded_and_requires_repair_evidence(self):
        self.mark('a', 'blocked', blocker_kind='engineering')
        self.mark('c', 'complete', evidence=['fixture'])
        config = self.config()
        proof = self.root/'recovery-proof.json'
        proof.write_text('{"local_test": "passed"}')
        with patch.object(c.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run:
            with patch.object(c, 'utcnow', return_value=self.now):
                self.assertEqual(c.tick(self.root, self.path, config), 0)
                self.assertIn('diagnostic_only', run.call_args.kwargs['input'])
            self.mark('a', 'ready')
            with patch.object(c, 'utcnow', return_value=self.now+timedelta(minutes=3)):
                self.assertEqual(c.tick(self.root, self.path, config), 0)
            self.assertEqual(run.call_count, 1)
            self.mark('a', 'ready', repair_signal='verified-fix', repair_evidence=['recovery-proof.json'],
                      recovery_evidence=['recovery-proof.json'])
            with patch.object(c, 'utcnow', return_value=self.now+timedelta(minutes=6)):
                self.assertEqual(c.tick(self.root, self.path, config), 0)
            self.assertEqual(run.call_count, 2)

    def test_plan_agent_budget_survives_process_restarts(self):
        self.mark('c', 'complete', evidence=['fixture'])
        config = self.config(max_agent_calls=1)
        with patch.object(c.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run:
            with patch.object(c, 'utcnow', return_value=self.now):
                self.assertEqual(c.tick(self.root, self.path, config), 0)
            self.mark('a', 'complete', evidence=['fixture'])
            with patch.object(c, 'utcnow', return_value=self.now+timedelta(minutes=3)):
                self.assertEqual(c.tick(self.root, self.path, config), 0)
            self.assertEqual(run.call_count, 1)
        report = json.loads((self.root/'reports/training/night-test/status.json').read_text())
        self.assertEqual(report['coordinator'], 'agent_budget_exhausted')

    def test_read_only_jobs_rejects_unexpected_payload(self):
        import io
        with patch.object(c, 'build_opener') as opener:
            opener.return_value.open.return_value = io.StringIO('[]')
            with self.assertRaises(ValueError):
                c.get_jobs('launch/jobs', benchmark='b1k2026')

    def test_invalid_job_id_list_is_blocked(self):
        self.mark('a', 'running', job_ids='not-a-list')
        self.assertEqual(self.states()['a'], 'blocked')
        self.assertEqual(self.states()['b'], 'waiting_dependency')

    def test_unknown_job_does_not_unlock_dependency(self):
        self.mark('a', 'running', job_ids=['job-a'])
        self.mark('c', 'complete', evidence=['fixture'])
        config = self.config()
        with patch.object(c.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run, \
                patch.object(c, 'observe_running', return_value={}), \
                patch.object(c, 'utcnow', return_value=self.now):
            self.assertEqual(c.tick(self.root, self.path, config), 0)
            self.assertIn('unknown', run.call_args.kwargs['input'])
        self.assertEqual(self.states()['b'], 'waiting_dependency')

    def test_all_blocked_gets_one_diagnostic_and_persists_budget(self):
        self.mark('a', 'blocked')
        self.mark('c', 'blocked')
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=60))
        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run',
                             return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(c.tick(self.root, self.path, config), 0)
        prompt = run.call_args.kwargs['input']
        self.assertIn('诊断专用节点', prompt)
        self.assertIn('"id": "a"', prompt)
        self.assertNotIn('"id": "c"', prompt)
        journal = json.loads((self.directory/'invocation.json').read_text())
        self.assertEqual(journal['blocker_diagnoses']['a']['total'], 1)
        self.assertEqual(self.states()['a'], 'blocked')
        self.assertEqual(self.states()['c'], 'blocked')

    def test_independent_ready_node_takes_precedence_over_blocked_diagnosis(self):
        self.mark('a', 'blocked')
        self.mark('c', 'ready')
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=60))
        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run',
                             return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(c.tick(self.root, self.path, config), 0)
        prompt = run.call_args.kwargs['input']
        self.assertNotIn('诊断专用节点', prompt)
        self.assertNotIn('"id": "a"', prompt)
        self.assertIn('本轮节点：[', prompt)
        self.assertIn('"id": "c"', prompt)

    def test_manual_blocker_is_not_sent_for_diagnosis(self):
        self.mark('a', 'blocked', blocker_kind='manual')
        self.mark('c', 'blocked', blocker_kind='identity')
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=60))
        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run') as run:
            self.assertEqual(c.tick(self.root, self.path, config), 0)
            run.assert_not_called()
        journal = self.directory/'invocation.json'
        self.assertEqual(json.loads(journal.read_text())['agent_calls'], 0)

    def test_interrupted_patrol_reconciles_without_charging_another_diagnosis(self):
        self.mark('a', 'blocked')
        self.mark('c', 'blocked')
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=60))
        history = {'a': dict(signal='initial', attempts=1, total=1,
                             last_at=(self.now-timedelta(minutes=20)).isoformat())}
        c.atomic(self.directory/'invocation.json', dict(
            state='failed', plan_sha256=self.digest, recovery_attempts=0,
            blocker_diagnoses=history))
        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run',
                             return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(c.tick(self.root, self.path, config), 0)
        prompt = run.call_args.kwargs['input']
        self.assertIn('恢复巡检：', prompt)
        self.assertNotIn('诊断专用节点', prompt)
        journal = json.loads((self.directory/'invocation.json').read_text())
        self.assertEqual(journal['blocker_diagnoses'], history)

    def test_unselected_blocker_cannot_be_started_during_another_diagnosis(self):
        self.mark('a', 'blocked')
        self.mark('c', 'blocked')
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=60))

        def agent(*args, **kwargs):
            self.mark('c', 'running', job_ids=['unexpected-job'],
                      recovery_evidence=['tests/test_night_coordinator.py'])
            return SimpleNamespace(returncode=0)

        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run', side_effect=agent):
            self.assertEqual(c.tick(self.root, self.path, config), 0)
        receipt = json.loads((self.directory/'receipts/c.json').read_text())
        self.assertEqual(receipt['state'], 'blocked')
        self.assertIn('recovery_evidence', receipt['summary'])

    def test_removed_blocked_receipt_is_restored_instead_of_becoming_ready(self):
        self.mark('a', 'blocked')
        self.mark('c', 'complete', evidence=['fixture'])
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=60))

        def agent(*args, **kwargs):
            (self.directory/'receipts/a.json').unlink()
            return SimpleNamespace(returncode=0)

        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run', side_effect=agent):
            self.assertEqual(c.tick(self.root, self.path, config), 0)
        self.assertEqual(self.states()['a'], 'blocked')
        receipt = json.loads((self.directory/'receipts/a.json').read_text())
        self.assertIn('recovery_evidence', receipt['summary'])

    def test_diagnostic_can_only_release_its_blocker_to_ready(self):
        self.mark('a', 'blocked')
        self.mark('c', 'complete', evidence=['fixture'])
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=60))

        def agent(*args, **kwargs):
            self.mark('a', 'running', job_ids=['unexpected-job'],
                      recovery_evidence=['tests/test_night_coordinator.py'])
            return SimpleNamespace(returncode=0)

        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run', side_effect=agent):
            self.assertEqual(c.tick(self.root, self.path, config), 0)
        receipt = json.loads((self.directory/'receipts/a.json').read_text())
        self.assertEqual(receipt['state'], 'blocked')

    def test_blocked_promotion_without_recovery_evidence_is_rejected(self):
        self.mark('a', 'blocked')
        self.mark('c', 'complete', evidence=['fixture'])
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=60))

        def agent(*args, **kwargs):
            self.mark('a', 'ready')
            return SimpleNamespace(returncode=0)

        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run', side_effect=agent):
            self.assertEqual(c.tick(self.root, self.path, config), 0)
        receipt = json.loads((self.directory/'receipts/a.json').read_text())
        self.assertEqual(receipt['state'], 'blocked')
        self.assertIn('recovery_evidence', receipt.get('summary', ''))

    def test_missing_local_recovery_artifact_cannot_unlock_blocked_node(self):
        self.mark('a', 'blocked')
        self.mark('c', 'complete', evidence=['fixture'])
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=60))

        def agent(*args, **kwargs):
            self.mark('a', 'ready', repair_signal='fix-v1',
                      recovery_evidence=['reports/training/missing-repair-proof.json'])
            return SimpleNamespace(returncode=0)

        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run', side_effect=agent):
            self.assertEqual(c.tick(self.root, self.path, config), 0)
        self.assertEqual(self.states()['a'], 'blocked')
        receipt = json.loads((self.directory/'receipts/a.json').read_text())
        self.assertIn('recovery_evidence', receipt.get('summary', ''))

    def test_verified_diagnostic_only_promotes_to_ready(self):
        self.mark('a', 'blocked')
        self.mark('c', 'complete', evidence=['fixture'])
        proof = self.root/'reports/training/night-test/recovery.md'
        proof.parent.mkdir(parents=True)
        proof.write_text('local targeted test and deployment evidence')
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=60))

        def agent(*args, **kwargs):
            self.mark('a', 'ready', repair_signal='local-fix-v1',
                      repair_evidence=[str(proof.relative_to(self.root))],
                      recovery_evidence=[str(proof.relative_to(self.root))])
            return SimpleNamespace(returncode=0)

        with patch.object(c, 'utcnow', return_value=self.now), \
                patch.object(c.subprocess, 'run', side_effect=agent):
            self.assertEqual(c.tick(self.root, self.path, config), 0)
        self.assertEqual(self.states()['a'], 'ready')

    def test_standalone_diagnosis_does_not_consume_final_execution_slot(self):
        self.mark('a', 'blocked')
        self.mark('c', 'complete', evidence=['fixture'])
        config = self.config(max_agent_calls=1)
        with patch.object(c, 'utcnow', return_value=self.now), patch.object(c.subprocess, 'run') as run:
            self.assertEqual(c.tick(self.root, self.path, config), 0)
            run.assert_not_called()

    def test_standalone_diagnosis_has_five_minute_timeout_and_no_repeat(self):
        self.mark('a', 'blocked')
        self.mark('c', 'complete', evidence=['fixture'])
        config = self.root/'outputs/shared/night-coordinator/agent.json'
        c.atomic(config, dict(argv=['fixture-agent'], timeout_seconds=900))
        with patch.object(c.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run:
            with patch.object(c, 'utcnow', return_value=self.now):
                self.assertEqual(c.tick(self.root, self.path, config), 0)
            self.assertEqual(run.call_args.kwargs['timeout'], 300)
            with patch.object(c, 'utcnow', return_value=self.now+timedelta(minutes=45)):
                self.assertEqual(c.tick(self.root, self.path, config), 0)
            self.assertEqual(run.call_count, 1)

    def test_unapproved_and_cyclic_plan_rejected(self):
        self.plan['nodes'][0]['after'] = ['b']
        c.atomic(self.path, self.plan)
        with self.assertRaisesRegex(ValueError, 'cyclic'):
            c.load_plan(self.path)
        self.plan['approval']['status'] = 'draft'
        c.atomic(self.path, self.plan)
        with self.assertRaisesRegex(ValueError, 'approved'):
            c.load_plan(self.path)


if __name__ == '__main__':
    unittest.main()
