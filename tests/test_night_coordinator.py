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
