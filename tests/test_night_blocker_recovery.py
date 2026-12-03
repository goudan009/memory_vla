import unittest
from datetime import datetime, timedelta, timezone
from scripts import night_blocker_recovery as r


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 3, tzinfo=timezone.utc)
        self.rows = [dict(id='a', state='blocked', priority=0),
                     dict(id='b', state='ready', priority=1),
                     dict(id='c', state='blocked', priority=2)]
        self.journal = dict(plan_sha256='p')

    def pick(self, minutes=0):
        return r.select(self.rows, self.journal, 'p', self.now+timedelta(minutes=minutes))

    def claim(self, candidates, minutes=0):
        self.journal['blocker_diagnoses'] = r.claim(self.journal, 'p', candidates, self.now+timedelta(minutes=minutes))

    def test_legacy_blocker_diagnostic_only_independent_unchanged(self):
        picks, _ = self.pick()
        self.assertEqual([x['id'] for x in picks], ['a'])
        self.assertTrue(picks[0]['diagnostic_only'])
        self.assertEqual(self.rows[0]['state'], 'blocked')
        self.assertEqual(self.rows[1]['state'], 'ready')

    def test_one_attempt_per_plan_even_when_other_blocker_exists(self):
        self.claim(self.pick()[0])
        picks, hints = self.pick(60)
        self.assertFalse(picks)
        self.assertEqual(hints['a'], 'needs_repair_review')
        self.assertEqual(hints['c'], 'plan_diagnosis_budget_exhausted')

    def test_repair_signal_does_not_reset_plan_budget(self):
        self.claim(self.pick()[0])
        self.rows[0]['repair_signal'] = 'source-change'
        self.rows[0]['repair_evidence'] = ['local-test-receipt']
        picks, hints = self.pick(20)
        self.assertFalse(picks)
        self.assertEqual(hints['a'], 'needs_repair_review')

    def test_hard_blockers_never_selected(self):
        self.rows[0]['blocker_kind'] = 'identity'
        self.rows[2]['summary'] = 'receipt invalid: ValueError'
        picks, hints = self.pick()
        self.assertFalse(picks)
        self.assertEqual(hints, {'a':'needs_decision', 'c':'needs_decision'})

    def test_plan_change_isolated(self):
        self.claim(self.pick()[0])
        picks, _ = r.select(self.rows, self.journal, 'other', self.now)
        self.assertEqual(picks[0]['id'], 'a')

    def test_dependencies_not_bypassed(self):
        self.rows[0]['depends_on'] = ['b']
        self.assertEqual(self.pick()[0][0]['id'], 'c')

    def test_diagnostic_budget_is_bounded_across_the_whole_plan(self):
        self.rows = [dict(id=ident, state='blocked', priority=index)
                     for index, ident in enumerate(('a', 'c', 'd'))]
        candidates, _ = r.select(self.rows, self.journal, 'p', self.now)
        self.assertTrue(candidates)
        self.journal['blocker_diagnoses'] = r.claim(self.journal, 'p', candidates, self.now)
        candidates, hints = r.select(self.rows, self.journal, 'p', self.now+timedelta(minutes=40))
        self.assertFalse(candidates)
        self.assertEqual(hints['d'], 'plan_diagnosis_budget_exhausted')


if __name__ == '__main__':
    unittest.main()
