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

    def test_cooldown_and_other_blocker(self):
        self.claim(self.pick()[0])
        picks, hints = self.pick(1)
        self.assertEqual(hints['a'], 'diagnosis_cooldown')
        self.assertEqual(picks[0]['id'], 'c')

    def test_bounded_attempts_and_verified_signal(self):
        self.claim(self.pick()[0])
        self.claim(self.pick(10)[0], 10)
        self.assertEqual(self.pick(20)[1]['a'], 'needs_repair_review')
        self.rows[0]['repair_signal'] = 'source-change'
        self.assertEqual(self.pick(20)[1]['a'], 'needs_repair_review')
        self.rows[0]['repair_evidence'] = ['local-test-receipt']
        self.assertEqual(self.pick(20)[0][0]['id'], 'a')
        self.claim(self.pick(20)[0], 20)
        self.claim(self.pick(30)[0], 30)
        self.rows[0]['repair_signal'] = 'another-source-change'
        self.assertEqual(self.pick(40)[1]['a'], 'needs_repair_review')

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
        for minute in (0, 10, 20, 30):
            candidates, _ = r.select(self.rows, self.journal, 'p', self.now+timedelta(minutes=minute))
            self.assertTrue(candidates)
            self.journal['blocker_diagnoses'] = r.claim(
                self.journal, 'p', candidates, self.now+timedelta(minutes=minute))
        candidates, hints = r.select(self.rows, self.journal, 'p', self.now+timedelta(minutes=40))
        self.assertFalse(candidates)
        self.assertEqual(hints['d'], 'plan_diagnosis_budget_exhausted')


if __name__ == '__main__':
    unittest.main()
