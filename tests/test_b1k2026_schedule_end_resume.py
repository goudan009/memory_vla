"""Regression tests for a completed early stop and original LR continuation."""
import unittest
from benchmarks.b1k2026.training.resume import (
    schedule_end_resume_available, schedule_resume_record, runtime_stop_step)
from benchmarks.b1k2026.training.budget import execution_budget


class ScheduleEndResumeTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(formal_training=True, optimizer_steps=20000,
                         request=dict(stop_after_steps=5000))
        self.state = dict(state="complete", worker_alive=False, step=5000)

    def test_completed_stage(self):
        self.assertTrue(schedule_end_resume_available(self.plan, self.state, 5000, 5000))
        self.assertEqual(runtime_stop_step(self.plan), 5000)
        record = schedule_resume_record(self.plan, 5000)
        self.assertEqual(record["checkpoint_steps"], [10000,15000,20000])
        self.assertEqual(record["scheduler_policy"], "retain-original")
        resumed = dict(self.plan, schedule_resume=record)
        self.assertEqual(runtime_stop_step(resumed), 20000)
        self.assertEqual(execution_budget(resumed)["max_steps"], 20000)
        self.assertEqual(self.plan["request"]["stop_after_steps"], 5000)
        self.assertFalse(schedule_end_resume_available(resumed, self.state, 5000, 5000))

    def test_fail_closed(self):
        for state in (dict(self.state, worker_alive=True),
                      dict(self.state,state="failed"),
                      dict(self.state, queue={"supervisor_alive":True})):
            self.assertFalse(schedule_end_resume_available(self.plan,state,5000,5000))
        self.assertFalse(schedule_end_resume_available(self.plan,self.state,5000,5001))
        self.assertFalse(schedule_end_resume_available(dict(self.plan,formal_training=False),self.state,5000,5000))
        self.assertFalse(schedule_end_resume_available(dict(self.plan,optimizer_steps=5000),self.state,5000,5000))
        with self.assertRaises(ValueError):
            runtime_stop_step(dict(self.plan, schedule_resume={"parent_step":5000,"stop_after_step":25000}))


if __name__ == "__main__":
    unittest.main()
