import math
import unittest
from benchmarks.b1k2026.simulation.official_failure_trace import navigation_errors, trace_plan
from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS


class FailureTraceTests(unittest.TestCase):
    def test_wrapped_yaw_and_xy(self):
        pose=dict(position=[3.,4.,0.],quaternion=[0.,0.,math.sin(-3.13/2),math.cos(-3.13/2)])
        result=navigation_errors(pose,dict(xy=[0.,0.],yaw=3.13))
        self.assertAlmostEqual(result['position_error_m'],5.)
        self.assertAlmostEqual(result['yaw_error_rad'],2*math.pi-6.26)

    def test_exact_stage_order_and_no_overlap(self):
        rows=[dict(stage_id=s,start_action_index=10*i,end_action_index_exclusive=10*i+8)
            for i,s in enumerate(STAGE_IDS)]
        self.assertEqual(trace_plan(list(reversed(rows))),rows)
        with self.assertRaises(ValueError):
            trace_plan(rows[:-1])
        rows[1]['start_action_index']=3
        with self.assertRaises(ValueError):
            trace_plan(rows)
