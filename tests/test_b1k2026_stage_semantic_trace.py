import unittest
from benchmarks.b1k2026.simulation.semantic_trace import boundary_frames


class SemanticTraceTest(unittest.TestCase):
    def test_replay_boundaries(self):
        rows=[dict(start_action_index=10,end_action_index_exclusive=20),
              dict(start_action_index=25,end_action_index_exclusive=40)]
        self.assertEqual(boundary_frames(rows,30),{0,10,20,25,30})
        self.assertEqual(boundary_frames(rows,40),{0,10,20,25,40})
