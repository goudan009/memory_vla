"""CPU-only tests of fixed seed panels and verified application prefixes."""
import copy
import unittest

from benchmarks.b1k2026.evaluation.full_scene_protocol import (
    PAIRED_TASK40_INSTANCE_IDS, paired_task40_instances,
)
from benchmarks.b1k2026.evaluation.screening_splits import paired_seed_table
from workbench.artifacts.failure_timeline import (
    compare_action_mux_prefix, compare_episode_action_mux_prefix,
)


def receipts(length=3, connection="left"):
    groups = ("base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper")
    return [dict(event="action_mux_applied", connection_id=connection,
                 tick=tick, applied_tick=tick, control_tick=tick,
                 source=dict.fromkeys(groups, "MODEL"),
                 a_final=[float(tick)] * 23, applied_action=[float(tick)] * 23,
                 q_actual=[float(tick)] * 61, measured_q_actual=[float(tick + 1)] * 61)
            for tick in range(1, length + 1)]


class PrefixTests(unittest.TestCase):
    def test_same_prefix_different_connection_and_post_gate_motion(self):
        left, right = receipts(), receipts(connection="right")
        right[2]["applied_action"][0] = 99.0
        right[2]["source"]["base"] = "CODE"
        result = compare_action_mux_prefix(left, right, activate_at_tick=3)
        self.assertTrue(result["paired"])
        self.assertEqual(result["compared_ticks"], 2)

    def test_wire_tick_offset_is_connection_global_not_episode_control_tick(self):
        left, right = receipts(), receipts(connection="right")
        for offset, rows in ((100, left), (200, right)):
            for row in rows:
                row["tick"] += offset
                row["applied_tick"] += offset
        self.assertTrue(compare_action_mux_prefix(left, right, activate_at_tick=3)["paired"])
        right[1]["tick"] += 1
        right[1]["applied_tick"] += 1
        self.assertFalse(compare_action_mux_prefix(left, right, activate_at_tick=3)["paired"])

    def test_each_actual_field_catches_pre_gate_divergence(self):
        for field in ("applied_action", "q_actual", "measured_q_actual"):
            with self.subTest(field=field):
                left, right = receipts(), receipts(connection="right")
                right[1][field][0] = 2.001
                if field == "applied_action":
                    right[1]["a_final"][0] = 2.001
                result = compare_action_mux_prefix(left, right, activate_at_tick=3)
                self.assertFalse(result["paired"])
                self.assertEqual(result["reason"], "prefix_diverged")
                self.assertEqual(result["first_unpaired_tick"], 2)
                self.assertEqual(result["compared_ticks"], 1)
                self.assertEqual(result["field"], field)

    def test_server_action_cannot_substitute_for_missing_applied_action(self):
        left, right = receipts(), receipts(connection="right")
        del right[0]["applied_action"]
        result = compare_action_mux_prefix(left, right, activate_at_tick=3)
        self.assertFalse(result["paired"])
        self.assertEqual(result["field"], "applied_action")

    def test_receipt_must_match_final_action(self):
        left, right = receipts(), receipts(connection="right")
        right[1]["applied_action"][0] += 0.01
        outcome = compare_action_mux_prefix(left, right, activate_at_tick=3)
        self.assertFalse(outcome["paired"])
        self.assertEqual(outcome["reason"], "applied_action_differs_from_server_final")

    def test_nonfinite_state_or_wrong_width_rejected(self):
        for bad in ([float('nan')] * 61, [0.] * 60):
            left, right = receipts(), receipts(connection="right")
            right[0]["q_actual"] = bad
            self.assertFalse(compare_action_mux_prefix(left, right, activate_at_tick=3)["paired"])

    def test_missing_duplicate_reordered_mismatched_session_not_a_pair(self):
        base = receipts(connection="right")
        broken_session = copy.deepcopy(base)
        broken_session[1]["connection_id"] = "other"
        broken_ack = copy.deepcopy(base)
        broken_ack[1]["applied_tick"] = 5
        early_code = copy.deepcopy(base)
        early_code[1]["source"]["base"] = "CODE"
        for bad in (None, [], base[:1], base[::2], [base[0], base[0], base[1]],
                    list(reversed(base)), broken_session, broken_ack, early_code):
            with self.subTest(bad=bad):
                self.assertFalse(compare_action_mux_prefix(receipts(), bad, activate_at_tick=3)["paired"])

    def test_signed_zero_distinct_and_empty_prefix_not_proof(self):
        left, right = receipts(), receipts(connection="right")
        left[0]["applied_action"][0] = left[0]["a_final"][0] = 0.
        right[0]["applied_action"][0] = right[0]["a_final"][0] = -0.
        self.assertFalse(compare_action_mux_prefix(left, right, activate_at_tick=3)["paired"])
        self.assertFalse(compare_action_mux_prefix([], [], activate_at_tick=1)["paired"])
        with self.assertRaises(ValueError):
            compare_action_mux_prefix([], [], activate_at_tick=True)

    def test_existing_diagnostics_entry_uses_exact_alignment_only(self):
        def data(connection, status):
            return dict(action_mux=dict(status=status, records=receipts(connection=connection)))
        exact = "exact_server_client_alignment"
        left = data("left", exact)
        self.assertTrue(compare_episode_action_mux_prefix(left, data("right", exact), activate_at_tick=3)["paired"])
        self.assertFalse(compare_episode_action_mux_prefix(left, data("right", "client_applied_server_log_unavailable"), activate_at_tick=3)["paired"])


class SplitTests(unittest.TestCase):
    def test_frozen_tables_are_disjoint_and_valid_on_real_protocol(self):
        screening = paired_seed_table("screening")
        heldout = paired_seed_table("held_out")
        self.assertEqual(screening, {str(i): 760000 + i for i in range(301, 311)})
        self.assertEqual(heldout, {str(i): 960000 + i for i in range(301, 311)})
        self.assertTrue(set(screening.values()).isdisjoint(heldout.values()))
        self.assertEqual(len(set(screening.values())), 10)
        self.assertEqual(len(set(heldout.values())), 10)
        for mapping in (screening, heldout):
            selected, validated = paired_task40_instances(tuple(range(301, 321)), mapping)
            self.assertEqual(selected, PAIRED_TASK40_INSTANCE_IDS)
            self.assertEqual(validated, mapping)
        screening['301'] = heldout['301']
        self.assertEqual(paired_seed_table('screening')['301'], 760301)
        with self.assertRaises(ValueError):
            paired_seed_table('typo')
