import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.plot_b1k2026_stage_actions import read_trace, record_identity


class StageActionTraceTests(unittest.TestCase):
    def test_legacy_identity_comes_from_matching_frozen_unit(self):
        legacy = dict(unit_id="u", steps=1)
        unit = dict(unit_id="u", seed=43, attempt=2)
        record = record_identity(legacy, {"u": unit})
        self.assertEqual((record["seed"], record["attempt"]), (43, 2))
        self.assertEqual(legacy, dict(unit_id="u", steps=1))
        with self.assertRaises(ValueError):
            record_identity(dict(legacy, seed=42), {"u": unit})
        with self.assertRaises(ValueError):
            record_identity(legacy, {})

    def test_tick_alignment_and_missing_step(self):
        record = dict(unit_id="u", seed=42, attempt=1, steps=1)
        state = dict(frame=1, joint_positions=[.3]*28, joint_velocities=[0.]*28)
        rows = [
            dict(event="unit_start", control_tick=0, monotonic_s=0, unit_id="u", seed=42, attempt=1),
            dict(event="restored", control_tick=0, physical_state=dict(joint_positions=[0.]*28)),
            dict(event="model_action", control_tick=0, action=[.1]*23),
            dict(event="step", control_tick=1, monotonic_s=2, action=[.2]*23, physical_state=state),
            dict(event="unit_stop", control_tick=1, paused=False),
        ]
        with TemporaryDirectory() as d:
            path = Path(d)/"u.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            data = read_trace(path, record)
            self.assertEqual(data["prediction"][0, 0], .1)
            self.assertEqual(data["command"][0, 0], .2)
            self.assertEqual(data["qpos"][0, 0], .3)
            # Legacy traces omit attempt; frozen identity has already supplied it.
            del rows[0]["attempt"]
            path.write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(read_trace(path, record)["tick"].tolist(), [1])
            rows[0]["attempt"] = 2
            path.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "attempt mismatch"):
                read_trace(path, record)
            rows[0]["attempt"] = 1
            rows[3]["control_tick"] = 2
            path.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaises(ValueError):
                read_trace(path, record)
