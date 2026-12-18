"""CPU contract for Task40 feedback. Synthetic axes are not physics evidence."""
import json
import math
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from benchmarks.b1k2026.evaluation import recovery_controller as rc


def model_fixture():
    # Exercise the parser and both chains without mounting native assets.
    xml = ET.Element("robot")
    for side, start in (("left", 4), ("right", 11)):
        parent = "base_link" if side == "left" else "link3"
        for i in [*(range(4) if side == "left" else []), *range(start, start+7)]:
            joint = ET.SubElement(xml, "joint", name=rc.NAMES[i], type="revolute")
            ET.SubElement(joint, "parent", link=parent)
            parent = f"link{i}"
            ET.SubElement(joint, "child", link=parent)
            ET.SubElement(joint, "origin", xyz=".08 .02 .05", rpy=".1 0 .1")
            ET.SubElement(joint, "axis", xyz=["1 0 0", "0 1 0", "0 0 1"][i % 3])
            ET.SubElement(joint, "limit", lower="-1.5", upper="1.5", velocity="1.8")
        end = ET.SubElement(xml, "joint", name=side+"_end", type="fixed")
        ET.SubElement(end, "parent", link=parent)
        ET.SubElement(end, "child", link=side+"_gripper_link")
        ET.SubElement(end, "origin", xyz="0 .1 .05" if side == "left" else "0 -.1 .05")
    model = rc.R1Kinematics.__new__(rc.R1Kinematics)
    model._load(xml)
    return model


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.model = model_fixture()
        self.q = np.zeros(21)
        self.a = np.zeros(23)
        self.a[[14, 22]] = [-.84, .97]
        self.ctl = rc.RecoveryController(self.model, enabled=True)

    def test_geometric_jacobian(self):
        q = np.linspace(-.38, .71, 21)
        _, _, j = self.model.fk(q)
        eps = 1e-6
        for col in range(21):
            d = np.eye(21)[col]*eps
            plus = self.model.fk(self.model.integrate(q, d))
            minus = self.model.fk(self.model.integrate(q, -d))
            np.testing.assert_allclose(rc._residual(plus, minus)/(2*eps), j[:, col], atol=1e-8)

    def test_default_off_and_identity(self):
        disabled = rc.RecoveryController(self.model)
        self.assertIs(disabled.step(self.a, None)[0], self.a)
        self.a[0] = .25
        self.a[7] = .02
        out, info = self.ctl.correct(self.a, self.q)
        np.testing.assert_array_equal(out, self.a)
        self.assertFalse(info["updated"])
        reached = self.ctl.nominal(self.q, out)
        self.assertAlmostEqual(reached[0], .25*.75/30)
        self.assertAlmostEqual(reached[7], .02)
        next_action = self.a.copy()
        out, info = self.ctl.correct(next_action, reached)
        np.testing.assert_array_equal(out, next_action)
        self.assertAlmostEqual(self.ctl.nominal(reached, out)[7], .02)
        self.assertFalse(info["updated"])

    def test_causal_error_and_reset(self):
        self.a[0] = .55
        self.ctl.correct(self.a, self.q)
        # A simulated control hold leaves the measured robot at its old pose.
        out, info = self.ctl.correct(self.a, self.q)
        self.assertTrue(info["applied"])
        self.assertGreater(info["previous_error"][0], .01)
        self.assertLess(info["predicted_cost_after"], info["predicted_cost_before"])
        self.assertGreater(out[0], self.a[0])
        np.testing.assert_array_equal(out[[14, 22]], self.a[[14, 22]])
        # The next measured deviation refers to the previous raw policy target,
        # not the feedback-modified command.
        _, subsequent = self.ctl.correct(self.a, self.q)
        np.testing.assert_allclose(subsequent["previous_error"], info["previous_error"])
        self.ctl.reset()
        np.testing.assert_array_equal(self.ctl.correct(self.a, self.q)[0], self.a)

    def test_explicit_next_reference(self):
        ref = self.q.copy()
        ref[0] = .015
        out, info = self.ctl.correct(self.a, self.q, reference=ref)
        self.assertTrue(info["applied"])
        self.assertEqual(info["reference"], "replay")
        self.assertGreater(out[0], 0.)
        target = self.model.fk(ref)
        corrected = self.model.fk(self.ctl.nominal(self.q, out))
        initial = self.model.fk(self.q)
        self.assertLess(np.linalg.norm(rc._residual(target, corrected)),
                        np.linalg.norm(rc._residual(target, initial)))

    def test_limits_and_invalid_values(self):
        self.q[3:] = 1.49
        self.a[rc.ACT] = 1.49
        self.a[rc.ACT[2]] = 1.7
        self.a[rc.ACT[3]] = 1.0
        self.a[:3] = [1.06, -1.05, .31]
        out, info = self.ctl.correct(self.a, self.q)
        self.assertTrue(info["bounded"])
        self.assertTrue(np.all(np.abs(out[:3]) <= 1.))
        self.assertTrue(np.all(np.abs(out[rc.ACT]-self.q[3:]) <= .06+1e-10))
        self.assertTrue(np.all(out[rc.ACT] <= self.model.upper))
        np.testing.assert_array_equal(out[[14, 22]], self.a[[14, 22]])
        json.dumps(info, allow_nan=False)
        for bad in [np.zeros(22), np.zeros((1, 23)), np.full(23, np.nan), np.full(23, np.inf)]:
            with self.assertRaises(ValueError):
                self.ctl.correct(bad, self.q)
        self.q[4] = 2.
        with self.assertRaises(ValueError):
            self.ctl.correct(self.a, self.q)

    def test_body_velocity_and_step(self):
        class Robot:
            def get_position_orientation(self):
                return [4., 3., .0], [0., 0., math.sin(math.pi/4), math.cos(math.pi/4)]

            def get_joint_positions(self):
                return np.arange(28)/1000

        self.ctl.indices = np.arange(18)[::-1]
        q = self.ctl.state(Robot())
        self.assertAlmostEqual(q[3], .017)
        self.a[0] = 1.
        self.a[rc.ACT] = q[3:]
        z = self.ctl.nominal(q, self.a)
        np.testing.assert_allclose(z[:2], [4., 3.025])
        out, info = self.ctl.step(self.a.astype(np.float32), Robot())
        self.assertEqual(out.dtype, np.float32)
        self.assertGreater(info["elapsed_ms"], 0.)
        json.dumps(info, allow_nan=False)

    def test_hash_and_mapping_fail_closed(self):
        with patch.object(rc.Path, "read_bytes", return_value=b"wrong-asset"):
            with self.assertRaisesRegex(ValueError, "unverified"):
                rc.R1Kinematics()
        with self.assertRaises(ValueError):
            rc.RecoveryController(self.model, enabled="false")


if __name__ == "__main__":
    unittest.main()
