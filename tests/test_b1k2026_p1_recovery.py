"""P1 request, pose, timing and comparability contracts without simulator startup."""
import unittest

import numpy as np

from benchmarks.b1k2026.simulation import p1_recovery as p


class PilotTests(unittest.TestCase):
    def test_frozen_request(self):
        r = dict(kind='b1k2026_stage_restore',mode=p.MODE,seed=42,gpu=0,
                 episode=8180,capture_job=p.CAPTURE,notes='两构型恢复')
        p.validate(r)
        for changes in [dict(episode=8000),dict(gpu=False),dict(seed=0),dict(capture_job='x'),
                        dict(notes=' '),dict(max_steps=50)]:
            with self.assertRaises(ValueError):
                p.validate(dict(r,**changes))
        self.assertEqual(p.MAX_STEPS,592)

    def test_two_hands_and_quaternion_sign(self):
        a = np.zeros((2,7))
        a[:,6] = 1.
        b = -a
        b[0,1] = .02
        b[1,5:] = np.sin(.1),np.cos(.1)
        dist,angle = p.errors(a,b)
        self.assertAlmostEqual(dist,.02)
        self.assertAlmostEqual(angle,.2)

    def test_control_pulse_not_a_state_edit(self):
        cmd = np.arange(23.)
        q = np.arange(21.)/100
        for t in range(p.LENGTH):
            np.testing.assert_array_equal(cmd,p.intervene(cmd,t,False,q))
            trial = p.intervene(cmd,t,True,q)
            np.testing.assert_array_equal(trial[:15],cmd[:15])
            self.assertEqual(trial[22],cmd[22])
            np.testing.assert_array_equal(trial[15:22],q[14:] if 8<=t<16 else cmd[15:22])
        np.testing.assert_array_equal(cmd,np.arange(23.))

    def test_timing_and_ineffective_perturbation(self):
        rows = [(0.,0.)]*p.LENGTH
        zero = p.summarize(rows)
        self.assertTrue(zero['nominal_ok'])
        self.assertIsNone(zero['recovery_ticks'])
        rows[15:18] = [(.03,.04)]*3
        self.assertEqual(p.summarize(rows)['recovery_ticks'],3)
        rows[-1] = (.045,.02)
        self.assertIsNone(p.summarize(rows)['recovery_ticks'])

    def test_no_motion_or_changing_grasp_excluded(self):
        poses = np.zeros((p.RECORD+1,2,7))
        actions = np.ones((p.RECORD,23))
        with self.assertRaises(ValueError):
            p.choose_window(poses,actions)
        poses[34,1,1] = .1
        self.assertEqual(p.choose_window(poses,actions),18)
        actions[:,22] = -1
        with self.assertRaises(ValueError):
            p.choose_window(poses,actions)

    def test_alt_has_same_two_tcp_poses(self):
        # Analytic redundant model. Last axis can move while both hands track.
        class Model:
            velocity = np.ones(18)
            lower = -np.ones(18)
            upper = np.ones(18)
            base_cap = np.array([.75,.75,1.])

            def fk(self, q):
                J = np.eye(12,21,k=3)
                return (np.stack([q[3:6],q[9:12]]),
                        np.stack([np.eye(3)]*2), J)
        model = Model()
        trajectory = np.zeros((41,21))
        trajectory[:,9] = np.linspace(0.,.1,41)
        candidate = p.alternative(model,trajectory)
        self.assertGreater(np.linalg.norm(candidate[0,-7:]),.045)
        for q,r in zip(candidate,trajectory):
            self.assertLess(np.linalg.norm(p.relative_error(model.fk(q),model.fk(r))),1.e-6)
        cmd = p.drive(model,trajectory[0],candidate[-1])
        np.testing.assert_array_equal(cmd[[14,22]],[1.,1.])
        self.assertLessEqual(np.max(abs(cmd[15:22])),p.DT)


if __name__=='__main__':
    unittest.main()
