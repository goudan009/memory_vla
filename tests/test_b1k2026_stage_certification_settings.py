import unittest
from benchmarks.b1k2026.simulation.stage_certify import validate_settings


class CertificationSettingsTest(unittest.TestCase):
    def test_explicit_calibration(self):
        s=dict(seed=42,propagation_steps=1,roundtrip_atol=0.,stability_atol=.001,
               position_tolerance_m=.05,yaw_tolerance_rad=.1,hold_steps=2)
        self.assertEqual(validate_settings(s),s)
        for patch in (dict(seed=True),dict(hold_steps=0),dict(position_tolerance_m=0),
                      dict(roundtrip_atol=float('nan')),dict(stability_atol=-1)):
            with self.assertRaises(ValueError):
                validate_settings(dict(s,**patch))
