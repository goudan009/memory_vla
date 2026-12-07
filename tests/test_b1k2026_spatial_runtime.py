import unittest
import numpy as np
from pathlib import Path
from benchmarks.b1k2026.evaluation.spatial_runtime import observation_sha
from benchmarks.b1k2026.evaluation.runner import policy_command


class SpatialRouteTest(unittest.TestCase):
    def test_real_wire_rgb_batch_axis(self):
        from benchmarks.b1k2026.evaluation.spatial_runtime import raw_rgb
        image=np.arange(5*7*4,dtype=np.uint8).reshape(5,7,4)
        np.testing.assert_array_equal(raw_rgb(image),(image[...,:3]))
        np.testing.assert_array_equal(raw_rgb(image[None]),image[...,:3])
        with self.assertRaisesRegex(ValueError,'single'):
            raw_rgb(np.stack([image,image]))

    def test_observation_identity(self):
        a={'rgb':np.zeros((3,4,3),np.uint8),'q':np.zeros(61,np.float32)}
        self.assertEqual(observation_sha(a),observation_sha(dict(reversed(list(a.items())))))
        b=dict(a,q=np.ones(61,np.float32))
        self.assertNotEqual(observation_sha(a),observation_sha(b))

    def test_explicit_diagnostic_only(self):
        serve=dict(argv=['python','-u','/native/scripts/b1k/serve_b1k.py'],cwd='/native',
            version='V_0_1',kinematic_runtime={'source_sha256':{}},session_isolation='connection-v1',
            language={},checkpoint_sha256='a'*64)
        self.assertNotIn('--spatial-diagnostics',policy_command(serve))
        serve['spatial_diagnostics']='/project/outputs/spatial-diagnostics-port5585'
        self.assertIn('--spatial-diagnostics',policy_command(serve))
        self.assertIn('a'*64,policy_command(serve))

    def test_frozen_restore_accepts_only_authorized(self):
        from benchmarks.b1k2026.simulation.spatial_capture import prepare
        class Manager: root=Path('/unused')
        with self.assertRaisesRegex(ValueError,'resources'):
            prepare(Manager(),dict(kind='b1k2026_stage_restore',mode='native_spatial_capture',gpu=0,
                episode=8187,capture_job='x',notes='test',host='172.28.62.17',port=5585,
                unit_id='unit',checkpoint_sha256='a'*64),[])
