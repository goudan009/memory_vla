import unittest
from workbench.mcp.remote_execution import CUDA_ENVIRONMENT_PROBE,REMOTE

class CUDAEnvironmentProbeTest(unittest.TestCase):
    def test_probe_is_fixed_and_compiles(self):
        compile(CUDA_ENVIRONMENT_PROBE,"native-probe","exec")
        compile(REMOTE,"remote-wrapper","exec")
        self.assertIn("cuInit",CUDA_ENVIRONMENT_PROBE)
        self.assertIn("self_thread_comm_write",CUDA_ENVIRONMENT_PROBE)
        self.assertIn('"-c",CUDA_ENVIRONMENT_PROBE',REMOTE)
        self.assertIn('/result/isolated-trace.log',REMOTE)
        self.assertIn('native-trace.log',REMOTE)
        self.assertNotIn('"-c",p["script"]',REMOTE)
