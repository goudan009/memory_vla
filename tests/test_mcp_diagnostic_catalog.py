import unittest
from workbench.mcp.diagnostic_catalog import list_recipes,resolve

class CatalogTest(unittest.TestCase):
    def test_data_recipe_fixed(self):
        cfg=resolve("action_distribution","validation")
        self.assertEqual(cfg["script_args"],["--split","validation"])
        self.assertEqual(cfg["data_id"],"task40_native")
        self.assertEqual(cfg["runtime_profile"],"gr00t_cpu")
        with self.assertRaises(ValueError):
            resolve("action_distribution","../tmp")
    def test_gpu_explicit_and_no_cpu_gpu_mix(self):
        self.assertEqual(resolve("cuda_autograd",gpu_index=1)["gpu_index"],1)
        for name,kwargs in [("cuda_autograd",{}),("cpu_autograd",{"gpu_index":1}),("unknown",{})]:
            with self.assertRaises(ValueError):
                resolve(name,**kwargs)
    def test_catalog_copy(self):
        rows=list_recipes()
        rows[0]["artifacts"].clear()
        self.assertTrue(list_recipes()[0]["artifacts"])
        self.assertEqual(len(rows),4)
