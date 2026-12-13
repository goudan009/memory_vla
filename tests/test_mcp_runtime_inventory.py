import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from workbench.mcp.runtime_inventory import configured_remote,inventory

class RuntimeInventoryTests(unittest.TestCase):
    def test_configured_host_and_only_registered_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"configs").mkdir()
            cfg=root/"configs/workbench_devices.json"
            cfg.write_text(json.dumps({"a100":{"host":"worker@node","b1k2026":{"python":"/opt/native/bin/python"},"paths":{"python":"/opt/legacy/bin/python","secret":"not exposed"}}}))
            host,profiles=configured_remote(root)
            self.assertEqual(host,"worker@node")
            self.assertEqual(set(profiles),{"system","native","legacy"})
            cfg.write_text(json.dumps({"a100":{"host":"-oProxyCommand=x"}}))
            with self.assertRaises(ValueError):configured_remote(root)
    def test_inventory_partial_remote_unavailable(self):
        with patch("workbench.mcp.runtime_inventory.invoke",return_value={"ok":True,"runtimes":[]}),patch("workbench.mcp.runtime_inventory.configured_remote",side_effect=ValueError):
            r=inventory("/tmp")
        self.assertEqual(r["status"],"partial")
        self.assertTrue(r["hosts"][0]["ok"])
        self.assertFalse(r["hosts"][1]["ok"])

    def test_optional_simulator_offline_does_not_fail_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"configs").mkdir()
            (root/"configs/workbench_devices.json").write_text(json.dumps({
                "a100":{"host":"worker@node"},
                "a6000":{"host":"worker@optional","evaluation":{"environment":{"B1K_PYTHON":"/opt/legacy/bin/python"}}}
            }))
            host,profiles=configured_remote(root,"a6000")
            self.assertEqual(host,"worker@optional")
            self.assertEqual(profiles["configured_sim"],"/opt/legacy/bin/python")
            self.assertNotIn("native_sim",profiles)
            with patch("workbench.mcp.runtime_inventory.invoke",side_effect=[{"ok":True,"runtimes":[]},{"ok":True,"runtimes":[]},OSError()]):
                result=inventory(root)
            self.assertTrue(result["ok"])
            self.assertEqual(result["hosts"][-1]["host"],"A6000")
            self.assertTrue(result["hosts"][-1]["optional"])
            self.assertFalse(result["hosts"][-1]["ok"])
