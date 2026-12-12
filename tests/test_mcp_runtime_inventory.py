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
