import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from workbench.mcp import engineering_cli as cli

class EngineeringCliTests(unittest.TestCase):
    def test_submit_uses_same_mcp_preview_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"plan.json"
            p.write_text(json.dumps(dict(request_id="engineering-cli-test",branch="main",expected_commit="a"*40,
                script="tests/engineering/probe.py")))
            req=cli.request_for(argparse.Namespace(command="submit",file=str(p),digest="b"*64))
            self.assertEqual(req["action"],"test")
            self.assertEqual(req["suite"],"isolated")
            self.assertTrue(req["background"])
            self.assertFalse(req["preview"])
            self.assertEqual(req["preview_sha256"],"b"*64)
            p.write_text(json.dumps({"shell":"anything"}))
            with self.assertRaises(ValueError):
                cli.request_for(argparse.Namespace(command="preview",file=str(p)))
    def test_cancel_defaults_to_preview(self):
        self.assertTrue(cli.request_for(argparse.Namespace(command="cancel",request_id="engineering-cli-test",confirm=False))["preview"])
    def test_artifact_uses_existing_receipt(self):
        req=cli.request_for(argparse.Namespace(command="artifact",request_id="eng-test-01",name="result.txt",offset=4096,limit=8192))
        self.assertEqual(req,dict(action="receipt",request_id="eng-test-01",artifacts=["result.txt"],offset=4096,limit=8192))
    def test_client_has_fixed_endpoint(self):
        self.assertEqual(cli.URL,"http://127.0.0.1:8767/mcp")
