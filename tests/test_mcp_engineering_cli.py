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


    def test_query_only_allows_read_tools(self):
        from unittest.mock import AsyncMock
        with patch.object(cli,"_sdk_request",new=AsyncMock(return_value={"ok":True})) as sdk:
            self.assertTrue(cli.call({"view":"health"},tool="get_resources")["ok"])
            sdk.assert_awaited_once_with("get_resources",{"view":"health"})
            for tool in ("control_job","agent_control","sync_git","preview_job","unknown"):
                with self.assertRaises(ValueError):
                    cli.call({},tool=tool)
            self.assertEqual(sdk.await_count,1)

    def test_query_arguments_rejects_non_object(self):
        self.assertEqual(cli.query_arguments('{"view":"health"}'),{"view":"health"})
        for value in ("[]","null","true","x"*65537):
            with self.assertRaises(ValueError):
                cli.query_arguments(value)

    def test_result_validation(self):
        from types import SimpleNamespace
        self.assertEqual(cli._result_value(SimpleNamespace(isError=False,structuredContent={"ok":True},content=[])),{"ok":True})
        self.assertEqual(cli._result_value(SimpleNamespace(isError=False,structuredContent=None,content=[SimpleNamespace(type="text",text='{"ok":false}') ])),{"ok":False})
        for result in (SimpleNamespace(isError=True,structuredContent={},content=[]),
                       SimpleNamespace(isError=False,structuredContent=None,content=[]),
                       SimpleNamespace(isError=False,structuredContent={"data":"x"*cli.MAX_RESPONSE},content=[])):
            with self.assertRaises(ValueError):
                cli._result_value(result)


    def test_batch_rejects_write_and_unbounded_inputs(self):
        item={"tool":"get_resources","args":{"view":"health"}}
        self.assertEqual(cli.batch_arguments(json.dumps([item])),[item])
        for bad in ([],[item]*9,[{"tool":"control_job","args":{}}],
                    [{"tool":"engineering_action","args":{}}],
                    [{"tool":"get_resources","args":[]}]):
            with self.assertRaises(ValueError):
                cli.batch_arguments(json.dumps(bad))
