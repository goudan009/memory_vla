"""Drive the public read-only facade over the actual Workbench HTTP client with a stub transport."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import httpx

from workbench.mcp import server
from workbench.mcp.workbench_client import WorkbenchClient


DATASET = "robot-v1/train"
BASE = "http://workbench.test"
PATH = "/api/data/distribution"


class DistributionViewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.requests = []
        base_step = dict(k=0, q01=-0.0002345678901234, q99=0.25, count=81, midpoint=0.124,
                         zero_normalized=-0.998, range_ratio=1065.789, one_sided=False, effective_min=-0.001, effective_max=0.25,
                         still_fraction=0.59321, clip_fraction=0.05,
                         flags=["clipping", "zero_wall"], physical_hist={"edges": [1, 2]},
                         normalized_hist={"edges": [1, 2]})
        self.data = dict(status="ready", dataset_id=DATASET, report={
            "schema_version": 1, "horizon": 2, "frame_count": 91, "episode_count": 3,
            "warnings": ["waist: no stored percentile bounds; empirical view only"],
            "channels": [
                dict(id="grip", name="Grip", group="hand", unit="command", mode="absolute",
                     steps=[dict(base_step, k=None, flags=[], still_fraction=None)]),
                dict(id="waist:2", name="Waist 2", group="waist", unit="rad", mode="relative", bounds_source="empirical",
                     steps=[base_step, dict(base_step, k=1, flags=["clipping"])]),
            ]})
        def respond(request):
            self.requests.append(request)
            self.assertEqual(request.method, "GET")
            self.assertEqual(request.url.host, "workbench.test")
            if request.url.path == PATH + "/datasets":
                self.assertFalse(request.url.query)
                return httpx.Response(200, json={"datasets":[{"id":DATASET, "label":"Fixture", "root":"private"}]})
            self.assertEqual(request.url.path, PATH)
            self.assertEqual(dict(request.url.params), {"dataset_id": DATASET})
            return httpx.Response(200, json=self.data)
        client = httpx.AsyncClient
        self.addCleanup(patch.stopall)
        patch("workbench.mcp.workbench_client.httpx.AsyncClient",
              side_effect=lambda **kw: client(**kw, transport=httpx.MockTransport(respond))).start()
        patch.object(server, "workbench", WorkbenchClient(BASE)).start()

    async def run_view(self, **kw):
        return await server.results_query(view="distribution", **kw)

    async def test_public_catalog_readonly(self):
        tool = next(x for x in await server.mcp.list_tools() if x.name == "get_results")
        self.assertTrue(tool.annotations.readOnlyHint)
        self.assertIn("distribution", tool.inputSchema["properties"]["view"]["enum"])

    async def test_end_to_end_public_tool_no_write_route(self):
        with patch.object(server.ledger, "begin", side_effect=AssertionError("unexpected write")):
            _, body = await server.mcp.call_tool("get_results", dict(
                view="distribution", section="channel", dataset_id=DATASET, channel_id="waist:2", k=0))
        self.assertTrue(body["ok"])
        self.assertEqual(body["items"][0]["q01"], -0.0002345678901234)

    async def test_discover_and_list_flags_without_hist_or_roots(self):
        datasets = await self.run_view(section="datasets")
        self.assertEqual(datasets["items"], [{"id": DATASET, "label": "Fixture"}])
        summary = await self.run_view(dataset_id=DATASET)
        self.assertEqual(summary["total"], 1)
        self.assertEqual(summary["items"][0]["flags"], ["clipping", "zero_wall"])
        self.assertEqual(summary["items"][0]["flagged_steps"], [0, 1])
        self.assertEqual(summary["items"][0]["id"], "waist:2")
        self.assertNotIn("hist", json.dumps(summary))
        self.assertEqual(summary["warnings"], self.data["report"]["warnings"])
        self.assertEqual(summary["warnings_total"], 1)
        self.assertFalse(summary["warnings_truncated"])
        first = await self.run_view(section="channels", dataset_id=DATASET, limit=1)
        last = await self.run_view(section="channels", dataset_id=DATASET, offset=first["next_offset"])
        self.assertEqual(last["items"][0]["id"], "grip")
        self.assertIsNone(last["next_offset"])
        self.assertEqual(len(self.requests), 4)

    async def test_exact_channel_and_k_no_rounding(self):
        result = await self.run_view(section="channel", dataset_id=DATASET, channel_id="waist:2", k=1)
        row, = result["items"]
        self.assertEqual(result["channel"]["unit"], "rad")
        self.assertEqual(result["channel"]["bounds_source"], "empirical")
        self.assertEqual(row["effective_min"], -0.001)
        self.assertEqual(row["q01"], -0.0002345678901234)
        self.assertEqual(row["flags"], ["clipping"])
        self.assertNotIn("normalized_hist", row)
        global_ = await self.run_view(section="channel", dataset_id=DATASET, channel_id="grip")
        self.assertIsNone(global_["items"][0]["k"])
        self.assertIsNone(global_["items"][0]["still_fraction"])

    async def test_reject_invalid_combinations_before_http(self):
        for kw in ({"dataset_id":""}, {"dataset_id":"/not/registered"},
                   {"dataset_id":"a/../b"}, {"section":"refresh", "dataset_id":DATASET},
                   {"dataset_id":DATASET, "field":"q99"}, {"dataset_id":DATASET,"job_id":"j"},
                   {"section":"datasets","dataset_id":DATASET}, {"section":"datasets","offset":-1},
                   {"section":"datasets","limit":201}, {"dataset_id":DATASET,"k":0},
                   {"section":"channel","dataset_id":DATASET}, {"section":"channel","dataset_id":DATASET,
                   "channel_id":"waist:2", "k":False}):
            with self.subTest(kw=kw):
                self.assertEqual((await self.run_view(**kw))["error"]["code"], "invalid_operation")
        self.assertEqual(self.requests, [])

    async def test_unknown_channel_or_k_never_falls_back(self):
        for cid,k in (("grip",0), ("waist:2",2), ("absent",None)):
            bad = await self.run_view(section="channel", dataset_id=DATASET, channel_id=cid, k=k)
            self.assertEqual(bad["error"]["code"], "invalid_operation")

    async def test_missing_and_stale_read_once_never_generate(self):
        for state in ("missing", "stale"):
            self.data["status"] = state
            prior = len(self.requests)
            result = await self.run_view(dataset_id=DATASET)
            self.assertEqual(result["status"], "cache_" + state)
            self.assertFalse(result["ok"])
            self.assertNotIn("items", result)
            self.assertEqual(len(self.requests), prior + 1)

    async def test_warning_provenance_even_with_no_flags_and_bounded_bytes(self):
        for channel in self.data["report"]["channels"]:
            for step in channel["steps"]:
                step["flags"] = []
        warnings = self.data["report"]["warnings"]
        warnings.extend(["经验分布，非训练标定" * 64 for _ in range(60)])
        result = await self.run_view(dataset_id=DATASET)
        self.assertEqual(result["total"], 0)
        self.assertEqual(result["warnings_total"], len(warnings))
        self.assertEqual(result["warnings"][0], warnings[0])
        self.assertTrue(result["warnings_truncated"])
        self.assertLessEqual(len(json.dumps(result["warnings"], ensure_ascii=False,
                                             separators=(",", ":")).encode("utf-8")), 4096)

    async def test_invalid_warning_shape_fails_closed(self):
        for invalid in ({"bad": "warning"}, ["valid", {}], ["not printable\n"]):
            self.data["report"]["warnings"] = invalid
            result = await self.run_view(dataset_id=DATASET)
            self.assertEqual(result["error"]["code"], "invalid_response")

    async def test_mismatched_or_malformed_payload_is_not_a_healthy_empty_result(self):
        self.data["report"]["channels"] = {}
        self.assertEqual((await self.run_view(dataset_id=DATASET))["error"]["code"], "invalid_response")
        self.data["dataset_id"] = "wrong"
        self.assertEqual((await self.run_view(dataset_id=DATASET))["error"]["code"], "invalid_response")
