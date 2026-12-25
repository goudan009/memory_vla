from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import Mock, patch
from email.message import Message

from workbench.api.server import Handler
from workbench.paper_handoff import (HandoffFull, HandoffInvalid, HandoffStore,
                                     SCHEMA, _frozen_targets, handle_post, validate_packet)


REV = "a" * 40
HIST = "b" * 40
DRAFT = """# 中文标题
# English title

## 摘要

有 **依据** 的实际段落，包含 😀 字符以及较长原文。

| 方法 | 数值 |
| --- | --- |
| 对照 | 10 mm |
| 改进 | 5 mm |

Fig. 2: Collocated reference.

## 概述

这不是同一处批注。
"""
OPEN = "有 依据 的实际段落，包含 😀 字符以及较长原文。"
STAMP = "2026-12-19T06:20:54.123Z"


def anchor(text=OPEN, quote="实际段落，包含 😀 字符", pid="paper-block-1"):
    i = text.index(quote)
    j = i + len(quote)
    utf16 = lambda value: len(value.encode("utf-16-le")) // 2
    return dict(heading_id="chapter-1", heading="摘要", paragraph_id=pid,
                quote=quote, prefix=text[:i], suffix=text[j:], start=utf16(text[:i]), end=utf16(text[:j]))


class TestHandoff(unittest.TestCase):
    def setUp(self):
        space = tempfile.TemporaryDirectory()
        self.addCleanup(space.cleanup)
        self.root = Path(space.name)
        p = self.root / "paper"
        (p / "drafts").mkdir(parents=True)
        (p / "traceability").mkdir()
        (p / "drafts" / "paper_3.md").write_text(DRAFT)
        manifest = dict(schema="paper-traceability-v1", papers=[dict(
            paper_id="p3", title="稿件", paper_revision=REV, manuscript="paper/drafts/paper_3.md",
            manuscript_sha256=hashlib.sha256(DRAFT.encode()).hexdigest(),
            current_revision=dict(id="current", label="V0.4"),
            historical_revisions=[dict(id="old", revision=HIST, label="V0.3", sha256="c"*64)],
            experiments=[])])
        (p / "traceability" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))
        self.packet = dict(schema=SCHEMA, paper_id="p3", base_revision=dict(id="current", sha=REV), comments=[dict(
            comment_id="comment-1", note_updated_at=STAMP, target_type="paragraph", anchor=anchor(),
            body="请检查该段论证。")])
        self.clock = 500
        self.store = HandoffStore(self.root / "runtime", clock=lambda: self.clock, ttl=10, max_open=2)

    def test_actual_anchor_envelope(self):
        data = validate_packet(self.root, self.packet)
        self.assertEqual(data["comments"][0], self.packet["comments"][0])
        self.assertIn("/blob/" + REV, data["base_revision"]["source_url"])

    def test_cross_paper_forged_sha_and_unknown_fields_denied(self):
        for key, bad in (
            (("base_revision","sha"), "d" * 40), (("paper_id",), "paper4"),
            (("base_revision","source_url"), "https://example.org/no"),
            (("full_manuscript",), DRAFT), (("comments",), []),
        ):
            p = deepcopy(self.packet)
            obj = p[key[0]] if len(key) == 2 else p
            obj[key[-1]] = bad
            with self.subTest(key=key), self.assertRaises(HandoffInvalid):
                validate_packet(self.root,p)

    def test_forged_quote_block_context_and_utf16_denied(self):
        for k, v in (("start", 0), ("quote","另一段文字"), ("prefix","错前文"), ("end",3),
                     ("heading_id","chapter-2"), ("heading","概述"), ("paragraph_id","paper-block-4")):
            p = deepcopy(self.packet)
            p["comments"][0]["anchor"][k] = v
            with self.subTest(k=k), self.assertRaises(HandoffInvalid):
                validate_packet(self.root,p)

    def test_rich_coordinates_are_verified_against_frozen_source(self):
        specimens = [
            ("table_row", {**anchor("对照 | 10 mm", "10 mm", "paper-block-2"),
                           "table_row":1,"table_header":"方法 | 数值","table_row_label":"对照"}),
            ("table_cell", {**anchor("5 mm","5 mm","paper-block-2"),"table_row":2,"table_column":2,
                            "table_header":"方法 | 数值","table_row_label":"改进"}),
            ("figure_caption", {**anchor("Fig. 2: Collocated reference.","Collocated",
                                         "paper-block-3"),"figure_id":"Fig. 2"}),
        ]
        for kind, a in specimens:
            p = deepcopy(self.packet)
            p["comments"][0].update(target_type=kind, anchor=a)
            self.assertEqual(validate_packet(self.root,p)["comments"][0]["anchor"], a)
            if kind == "table_row":
                a["table_header"] = "错误列"
            elif kind == "table_cell":
                a["table_column"] = 1
            else:
                a["figure_id"] = "Fig. 3"
            with self.subTest(kind=kind), self.assertRaises(HandoffInvalid):
                validate_packet(self.root,p)

    def test_only_registered_diff_ending_at_base_is_accepted(self):
        p = deepcopy(self.packet)
        p["comparison"] = {"from":{"id":"old","sha":HIST},"to":{"id":"current","sha":REV}}
        self.assertEqual(validate_packet(self.root,p)["comparison"], p["comparison"])
        p["comparison"]["to"]["sha"] = HIST
        with self.assertRaises(HandoffInvalid):
            validate_packet(self.root,p)

    def test_private_hash_at_rest_and_one_use(self):
        data = validate_packet(self.root,self.packet)
        grant = self.store.create(data)
        expires = datetime.fromisoformat(grant["expires_at"].replace("Z", "+00:00")).timestamp()
        self.assertEqual(expires, 510)
        record, = self.store.root.glob("*.json")
        all_disk = record.name + record.read_text()
        self.assertNotIn(grant["claim_token"], all_disk)
        self.assertNotIn(grant["revoke_token"], all_disk)
        self.assertEqual(stat.S_IMODE(record.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.store.root.stat().st_mode),0o700)
        self.assertIsNone(self.store.use(grant["revoke_token"]))
        self.assertIsNone(self.store.use(grant["claim_token"],revoke=True))
        got = self.store.use(grant["claim_token"])
        self.assertEqual(got, {"state":"claimed","handoff":data})
        self.assertIsNone(self.store.use(grant["claim_token"]))
        self.assertFalse(list(self.store.root.glob("*.json")))

    def test_revoke_expiry_capacity_and_concurrent_claim(self):
        a = self.store.create(self.packet)
        b = self.store.create(self.packet)
        with self.assertRaises(HandoffFull):
            self.store.create(self.packet)
        self.assertEqual(self.store.use(a["revoke_token"],revoke=True),{"state":"revoked"})
        self.assertIsNone(self.store.use(a["claim_token"]))
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(self.store.use, [b["claim_token"]] * 5))
        self.assertEqual(sum(isinstance(r,dict) for r in results),1)
        c = self.store.create(self.packet)
        self.clock = 510
        self.store.cleanup()
        self.assertFalse(list(self.store.root.glob("*.json")))
        self.assertIsNone(self.store.use(c["claim_token"]))

    def test_refuses_wrong_permissions_and_symlink(self):
        self.store.root.mkdir(mode=0o755)
        self.store.root.chmod(0o755)
        with self.assertRaises(OSError):
            self.store.create(self.packet)
        self.store.root.rmdir()
        other = self.root / "not_our_store"
        other.mkdir(mode=0o700)
        self.store.root.symlink_to(other,target_is_directory=True)
        with self.assertRaises(OSError):
            self.store.create(self.packet)
        self.assertEqual(list(other.iterdir()),[])

    def harness(self, action, packet, origin="https://some-trusted-host:8765",
                host="some-trusted-host:8765", ip="127.0.0.1", token=None,
                qs="", intention=None, raw=None, duplicate=None, forwarded=None):
        h = object.__new__(Handler)
        h._json = Mock()
        body = json.dumps(packet).encode() if raw is None else raw
        h.rfile = io.BytesIO(body)
        h.path = "/api/paper-review-handoff/" + action + qs
        h.client_address = (ip, 5301)
        h.headers = Message()
        h.headers["Host"] = host
        h.headers["Content-Type"] = "application/json"
        h.headers["Content-Length"] = str(len(body))
        h.headers["X-MemoryVLA-Paper-Intent"] = intention or "handoff-" + action
        if origin is not None:
            h.headers["Origin"] = origin
        if token is not None:
            h.headers["Authorization"] = "Bearer " + token
        if duplicate:
            h.headers[duplicate] = h.headers[duplicate]
        if forwarded:
            h.headers["X-Forwarded-Host"] = forwarded
        h.paper_handoff_store = self.store
        with patch("workbench.api.server.PROJECT_ROOT",self.root):
            h.do_POST()
        return h._json.call_args.args

    def test_http_proxy_browser_create_and_exact_loopback_bridge(self):
        grant, status = self.harness("create",self.packet)
        self.assertEqual(status,201)
        self.assertNotIn("comments",grant)
        good = dict(origin=None,host="127.0.0.1:8765")
        denied, status = self.harness("claim",{},token=grant["claim_token"],ip="10.0.0.2",**good)
        self.assertEqual(status,403)
        self.assertNotIn(grant["claim_token"],json.dumps(denied))
        claimed,status = self.harness("claim",{},token=grant["claim_token"],**good)
        self.assertEqual(status,200)
        self.assertEqual(claimed["handoff"]["comments"],self.packet["comments"])
        self.assertEqual(self.harness("claim",{},token=grant["claim_token"],**good)[1],404)

    def test_http_rejects_cross_origin_no_intent_queries_and_duplicates(self):
        for opts in ({"origin":"https://different","forwarded":"different"},
                     {"origin":None},{"origin":"http://some-trusted-host:8765"},
                     {"qs":"?code=notallowed"},{"intention":"wrong"},{"duplicate":"Origin"}):
            with self.subTest(opts=opts):
                self.assertEqual(self.harness("create",self.packet,**opts)[1],403 if not opts.get("duplicate") else 400)
        self.assertFalse(self.store.root.exists())

    def test_get_never_lists_handoffs_or_delivers_capabilities(self):
        for path in ("/api/paper-review-handoff", "/api/paper-review-handoff/",
                     "/api/paper-review-handoff/claim?code=fixture", "/api/paper-review-handoff/create"):
            result = object.__new__(Handler)
            result.path = path
            result._json = Mock()
            result.do_GET()
            self.assertEqual(result._json.call_args.args, ({"error":"没有该交接入口"},404))

    def test_parser_matches_existing_reader_positions(self):
        blocks = _frozen_targets(DRAFT, "https://example.org")
        self.assertEqual(blocks["paper-block-1"],(("chapter-1","摘要"),"paragraph",OPEN))
        self.assertEqual(blocks["paper-block-2"][1],"table")
        self.assertEqual(blocks["paper-block-3"][2],"Fig. 2: Collocated reference.")

    def test_http_rejects_duplicate_json_and_bad_codes_without_hint(self):
        self.assertEqual(self.harness("create",{},raw=b'{"comments":[],"comments":[]}')[1],400)
        good = dict(origin=None,host="127.0.0.1:8765")
        malformed = self.harness("claim",{},token="bad",**good)
        unknown = self.harness("claim",{},token="pra_"+"a"*43,**good)
        self.assertEqual(malformed,unknown)
        self.assertEqual(unknown[1],404)

    def test_real_repo_empty_manifest_rejects_handoff_cleanly(self):
        repo_root = Path(__file__).resolve().parents[1]
        with self.assertRaises(HandoffInvalid):
            validate_packet(repo_root, self.packet)


if __name__ == "__main__":
    unittest.main()
