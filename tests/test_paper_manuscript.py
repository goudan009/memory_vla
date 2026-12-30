from __future__ import annotations

import concurrent.futures
import copy
from email.message import Message
import hashlib
import json
from pathlib import Path
import tempfile
from threading import Thread
from types import SimpleNamespace
from http.server import ThreadingHTTPServer
import unittest
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from workbench import paper_manuscript as pm
from workbench.api import server as api


RAW = """# 研究论文

## 摘要

这是摘要第一段，保留公式 $x^2$。

$$
y = x^2
$$

## I. 引言

这是引言第一段，包含图引用。

![图 1　测试图](figures/test.svg)

### A. 子章节

子章节正文，含唯一段落。

## 参考文献

[1] A. Author, Test Reference, 2026.
"""


def scope_of(paper):
    return {
        "paper_id": paper["paper_id"],
        "revision_id": paper["current_revision"]["id"],
        "paper_revision": paper["paper_revision"],
        "manuscript_sha256": paper["manuscript_sha256"],
    }


class ManuscriptFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = self.root / "private" / "manuscripts"
        (self.root / "paper/traceability").mkdir(parents=True)
        (self.root / "paper/drafts").mkdir(parents=True)
        self.draft = self.root / "paper/drafts/paper_3.md"
        self.draft.write_text(RAW, encoding="utf-8")
        raw_sha = hashlib.sha256(RAW.encode("utf-8")).hexdigest()
        self.paper = {
            "paper_id": "paper3",
            "title": "测试稿件 · 实验谱系",
            "version_id": "ref001",
            "manuscript": "paper/drafts/paper_3.md",
            "paper_revision": "a" * 40,
            "manuscript_sha256": raw_sha,
            "current_revision": {
                "id": "rev-current",
                "label": "ref001",
                "summary": "当前稿",
                "version_id": "ref001",
            },
            "historical_revisions": [],
            "experiments": [
                {
                    "paper_experiment_id": "E0",
                    "claim_id": "claim-1",
                    "question": "测试问题",
                    "scientific_status": "待验证",
                    "review_status": "待复核",
                    "limits": "仅测试",
                    "next": "继续验证",
                    "anchors": [
                        {
                            "revision_id": "rev-current",
                            "heading": "I. 引言",
                            "quote": "这是引言第一段",
                        }
                    ],
                    "evidence": [
                        {
                            "type": "evaluation",
                            "label": "测试评估",
                            "method_version": "V0.1",
                            "run_id": "b1k2026__v0__v01__train001",
                            "checkpoint_sha256": "b" * 64,
                            "eval_id": "eval001",
                        }
                    ],
                }
            ],
            "future_plans": [],
        }
        self.write_manifest()

    def write_manifest(self, papers=None, current=None):
        body = {
            "schema": "paper-traceability-v1",
            "papers": [self.paper] if papers is None else papers,
        }
        if current is not None:
            body["current_paper_id"] = current
        (self.root / "paper/traceability/manifest.json").write_text(
            json.dumps(body, ensure_ascii=False), encoding="utf-8"
        )

    def request(self, path, body=None, headers=None):
        message = Message()
        raw = b""
        if body is not None:
            raw = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        for key, value in (headers or {}).items():
            if isinstance(value, list):
                for item in value:
                    message[key] = item
            else:
                message[key] = value
        if body is not None:
            defaults = {
                "Host": "127.0.0.1:8765",
                "Origin": "http://127.0.0.1:8765",
                "Content-Type": "application/json",
                "Content-Length": str(len(raw)),
                "X-MemoryVLA-Paper-Intent": "manuscript-update",
            }
            for key, value in defaults.items():
                if message.get(key) is None:
                    message[key] = value
        else:
            if message.get("Host") is None:
                message["Host"] = "127.0.0.1:8765"
        captured = {}

        def reply(value, status=200):
            captured["status"] = status
            captured["value"] = value

        handler = SimpleNamespace(
            path=path,
            headers=message,
            rfile=__import__("io").BytesIO(raw),
            client_address=("127.0.0.1", 12345),
            _json=reply,
            close_connection=False,
        )
        pm.handle(handler, self.root, write=body is not None, directory=self.store)
        return captured["status"], captured["value"]

    def current(self):
        status, body = self.request("/api/paper-manuscripts/content?" + urlencode({"paper_id": "paper3"}))
        self.assertEqual(status, 200, body)
        return body

    def update(self, text=None, *, replace=None, edits=None, rollback=None, preview=True,
               token=None, expected=None, reason="改写测试章节", section=None):
        current = self.current()
        payload = {
            **scope_of(self.paper),
            "expected_working_sha256": expected or current["working_sha256"],
            "section_path": section or ["摘要"],
            "reason": reason,
            "preview": preview,
        }
        if text is not None:
            payload["text"] = text
        if replace is not None:
            payload["replace"] = replace
        if edits is not None:
            payload["edits"] = edits
        if rollback is not None:
            payload["rollback_revision_id"] = rollback
        if token is not None:
            payload["preview_sha256"] = token
        outcome = self.request("/api/paper-manuscripts/update", payload)
        return outcome, payload

    def commit(self, text=None, **kwargs):
        preview, payload = self.update(text, **kwargs)
        self.assertEqual(preview[0], 200, preview[1])
        payload["preview"] = False
        payload["preview_sha256"] = preview[1]["preview_sha256"]
        return self.request("/api/paper-manuscripts/update", payload)

    def test_list_and_current_are_explicit_and_do_not_guess(self):
        status, listing = self.request("/api/paper-manuscripts")
        self.assertEqual(status, 200)
        self.assertEqual(listing["current_paper_id"], "paper3")
        self.assertTrue(listing["papers"][0]["current"])
        second = copy.deepcopy(self.paper)
        second["paper_id"] = "paper4"
        self.write_manifest([self.paper, second])
        status, listing = self.request("/api/paper-manuscripts")
        self.assertEqual(status, 200)
        self.assertIsNone(listing["current_paper_id"])
        self.assertFalse(any(paper["current"] for paper in listing["papers"]))
        self.write_manifest([self.paper, second], current="paper4")
        status, listing = self.request("/api/paper-manuscripts")
        self.assertEqual([paper["paper_id"] for paper in listing["papers"] if paper["current"]], ["paper4"])

    def test_empty_manifest_returns_200_empty_list_and_404_for_missing_paper(self):
        self.write_manifest([])
        self.draft.unlink()
        status, listing = self.request("/api/paper-manuscripts")
        self.assertEqual(status, 200, listing)
        self.assertTrue(listing["ok"])
        self.assertEqual(listing["papers"], [])
        self.assertEqual(listing["total"], 0)
        self.assertIsNone(listing["current_paper_id"])
        self.assertEqual(listing["current_selection"], "empty")
        self.assertTrue(listing["empty"])
        self.assertTrue(listing["message"])
        self.assertEqual(self.request("/api/paper-manuscripts/content?paper_id=paper3")[0], 404)
        self.assertEqual(self.request("/api/paper-manuscripts/history?paper_id=paper3")[0], 404)

    def test_create_from_empty_preview_commit_edit_comment_history(self):
        self.write_manifest([])
        manifest = self.root / "paper/traceability/manifest.json"
        frozen = manifest.read_bytes()
        path = "/api/paper-manuscripts/create"
        headers = {"X-MemoryVLA-Paper-Intent":"manuscript-create"}
        payload = {"paper_id":"new", "title":"论文初稿", "text":RAW}
        status, preview = self.request(path, payload, headers)
        self.assertEqual(status, 200, preview)
        self.assertFalse(self.store.exists())
        self.assertEqual(self.request("/api/paper-manuscripts")[1]["total"], 0)
        payload.update(preview=False, preview_sha256=preview["preview_sha256"])
        status, result = self.request(path, payload, headers)
        self.assertEqual(status, 200, result)
        self.assertTrue(result["readback"]["verified"])
        self.assertFalse(result["frozen"])
        self.assertEqual(manifest.read_bytes(), frozen)
        listing = self.request("/api/paper-manuscripts")[1]
        self.assertEqual(listing["total"], 1)
        self.assertEqual(listing["current_paper_id"], "new")
        self.assertEqual(listing["papers"][0]["source_kind"], "local_draft")
        self.assertEqual(self.request(path, payload, headers)[0], 409)
        status, current = self.request("/api/paper-manuscripts/content?paper_id=new")
        self.assertEqual(status, 200, current)
        self.assertEqual(current["text"], RAW)
        self.assertEqual(current["related"]["verification"], "not_frozen")
        scope = {k:current[k] for k in ("paper_id","revision_id","paper_revision","manuscript_sha256")}
        edit = {**scope, "expected_working_sha256":current["working_sha256"],
                "section_path":["摘要"],"replace":{"find":"这是摘要第一段","replace":"新摘要"},
                "reason":"初稿完善"}
        status, edit_preview = self.request("/api/paper-manuscripts/update",edit)
        self.assertEqual(status,200,edit_preview)
        edit.update(preview=False,preview_sha256=edit_preview["preview_sha256"])
        self.assertEqual(self.request("/api/paper-manuscripts/update",edit)[0],200)
        note = {**scope, "section_path":["摘要"],"action":"create","anchor_quote":"新摘要","body":"核对"}
        status, body = self.request("/api/paper-manuscripts/comments",note,
                                    {"X-MemoryVLA-Paper-Intent":"manuscript-comments"})
        self.assertEqual(status,200,body)
        later = self.request("/api/paper-manuscripts/content?paper_id=new")[1]
        self.assertIn("新摘要",later["text"])
        self.assertEqual(len(later["comments"]),1)
        self.assertEqual(self.request("/api/paper-manuscripts/history?paper_id=new")[1]["total"],1)
        self.assertEqual(manifest.read_bytes(), frozen)

    def test_create_invalid_conflict_concurrent_and_old_ledger(self):
        path = "/api/paper-manuscripts/create"
        headers = {"X-MemoryVLA-Paper-Intent":"manuscript-create"}
        # Old private database without registration table must remain readable.
        with pm.ledger(self.store,True) as db:
            db.execute("DROP TABLE draft")
        self.assertEqual(self.request("/api/paper-manuscripts")[1]["total"],1)
        for bad in ({"paper_id":"../escape","title":"A"},
                    {"paper_id":"new","title":"A","text":"no headers"},
                    {"paper_id":"new","title":"A","path":"/tmp/x"},
                    {"paper_id":"new","title":"A","text":"# A\n## B\n## B"},
                    {"paper_id":"paper3","title":"Collision"}):
            self.assertIn(self.request(path,bad,headers)[0],(400,409))
        payload = {"paper_id":"new","title":"测试"}
        self.assertEqual(self.request(path,payload)[0],403)
        self.assertEqual(self.request(path,payload,dict(headers,Origin="https://evil.example"))[0],403)
        status, preview = self.request(path,payload,headers)
        self.assertEqual(status,200,preview)
        payload.update(preview=False,preview_sha256=preview["preview_sha256"])
        self.assertEqual(self.request(path,{**payload,"title":"changed"},headers)[0],409)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(lambda _:self.request(path,payload,headers)[0],range(2)))
        self.assertEqual(sorted(rows),[200,409])
        self.assertEqual(self.request("/api/paper-manuscripts")[1]["total"],2)
        self.assertEqual(self.current()["text"],RAW)

    def test_content_and_section_are_lossless_and_keep_formulas_figures_refs(self):
        full = self.current()
        self.assertEqual(full["text"], RAW)
        self.assertEqual("".join(ch["text"] for ch in full["chapters"]), RAW)
        self.assertIn("$$", full["text"])
        self.assertIn("![图 1", full["text"])
        self.assertIn("[1] A. Author", full["text"])
        params = urlencode({"paper_id": "paper3", "section": json.dumps(["I. 引言"], ensure_ascii=False)})
        status, section = self.request("/api/paper-manuscripts/content?" + params)
        self.assertEqual(status, 200)
        self.assertEqual(
            section["section"]["text"],
            "## I. 引言\n\n这是引言第一段，包含图引用。\n\n![图 1　测试图](figures/test.svg)\n\n",
        )
        sub = self.request(
            "/api/paper-manuscripts/content?"
            + urlencode({"paper_id": "paper3", "section": json.dumps(["A. 子章节"], ensure_ascii=False)})
        )
        self.assertEqual(sub[0], 200, sub[1])
        self.assertEqual(
            sub[1]["section"]["text"],
            "### A. 子章节\n\n子章节正文，含唯一段落。\n\n",
        )
        suffix = self.request(
            "/api/paper-manuscripts/content?"
            + urlencode({"paper_id": "paper3", "section": json.dumps(["子章节"], ensure_ascii=False)})
        )
        self.assertEqual(suffix[0], 200, suffix[1])
        self.assertEqual(suffix[1]["section"]["path"], ["I. 引言", "A. 子章节"])
        self.assertIn("A. 子章节", [chapter["heading"] for chapter in full["chapters"]])
        related = full["related"]
        self.assertEqual(related["verification"], "registered_not_live_verified")
        self.assertEqual(related["versions"][0]["method_version"], "V0.1")
        self.assertEqual(related["checkpoints"][0]["checkpoint_sha256"], "b" * 64)
        self.assertEqual(related["evaluations"][0]["eval_id"], "eval001")

    def test_preview_is_side_effect_free_and_commit_creates_one_chapter_revision(self):
        original = self.draft.read_bytes()
        before = self.current()
        preview, payload = self.update(
            replace={"find": "这是摘要第一段，保留公式 $x^2$。", "replace": "这是摘要改写段。"}
        )
        self.assertEqual(preview[0], 200, preview[1])
        result = preview[1]
        self.assertEqual(result["status"], "preview")
        self.assertTrue(result["chapter_revision_only"])
        self.assertFalse(result["global_version_created"])
        self.assertNotEqual(result["preview_sha256"], "")
        self.assertEqual(self.current()["working_sha256"], before["working_sha256"])
        self.assertFalse(self.store.exists(), "Preview created a ledger")
        payload["preview"] = False
        payload["preview_sha256"] = result["preview_sha256"]
        status, committed = self.request("/api/paper-manuscripts/update", payload)
        self.assertEqual(status, 200, committed)
        self.assertEqual(committed["status"], "committed")
        self.assertTrue(committed["readback"]["verified"])
        after = self.current()
        self.assertEqual(after["working_sha256"], committed["working_sha256"])
        self.assertIn("这是摘要改写段。", after["text"])
        self.assertNotIn("这是摘要第一段", after["text"])
        self.assertEqual(
            after["text"].replace("这是摘要改写段。", "这是摘要第一段，保留公式 $x^2$。"),
            RAW,
        )
        self.assertEqual(self.draft.read_bytes(), original)
        with pm.ledger(self.store, False) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM revision").fetchone()[0], 1)
        history_status, history = self.request(
            "/api/paper-manuscripts/history?" + urlencode({"paper_id": "paper3"})
        )
        self.assertEqual(history_status, 200)
        self.assertEqual(history["total"], 1)
        self.assertEqual(history["revisions"][0]["reason"], "改写测试章节")
        self.assertNotIn("before", history["revisions"][0])

    def test_edits_require_unique_match_and_preserve_other_chapters(self):
        preview, _ = self.update(
            edits=[{"find": "子章节正文，含唯一段落。", "replace": "子章节正文已更新。"}],
            section=["I. 引言", "A. 子章节"],
        )
        self.assertEqual(preview[0], 200, preview[1])
        before = self.current()
        duplicate, _ = self.update(
            edits=[{"find": "x^2", "replace": "改动"}],
            section=["摘要"],
        )
        self.assertEqual(duplicate[0], 409, duplicate[1])
        missing, _ = self.update(
            edits=[{"find": "不存在的原文", "replace": "改动"}],
            section=["摘要"],
        )
        self.assertEqual(missing[0], 409, missing[1])
        ambiguous, _ = self.update(
            edits=[{"find": "摘要", "replace": "改动"}],
            section=["摘要"],
        )
        self.assertEqual(ambiguous[0], 409)
        self.assertEqual(self.current()["working_sha256"], before["working_sha256"])
        status, committed = self.commit(
            edits=[{"find": "子章节正文，含唯一段落。", "replace": "子章节正文已更新。"}],
            section=["I. 引言", "A. 子章节"],
        )
        self.assertEqual(status, 200, committed)
        after = self.current()
        self.assertEqual(
            after["text"],
            RAW.replace("子章节正文，含唯一段落。", "子章节正文已更新。"),
        )

    def test_history_pagination_rollback_and_appended_revision(self):
        status, first = self.commit(
            replace={"find": "这是摘要第一段，保留公式 $x^2$。", "replace": "这是摘要第一次修改。"}
        )
        self.assertEqual(status, 200, first)
        second = self.current()
        revert = RAW
        status, committed = self.commit(
            replace={"find": "这是摘要第一次修改。", "replace": "这是摘要第一段，保留公式 $x^2$。"}
        )
        self.assertEqual(status, 200, committed)
        status, history = self.request(
            "/api/paper-manuscripts/history?"
            + urlencode({"paper_id": "paper3", "limit": "1", "offset": "0", "include_text": "true"})
        )
        self.assertEqual(status, 200)
        self.assertEqual(history["total"], 2)
        self.assertEqual(len(history["revisions"]), 1)
        self.assertEqual(history["next_offset"], 1)
        self.assertIn("before", history["revisions"][0])
        rollback_preview, rollback_payload = self.update(
            rollback=first["revision_id"],
            section=["摘要"],
        )
        # The latest revision is already back to RAW; rolling back to the
        # first revision is a real no-op and must be refused.
        self.assertEqual(rollback_preview[0], 409)
        # Make a third edit, then preview a rollback to the second revision.
        status, third = self.commit(
            replace={"find": "这是摘要第一段，保留公式 $x^2$。", "replace": "这是摘要第三次修改。"}
        )
        self.assertEqual(status, 200, third)
        rollback_preview, rollback_payload = self.update(
            rollback=first["revision_id"],
            section=["摘要"],
        )
        self.assertEqual(rollback_preview[0], 200, rollback_preview[1])
        rollback_payload["preview"] = False
        rollback_payload["preview_sha256"] = rollback_preview[1]["preview_sha256"]
        status, rolled_back = self.request("/api/paper-manuscripts/update", rollback_payload)
        self.assertEqual(status, 200, rolled_back)
        self.assertTrue(rolled_back["chapter_revision_only"])
        self.assertEqual(self.current()["text"], revert)
        with pm.ledger(self.store, False) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM revision").fetchone()[0], 4)

    def test_stale_digest_bad_preview_and_ambiguous_flags(self):
        preview, payload = self.update(
            replace={"find": "这是摘要第一段，保留公式 $x^2$。", "replace": "改写。"}
        )
        self.assertEqual(preview[0], 200)
        stale = dict(payload)
        stale["expected_working_sha256"] = "0" * 64
        self.assertEqual(self.request("/api/paper-manuscripts/update", stale)[0], 409)
        missing_expected = {k: v for k, v in payload.items() if k != "expected_working_sha256"}
        self.assertEqual(self.request("/api/paper-manuscripts/update", missing_expected)[0], 409)
        contradictory = {**payload, "preview_sha256": "0" * 64}
        self.assertEqual(self.request("/api/paper-manuscripts/update", contradictory)[0], 400)
        no_digest = {**payload, "preview": False}
        self.assertEqual(self.request("/api/paper-manuscripts/update", no_digest)[0], 400)
        wrong_digest = {
            **payload,
            "preview": False,
            "preview_sha256": "0" * 64,
        }
        self.assertEqual(self.request("/api/paper-manuscripts/update", wrong_digest)[0], 409)
        self.assertEqual(self.current()["working_sha256"], payload["expected_working_sha256"])

    def test_heading_structure_is_protected_and_untouched_sections_are_byte_identical(self):
        preview, _ = self.update(
            text="### 另一个标题\n\n正文。\n", section=["摘要"]
        )
        self.assertEqual(preview[0], 400)
        preview, _ = self.update(
            text="## I. 引言\n\n正文。\n", section=["摘要"]
        )
        self.assertEqual(preview[0], 409)
        preview, _ = self.update(
            text="## " + "x" * 241 + "\n\n正文。\n", section=["摘要"]
        )
        self.assertEqual(preview[0], 400)
        preview, _ = self.update(
            text="## 摘要\n\n改写摘要。\n\n## 新章节\n\n正文。\n",
            section=["摘要"],
        )
        self.assertEqual(preview[0], 400)
        preview, _ = self.update(
            text="## 摘要\n\n改写摘要。\n\n## I. 引言\n\n这是引言第一段，包含图引用。\n",
            section=["摘要"],
        )
        self.assertEqual(preview[0], 400)
        status, committed = self.commit("## 摘要\n\n改写摘要。\n")
        self.assertEqual(status, 200, committed)
        after = self.current()["text"]
        self.assertEqual(
            after,
            RAW.replace(
                "## 摘要\n\n这是摘要第一段，保留公式 $x^2$。\n\n$$\ny = x^2\n$$\n\n",
                "## 摘要\n\n改写摘要。\n",
                1,
            ),
        )
        self.assertEqual(after.split("## 摘要", 1)[0], RAW.split("## 摘要", 1)[0])
        self.assertTrue(after.endswith(RAW.split("## I. 引言", 1)[1]))
        with pm.ledger(self.store, False) as db:
            row = db.execute("SELECT section_path, before_text, after_text FROM revision").fetchone()
        self.assertEqual(row["section_path"], '["摘要"]')
        self.assertTrue(row["before_text"].startswith("## 摘要\n"))

    def test_rename_parent_preserves_child_history_comments_and_rollback(self):
        parent = ["I. 引言"]
        child = parent + ["A. 子章节"]
        renamed_parent = ["I. Introduction"]
        renamed_child = renamed_parent + ["A. 子章节"]
        status, edited = self.commit(
            replace={"find": "子章节正文", "replace": "更新子章节正文"},
            section=child,
        )
        self.assertEqual(status, 200, edited)
        child_edit_id = edited["revision_id"]
        status, note = self.request(
            "/api/paper-manuscripts/comments",
            {**scope_of(self.paper), "section_path": child,
             "anchor_quote": "更新子章节正文", "body": "保留批注", "action": "create"},
            headers={"X-MemoryVLA-Paper-Intent": "manuscript-comments"},
        )
        self.assertEqual(status, 200, note)
        before = self.current()
        change = {"find": "## I. 引言", "replace": "## I. Introduction"}
        preview, _ = self.update(replace=change, section=parent)
        self.assertEqual(preview[0], 200, preview[1])
        self.assertEqual(preview[1]["new_section_path"], renamed_parent)
        self.assertEqual(self.current()["working_sha256"], before["working_sha256"])
        status, rename = self.commit(replace=change, section=parent)
        self.assertEqual(status, 200, rename)
        self.assertEqual(rename["section_path"], renamed_parent)
        self.assertEqual(rename["previous_section_path"], parent)
        self.assertFalse(rename["global_version_created"])
        current = self.current()
        self.assertEqual(current["text"], before["text"].replace("## I. 引言", "## I. Introduction", 1))
        self.assertEqual(current["comments"][0]["section_path"], renamed_child)
        status, history = self.request("/api/paper-manuscripts/history?" + urlencode({
            "paper_id": "paper3", "section_path": json.dumps(renamed_child),
        }))
        self.assertEqual(status, 200, history)
        self.assertEqual(history["revisions"][0]["revision_id"], child_edit_id)
        self.assertEqual(history["comments"][0]["body"], "保留批注")
        status, updated = self.request(
            "/api/paper-manuscripts/comments",
            {**scope_of(self.paper), "section_path": renamed_child,
             "anchor_quote": "更新子章节正文", "body": "仍可修改批注", "action": "update",
             "comment_id": note["comment"]["comment_id"],
             "expected_updated_at": note["comment"]["updated_at"]},
            headers={"X-MemoryVLA-Paper-Intent": "manuscript-comments"},
        )
        self.assertEqual(status, 200, updated)
        status, child_rename = self.commit(
            replace={"find": "### A. 子章节", "replace": "### A. Child"},
            section=renamed_child,
        )
        self.assertEqual(status, 200, child_rename)
        self.assertEqual(child_rename["section_path"], renamed_parent + ["A. Child"])
        status, rolled_back = self.commit(rollback=rename["revision_id"], section=renamed_parent)
        self.assertEqual(status, 200, rolled_back)
        self.assertEqual(rolled_back["section_path"], parent)
        self.assertIn("### A. Child", self.current()["text"])
        self.assertEqual(self.current()["comments"][0]["section_path"], parent + ["A. Child"])
        status, child_back = self.commit(
            rollback=child_rename["revision_id"], section=parent + ["A. Child"],
        )
        self.assertEqual(status, 200, child_back)
        self.assertEqual(child_back["section_path"], child)
        self.assertEqual(self.current()["text"], before["text"])

    def test_rename_top_level_and_edit_again(self):
        status, result = self.commit(
            replace={"find": "# 研究论文", "replace": "# Revised title"},
            section=["研究论文"],
        )
        self.assertEqual(status, 200, result)
        self.assertEqual(result["section_path"], ["Revised title"])
        status, result = self.commit(
            replace={"find": "## 摘要", "replace": "## Abstract"}, section=["摘要"]
        )
        self.assertEqual(status, 200, result)
        status, edit = self.commit(
            replace={"find": "这是摘要第一段", "replace": "新的摘要正文"}, section=["Abstract"]
        )
        self.assertEqual(status, 200, edit)
        with pm.ledger(self.store, False) as db:
            paths = [json.loads(row["section_path"]) for row in db.execute(
                "SELECT section_path FROM revision ORDER BY rowid"
            )]
        self.assertEqual(paths, [["研究论文"], ["摘要"], ["摘要"]])
        self.assertIn("## Abstract\n\n新的摘要正文", self.current()["text"])

    def test_comments_crud_are_scoped_and_read_back(self):
        current = self.current()
        payload = {
            **scope_of(self.paper),
            "section_path": ["摘要"],
            "anchor_quote": "这是摘要第一段",
            "body": "测试共享批注",
            "action": "create",
        }
        status, created = self.request(
            "/api/paper-manuscripts/comments", payload,
            headers={"X-MemoryVLA-Paper-Intent": "manuscript-comments"},
        )
        self.assertEqual(status, 200, created)
        comment = created["comment"]
        self.assertEqual(comment["body"], "测试共享批注")
        current = self.current()
        self.assertEqual(current["comments"][0]["body"], "测试共享批注")
        update = {
            **payload,
            "action": "update",
            "comment_id": comment["comment_id"],
            "expected_updated_at": comment["updated_at"],
            "body": "更新后的批注",
        }
        status, updated = self.request(
            "/api/paper-manuscripts/comments", update,
            headers={"X-MemoryVLA-Paper-Intent": "manuscript-comments"},
        )
        self.assertEqual(status, 200, updated)
        self.assertEqual(updated["comment"]["body"], "更新后的批注")
        stale = {**update, "expected_updated_at": comment["updated_at"], "body": "陈旧"}
        self.assertEqual(
            self.request(
                "/api/paper-manuscripts/comments", stale,
                headers={"X-MemoryVLA-Paper-Intent": "manuscript-comments"},
            )[0],
            409,
        )
        delete = {
            **scope_of(self.paper),
            "section_path": ["摘要"],
            "anchor_quote": "这是摘要第一段",
            "body": "",
            "action": "delete",
            "comment_id": updated["comment"]["comment_id"],
            "expected_updated_at": updated["comment"]["updated_at"],
        }
        status, deleted = self.request(
            "/api/paper-manuscripts/comments", delete,
            headers={"X-MemoryVLA-Paper-Intent": "manuscript-comments"},
        )
        self.assertEqual(status, 200, deleted)
        self.assertTrue(deleted["comment"]["deleted"])
        self.assertEqual(self.current()["comments"], [])
        missing_quote = {**payload, "anchor_quote": "不存在的原文"}
        self.assertEqual(
            self.request(
                "/api/paper-manuscripts/comments", missing_quote,
                headers={"X-MemoryVLA-Paper-Intent": "manuscript-comments"},
            )[0],
            409,
        )

    def test_json_headers_and_origin_are_strict(self):
        current = self.current()
        payload = {
            **scope_of(self.paper),
            "expected_working_sha256": current["working_sha256"],
            "section_path": ["摘要"],
            "text": "## 摘要\n\n新内容。\n",
            "reason": "测试",
        }
        status, _ = self.request(
            "/api/paper-manuscripts/update",
            json.dumps(payload).encode(),
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(status, 400)
        status, _ = self.request(
            "/api/paper-manuscripts/update",
            b'{"paper_id":"paper3","paper_id":"paper3"}',
        )
        self.assertEqual(status, 400)
        status, _ = self.request(
            "/api/paper-manuscripts/update",
            payload,
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(status, 403)
        status, _ = self.request(
            "/api/paper-manuscripts/update",
            payload,
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(status, 403)
        status, _ = self.request(
            "/api/paper-manuscripts/update",
            payload,
            headers={"X-Forwarded-For": "127.0.0.1"},
        )
        self.assertEqual(status, 403)
        status, _ = self.request(
            "/api/paper-manuscripts/update",
            payload,
            headers={"Content-Length": "1"},
        )
        self.assertEqual(status, 400)
        status, _ = self.request(
            "/api/paper-manuscripts/update",
            payload,
            headers={"Transfer-Encoding": "chunked"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(self.current()["working_sha256"], current["working_sha256"])

    def test_strict_queries_and_duplicate_section_paths(self):
        for path in (
            "/api/paper-manuscripts?paper_id=paper3",
            "/api/paper-manuscripts?unknown=1",
            "/api/paper-manuscripts/content?paper_id=paper3&paper_id=paper3",
            "/api/paper-manuscripts/history?paper_id=paper3&limit=0",
            "/api/paper-manuscripts/history?paper_id=paper3&unknown=1",
            "/api/paper-manuscripts/content?paper_id=paper3&section=[]",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.request(path)[0], 400)
        self.paper["manuscript_sha256"] = hashlib.sha256(
            (RAW + "\n## 摘要\n\n重复。\n").encode()
        ).hexdigest()
        self.draft.write_text(RAW + "\n## 摘要\n\n重复。\n", encoding="utf-8")
        self.write_manifest()
        status, duplicate = self.request(
            "/api/paper-manuscripts/content?" + urlencode({"paper_id": "paper3"})
        )
        self.assertEqual(status, 409)
        self.assertEqual(duplicate["ok"], False)

    def test_ambiguous_suffix_lookup_is_rejected(self):
        text = RAW + "\n## 同名\n\n甲。\n\n## 同名\n\n乙。\n"
        self.paper["manuscript_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        self.draft.write_text(text, encoding="utf-8")
        self.write_manifest()
        status, body = self.request(
            "/api/paper-manuscripts/content?"
            + urlencode({"paper_id": "paper3", "section": json.dumps(["同名"], ensure_ascii=False)})
        )
        self.assertEqual(status, 409, body)

    def test_fresh_ledger_creation_is_race_safe(self):
        def create():
            with pm.ledger(self.store, True) as db:
                self.assertIsNotNone(db)
            return True

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(lambda _: create(), range(4))), [True] * 4)
        with pm.ledger(self.store, False) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM revision").fetchone()[0], 0)

    def test_concurrent_commit_has_one_winner(self):
        preview, payload = self.update(
            replace={"find": "这是摘要第一段，保留公式 $x^2$。", "replace": "并发修改。"}
        )
        self.assertEqual(preview[0], 200, preview[1])
        payload["preview"] = False
        payload["preview_sha256"] = preview[1]["preview_sha256"]
        # Make a second operation race in a separate handler against the same store.
        def run():
            return self.request("/api/paper-manuscripts/update", payload)[0]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: run(), range(2)))
        self.assertEqual(sorted(results), [200, 409])
        with pm.ledger(self.store, False) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM revision").fetchone()[0], 1)


def second_current_revision_id(history, committed):
    # Kept for callers that need the second committed revision; the rollback
    # target in the test is the first revision, which restores the frozen text.
    return history["revisions"][1]["revision_id"] if len(history["revisions"]) > 1 else committed["revision_id"]


class ManuscriptHTTPFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "paper/traceability").mkdir(parents=True)
        (self.root / "paper/drafts").mkdir(parents=True)
        self.draft = self.root / "paper/drafts/paper_3.md"
        self.draft.write_text(RAW, encoding="utf-8")
        digest = hashlib.sha256(RAW.encode()).hexdigest()
        paper = {
            "paper_id": "paper3",
            "title": "HTTP Test",
            "manuscript": "paper/drafts/paper_3.md",
            "paper_revision": "a" * 40,
            "manuscript_sha256": digest,
            "current_revision": {"id": "rev-current", "label": "current"},
            "experiments": [],
        }
        (self.root / "paper/traceability/manifest.json").write_text(
            json.dumps({"schema": "paper-traceability-v1", "papers": [paper]})
        )
        self.paper = paper
        self.store = self.root / "private"
        root = self.root
        store = self.store

        class FixtureHandler(api.Handler):
            paper_manuscript_state_dir = store

            def log_message(self, *args):
                pass

        from unittest.mock import patch
        self.patch = patch.object(api, "PROJECT_ROOT", root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        self.thread = Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def stop(self):
        self.http.shutdown()
        self.thread.join(timeout=5)
        self.http.server_close()

    def call(self, path, method="GET", body=None, headers=None):
        request_headers = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode()
            request_headers.setdefault("Content-Type", "application/json")
        request = Request(
            self.url + path,
            data=data,
            headers=request_headers,
            method=method,
        )
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def test_http_list_content_and_comment_flow(self):
        status, listing = self.call("/api/paper-manuscripts")
        self.assertEqual(status, 200)
        self.assertEqual(listing["papers"][0]["paper_id"], "paper3")
        status, body = self.call("/api/paper-manuscripts/content?paper_id=paper3")
        self.assertEqual(status, 200)
        self.assertEqual(body["text"], RAW)
        status, _ = self.call(
            "/api/paper-manuscripts/content?paper_id=paper3",
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(status, 200)
        current = body
        payload = {
            **scope_of(self.paper),
            "expected_working_sha256": current["working_sha256"],
            "section_path": ["摘要"],
            "replace": {"find": "这是摘要第一段，保留公式 $x^2$。", "replace": "HTTP 修改。"},
            "reason": "HTTP 测试",
        }
        headers = {
            "Origin": self.url,
            "X-MemoryVLA-Paper-Intent": "manuscript-update",
        }
        status, preview = self.call("/api/paper-manuscripts/update", method="POST", body=payload, headers=headers)
        self.assertEqual(status, 200, preview)
        payload.update(preview=False, preview_sha256=preview["preview_sha256"])
        status, committed = self.call("/api/paper-manuscripts/update", method="POST", body=payload, headers=headers)
        self.assertEqual(status, 200, committed)
        status, after = self.call("/api/paper-manuscripts/content?paper_id=paper3")
        self.assertEqual(status, 200)
        self.assertIn("HTTP 修改。", after["text"])
        self.assertEqual(after["working_sha256"], committed["working_sha256"])

    def test_real_repo_empty_manifest_http_returns_200_empty(self):
        from unittest.mock import patch
        repo_root = Path(__file__).resolve().parents[1]
        with patch.object(api, "PROJECT_ROOT", repo_root):
            status, listing = self.call("/api/paper-manuscripts")
            self.assertEqual(status, 200, listing)
            self.assertTrue(listing["ok"])
            self.assertEqual(listing["papers"], [])
            self.assertEqual(listing["total"], 0)
            self.assertIsNone(listing["current_paper_id"])
            self.assertEqual(listing["current_selection"], "empty")
            self.assertTrue(listing["empty"])
            self.assertEqual(self.call("/api/paper-manuscripts/content?paper_id=paper3")[0], 404)


if __name__ == "__main__":
    unittest.main()
