from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from email.message import Message
from types import SimpleNamespace
import json
import unittest

from workbench.paper_revision_trash import BASE, handle


class HistoryTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "paper/traceability/manifest.json"
        self.file.parent.mkdir(parents=True)
        self.paper = dict(paper_id="test", title="Example", version_id="ref002",
                          manuscript="paper/drafts/test.md", paper_revision="a"*40,
                          manuscript_sha256="1"*64, current_revision=dict(id="latest", label="Now"),
                          historical_revisions=[dict(id=i, label=i, version_id=v, sha256="2"*64,
                              revision=c*40) for i,v,c in [("past","ref002","b"),("old","ref001","c")]],
                          experiments=[])
        self.file.write_text(json.dumps(dict(schema="paper-traceability-v1", papers=[self.paper])))
        self.initial = self.file.read_bytes()

    def call(self, action=None, item="past", rev="b", origin="http://127.0.0.1"):
        headers = Message()
        headers["Host"] = "127.0.0.1"
        data = json.dumps(dict(action=action, id=item, revision=rev*40, paper_id="test")).encode()
        if action:
            headers["Origin"] = origin
            headers["Content-Length"] = str(len(data))
            headers["Content-Type"] = "application/json"
            headers["X-MemoryVLA-Paper-Intent"] = "revision-trash"
        h = SimpleNamespace(path=BASE, headers=headers, rfile=BytesIO(data),
                            paper_history_state_dir=self.root/"history", client_address=("127.0.0.1", 80),
                            _json=lambda data, status=200:(status,data))
        return handle(h, self.root, write=bool(action))

    def test_recoverable(self):
        self.assertEqual(self.call(), (200, {"deleted":[]}))
        self.assertFalse((self.root/"history").exists())
        self.assertEqual(self.call("delete")[0], 200)
        self.assertEqual(self.call("delete"), self.call())
        self.assertEqual([x["id"] for x in self.call()[1]["deleted"]], ["past"])
        self.assertEqual(self.call("restore"), (200, {"deleted":[]}))
        self.assertEqual(self.call(), (200, {"deleted":[]}))
        self.assertEqual(self.initial, self.file.read_bytes())

    def test_protected(self):
        for key, rev in [("latest","a"), ("old","c"), ("past","c"), ("unknown","d")]:
            self.assertEqual(self.call("delete", key, rev)[0], 409)
        self.assertEqual(self.call("delete", origin="https://example.org")[0], 403)
        self.assertEqual(self.call("purge")[0], 400)
        self.assertEqual(self.call(), (200, {"deleted":[]}))

    def test_empty_manifest_returns_200_empty_deleted(self):
        self.file.write_text(json.dumps(dict(schema="paper-traceability-v1", papers=[])))
        self.assertEqual(self.call(), (200, {"deleted": []}))
        repo_root = Path(__file__).resolve().parents[1]
        headers = Message()
        headers["Host"] = "127.0.0.1"
        h = SimpleNamespace(path=BASE, headers=headers, rfile=BytesIO(b""),
                            paper_history_state_dir=self.root / "real-history",
                            client_address=("127.0.0.1", 80),
                            _json=lambda data, status=200: (status, data))
        self.assertEqual(handle(h, repo_root, write=False), (200, {"deleted": []}))
