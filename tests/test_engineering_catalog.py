import json
import tempfile
import unittest
from pathlib import Path
from workbench.experiments.engineering_catalog import engineering_catalog, REGISTRY
from workbench.experiments.research_graph import ResearchGraph


class EngineeringCatalogTest(unittest.TestCase):
    def test_registry_read_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / REGISTRY).parent.mkdir(parents=True)
            (root / "proof.md").write_text("evidence")
            row = dict(eng_id="eng001", legacy_run_id="legacy", report="proof.md", purpose="检查训练速度")
            (root / REGISTRY).write_text(json.dumps(dict(schema="b1k2026-engineering-registry-v1", records=[row])))
            self.assertEqual(engineering_catalog(root)["jobs"][0]["eng_id"], "eng001")
            self.assertEqual(engineering_catalog(root, "eng001")["report"], "evidence")
            with self.assertRaises(ValueError):
                engineering_catalog(root, "unknown")

    def test_graph_engineering_scope(self):
        topic = dict(id="rg-eng", kind="topic", parent=json.dumps(["engineering","b1k2026"]), scope="b1k2026", title="工程验收", note="检查训练是否正常", color=2, status="待验证", conclusion="")
        scheme = dict(topic, id="rg-scheme", kind="scheme", parent="rg-eng")
        ResearchGraph.validate(dict(revision=0, items=[topic,scheme], links=[dict(scope="b1k2026", record=json.dumps(["engineering_run","b1k2026","eng001"]), scheme="rg-scheme")], styles=[]))
