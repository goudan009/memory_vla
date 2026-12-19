import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from workbench.experiments.research_graph import GraphConflict, ResearchGraph
from workbench.experiments.research_line_memory import SCHEMA, FIELDS, append, catalog, read


class TestResearchLineMemory(unittest.TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.store = ResearchGraph(Path(self.scratch.name)/"graph.json")
        initial = self.store.read()
        for scope, suffix in [("b1k2026", "a"), ("libero", "b")]:
            root = json.dumps(["engineering", scope])
            item = dict(id="rg-"+suffix, kind="topic", parent=root, scope=scope,
                        title="同名主题", note="", color=None, status="待验证", conclusion="")
            initial["items"].append(item)
            scheme = {**item, "id":"rg-sub-"+suffix, "parent": item["id"], "kind":"scheme"}
            initial["items"].append(scheme)
            initial["links"].append(dict(scope=scope, scheme=scheme["id"],
                                         record=json.dumps(["eval",scope,"record-"+suffix])))
        self.store.save(initial)

    def note(self, key="rg-a", scope="b1k2026", rev=0):
        return dict(line=key, expected_scope=scope, expected_kind="topic", expected_revision=rev,
                    memory={k: ("only "+key if k=="verified" else "") for k in FIELDS})

    def test_scoped_listing_and_recovery(self):
        self.assertEqual([x["id"] for x in catalog(self.store,"libero")["items"]],
                         ["rg-b","rg-sub-b"])
        self.assertIsNone(read(self.store,"rg-a")["current"])
        with self.assertRaises(GraphConflict):
            append(self.store,self.note(scope="libero"))
        self.assertFalse((Path(self.scratch.name)/"research_line_memory.sqlite3").exists())
        self.assertEqual(append(self.store,self.note())["schema"],SCHEMA)
        self.assertEqual((Path(self.scratch.name)/"research_line_memory.sqlite3").stat().st_mode & 0o777, 0o600)
        self.assertEqual(append(self.store,self.note(rev=1))["revision"],1)
        self.assertIsNone(read(self.store,"rg-b")["current"])
        self.assertEqual(read(self.store,"rg-a")["record_refs"],[json.dumps(["eval","b1k2026","record-a"])])
        self.assertEqual(read(self.store,"rg-b")["record_refs"],[json.dumps(["eval","libero","record-b"])])

    def test_removed_or_rehomed_line_does_not_expose_previous_scope(self):
        append(self.store,self.note())
        g = self.store.read()
        for item in g["items"]:
            if item["id"] in ("rg-a","rg-sub-a"):
                item["scope"]="libero"
                if item["kind"]=="topic":
                    item["parent"]='["engineering","libero"]'
        g["links"] = [link for link in g["links"] if link["scheme"]!="rg-sub-a"]
        self.store.save(g)
        self.assertIsNone(read(self.store,"rg-a")["current"])
        with self.assertRaises(GraphConflict):
            append(self.store,self.note())
        g = self.store.read()
        g["items"] = [item for item in g["items"] if item["id"] not in ("rg-a","rg-sub-a")]
        self.store.save(g)
        with self.assertRaises(LookupError):
            read(self.store,"rg-a")


if __name__ == "__main__":
    unittest.main()
