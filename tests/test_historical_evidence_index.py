"""No network, no Workbench service, and no job starts."""
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from workbench.artifacts import historical_evidence_index as history
from workbench.artifacts.evidence_store import EvidenceStore, INLINE
from workbench.artifacts.training_history_payloads import HistoricalTrainingPayloads
from workbench.experiments.submissions import submission_path


class HistoricalEvidenceIndexTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.r=Path(tmp.name).resolve()
        self.run="reports/training/runs/a100/train021/baseline"
        self.snap=self.run+"/latest.json"
        self.large=self.run+"/events/1234-5678/workbench.json"
        self.meta="reports/training/evaluations/0123456789abcdef/origin.json"
        self.episodes="reports/training/evaluations/0123456789abcdef/episodes.jsonl"
        self.alias=self.run+"/evaluations/0123456789abcdef/origin.json"
        self.raw_alias=self.run+"/evaluations/0123456789abcdef/episodes.jsonl"
        self.sources={
            self.snap: b'{"job":{"status":"complete"}}\n',
            self.large: b'{"measurements":"'+b"x"*(INLINE+200)+b'"}\n',
            self.meta: b'{"workbench_job_id":"0123456789ab"}\n',
            self.episodes: b'{"run_episode":1,"held":false}\n',
        }
        self.git("init","-q")
        for name,data in self.sources.items():
            p=self.r/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(data)
        self.git("add","reports")
        self.git("-c","user.name=Test","-c","user.email=fixture@example.invalid",
                 "commit","-qm","original archive")
        self.rev=self.git("rev-parse","HEAD").strip()
        self.index={"schema":1,"commit":self.rev,"paths":{
            self.snap:["training","train021",*self.signature(self.snap)],
            self.large:["training","train021",*self.signature(self.large)],
            self.meta:["evaluation","0123456789ab",*self.signature(self.meta)],
        },"aliases":{
            self.alias:[self.meta,*self.signature(self.meta)],
            self.raw_alias:[self.episodes,*self.signature(self.episodes)],
        }}
        (self.r/history.INDEX).write_text(json.dumps(self.index))

    def git(self,*args):
        return subprocess.check_output(["git","-C",str(self.r),*args],text=True)

    def signature(self,name):
        raw=self.sources[name]
        return hashlib.sha256(raw).hexdigest(),len(raw)

    def remove_sources(self):
        for name in self.sources:
            (self.r/name).unlink()

    def test_exact_seed_and_old_paths_without_duplicate_raw_bytes(self):
        self.remove_sources()
        self.assertFalse(submission_path(self.r).exists())
        # Missing DB reads do not create it; fixed original bytes suffice.
        self.assertEqual(history.read_missing(self.r,self.r/self.alias),self.sources[self.meta])
        self.assertFalse(submission_path(self.r).exists())
        self.assertEqual(history.pinned_reference(self.r,self.r/self.alias),(self.rev,self.meta))
        got=history.hydrate(self.r)
        self.assertEqual((got["verified_structured_paths"],got["inline_structured_paths"],
                          got["git_structured_paths"],got["verified_legacy_aliases"]),(3,2,1,2))
        self.assertEqual(got,history.hydrate(self.r))
        with sqlite3.connect(submission_path(self.r)) as db:
            self.assertEqual(db.execute("select count(*) from workbench_evidence_refs_v1").fetchone(),(3,))
            self.assertEqual(db.execute("select count(*) from workbench_evidence_objects_v1 "
                                        "where codec='pinned_git' and inline_blob is null").fetchone(),(1,))
        # The canonical alias uses the same SQLite body when Git is offline.
        with patch.object(history,"_git",side_effect=AssertionError("should not read Git")):
            self.assertEqual(history.read_registered_history(self.r,self.r/self.snap),self.sources[self.snap])
            self.assertEqual(history.read_missing(self.r,self.r/self.alias),self.sources[self.meta])
        self.assertEqual(history.read_missing(self.r,self.r/self.large),self.sources[self.large])
        self.assertEqual(history.read_missing(self.r,self.r/self.raw_alias),self.sources[self.episodes])
        self.assertEqual(history.list_entries(self.r,self.r/'reports/training','runs/*/*/*/latest.json'),
                         [self.r/self.snap])
        self.assertEqual(history.list_entries(self.r,self.r/'reports/training','runs/*/latest.json'),[])
        self.assertEqual(history.list_entries(self.r,self.r/'reports/training','**/origin.json'),
                         sorted([self.r/self.alias,self.r/self.meta]))

    def test_existing_new_live_latest_first_but_an_unknown_record_is_not_fabricated(self):
        p=self.r/self.snap
        p.write_bytes(b'{"job":{"status":"running"}}')
        self.assertEqual(history.read_registered_history(self.r,p),p.read_bytes())
        self.assertIsNone(history.pinned_reference(self.r,self.r/"reports/training/unknown.json"))
        with self.assertRaises(FileNotFoundError):
            history.read_registered_history(self.r,self.r/"reports/training/unknown.json")
        with self.assertRaises(ValueError):
            history.read_registered_history(self.r,p,expected_sha=self.signature(self.snap)[0])

    def test_corrupt_cache_does_not_silently_use_git_and_alias_validation_is_strict(self):
        history.hydrate(self.r)
        self.remove_sources()
        with sqlite3.connect(submission_path(self.r)) as db:
            db.execute("update workbench_evidence_objects_v1 set inline_blob=? where sha256=?",
                       (b"corrupt",self.signature(self.snap)[0]))
        with self.assertRaises(OSError):
            history.read_missing(self.r,self.r/self.snap)
        self.index['aliases'][self.alias][0]=self.episodes  # different basename is not an alias
        (self.r/history.INDEX).write_text(json.dumps(self.index))
        with self.assertRaisesRegex(ValueError,"evaluation alias"):
            history.catalog(self.r)

    def test_existing_archive_readiness_hydrates_once_per_catalog(self):
        archive=HistoricalTrainingPayloads(self.r)
        self.assertFalse(archive.paths)
        proof=archive.deployment_receipt()
        self.assertEqual(proof["status"],"verified")
        self.assertEqual(proof["verified_structured_paths"],3)
        with patch.object(history,"hydrate",side_effect=AssertionError("not incremental work")):
            self.assertEqual(archive.deployment_receipt(proof),proof)

    def test_verified_git_object_can_be_promoted_if_exact_native_file_arrives(self):
        history.hydrate(self.r)
        store=EvidenceStore(self.r)
        store.seal_file("benchmark","replayed","same.json",self.r/self.large)
        with patch.object(history,"_git",side_effect=AssertionError("should not read Git")):
            self.assertEqual(history.read_missing(self.r,self.r/self.large),self.sources[self.large])
