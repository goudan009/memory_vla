"""Small fixtures for the native evidence storage seam; no agent or GPU calls."""
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from workbench.artifacts.evidence_store import EvidenceStore, INLINE
from workbench.experiments.submissions import SubmissionRegister, submission_path
from workbench.jobs.benchmarks import BenchmarkManager


class EvidenceStoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = EvidenceStore(self.root)

    def test_inline_dedup_uses_same_database_and_legacy_dispatch_remains_exact(self):
        receipt = {"job_id": "old-job"}
        register = SubmissionRegister(submission_path(self.root))
        register.submit("evaluation","request-1",{"task":40},lambda:receipt)
        body = b'{"stage":"grab","observed":true}'
        a = self.store.seal_bytes("evaluation","old-job","report.json",body)
        b = self.store.seal_bytes("evaluation","another-job","report.json",body)
        self.assertEqual(a,b)
        self.assertTrue(a["inline"])
        self.assertFalse(self.store.objects.exists())
        reloaded = EvidenceStore(self.root)
        self.assertEqual(reloaded.read_bytes("evaluation","old-job","report.json"),body)
        self.assertEqual(register.lookup("evaluation","request-1",{"task":40}),receipt)
        with sqlite3.connect(submission_path(self.root)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM workbench_evidence_objects_v1").fetchone(),(1,))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM workbench_evidence_refs_v1").fetchone(),(2,))
        with self.assertRaisesRegex(ValueError,"cannot be overwritten"):
            reloaded.seal_bytes("evaluation","old-job","report.json",b"replacement")
        self.assertEqual(reloaded.read_bytes("evaluation","old-job","report.json"),body)

    def test_external_text_and_hdf5_like_binary_restore_exactly_and_dedupe(self):
        raw_text = (b'{"control_tick":1,"held":false}\n' * 5000)
        raw_hdf = b"\x89HDF\r\n\x1a\n\0" + bytes(range(256))*400
        for name,data,codec in [("trace.jsonl",raw_text,"gzip"),("raw.hdf5",raw_hdf,"raw")]:
            original = self.root/name
            original.write_bytes(data)
            a = self.store.seal_file("evaluation","one",name,original)
            b = self.store.seal_file("training","two",name,original)
            self.assertEqual((a["codec"],a["inline"],b),(codec,False,a))
            path = self.store.objects/f"{a['sha256']}.{codec}"
            self.assertTrue(path.is_file())
            if codec == "gzip":
                self.assertLess(path.stat().st_size,len(data)//5)
            else:
                self.assertEqual(path.read_bytes(),data)
            target = self.root/("restored-"+name)
            self.assertEqual(self.store.restore_file("evaluation","one",name,target),
                             hashlib.sha256(data).hexdigest())
            self.assertEqual(target.read_bytes(),data)
            self.assertEqual(original.read_bytes(),data)
            with self.assertRaises(FileExistsError):
                self.store.restore_file("evaluation","one",name,target)
        self.assertEqual(len(list(self.store.objects.iterdir())),2)

    def test_corruption_missing_objects_and_budget_are_not_silent(self):
        source = self.root/"raw.hdf5"
        source.write_bytes(b"\0"*(INLINE+1))
        rec = self.store.seal_file("training","native1","raw.hdf5",source)
        blob = self.store.objects/f'{rec["sha256"]}.raw'
        with self.assertRaisesRegex(ValueError,"small-read limit"):
            self.store.read_bytes("training","native1","raw.hdf5",limit=INLINE)
        blob.write_bytes(b"x"*(INLINE+1))
        target = self.root/"bad-restore"
        with self.assertRaisesRegex(ValueError,"do not match"):
            self.store.restore_file("training","native1","raw.hdf5",target)
        self.assertFalse(target.exists())
        blob.unlink()
        with self.assertRaisesRegex(OSError,"object is missing") as err:
            self.store.read_bytes("training","native1","raw.hdf5")
        self.assertNotIsInstance(err.exception,FileNotFoundError)

    def test_read_before_any_archive_does_not_create_the_db(self):
        with self.assertRaises(FileNotFoundError):
            self.store.read_bytes("benchmark","job","report.json")
        self.assertFalse(submission_path(self.root).exists())
        with self.assertRaises(ValueError):
            self.store.seal_bytes("benchmark","job","../report.json",b"not permitted")
        physical = self.root/"real"
        physical.write_bytes(b"bytes")
        (self.root/"redirect").symlink_to(physical)
        with self.assertRaisesRegex(ValueError,"redirected"):
            self.store.seal_file("benchmark","job","report.json",self.root/"redirect")
        self.assertFalse(submission_path(self.root).exists())

    def test_original_benchmark_detail_preserves_id_old_payload_and_log(self):
        manager = BenchmarkManager(self.root)
        rid = "20261220-195216-a834b2ad"
        run = manager.runs/rid
        run.mkdir(parents=True)
        plan = dict(id=rid,created_at="2026-12-20",title="workbench report",
                    config={"kind":"b1k2026_stage_restore"},
                    stages=[{"name":"stages","report":"summary.json"},
                            {"name":"unavailable optional","report":"missing.json"}])
        (run/"plan.json").write_text(json.dumps(plan))
        (run/"state.json").write_text(json.dumps({"status":"complete"}))
        (run/"worker.log").write_text("native log remains native")
        original = b'{"passed":true, "proof":{"source_sha":"native"}, "steps":2610}\n'
        summary = run/"summary.json"
        summary.write_bytes(original)
        before = manager.detail({"run":rid})
        from io import StringIO
        from workbench.jobs.benchmark_worker import _finalized_report
        _finalized_report(self.root,run,plan,plan["stages"][0],0,StringIO())
        self.assertEqual(summary.read_bytes(),original)  # no implicit removal
        moved = run/"offline-held-copy.json"
        summary.rename(moved)  # an isolated fixture, not a production action
        self.assertEqual(manager.detail({"run":rid}),before)
        self.assertEqual(moved.read_bytes(),original)
        # A terminal archive must not give a restarted/incomplete run a false
        # result when the prior reference exists and no live receipt is present.
        (run/"state.json").write_text(json.dumps({"status":"running","completed":0}))
        self.assertEqual(manager.detail({"run":rid})["reports"],[])
        restored = self.store.restore_file("benchmark",rid,"summary.json",summary)
        self.assertEqual(restored,hashlib.sha256(original).hexdigest())
        self.assertEqual(summary.read_bytes(),original)
        self.assertEqual(manager.detail({"run":rid})["reports"],before["reports"])


    def test_registered_worker_bundles_reports_and_avoids_only_redundant_unit_json(self):
        import os
        import subprocess
        import sys
        executable = Path(__file__).resolve().parents[1]/"workbench/jobs/benchmark_worker.py"
        xml = '<testsuite tests="2" failures="0" errors="0" skipped="0"/>'
        small_native = '{"passed":true,"source":"existing stage file"}'
        old_root = self.root/"legacy"
        submission_path(old_root).mkdir(parents=True)  # simulate unavailable shared DB
        new_root = self.root/"new"
        seed = SubmissionRegister(submission_path(new_root))
        seed.submit("evaluation","existing-registry",{"task":40},lambda:{"job_id":"existing"})
        counts={}
        reports={}
        for name,root in (("legacy",old_root),("new",new_root)):
            manager=BenchmarkManager(root)
            for i in range(4):
                rid="20261220-195216-"+f"{i:08x}"
                run=manager.runs/rid
                run.mkdir(parents=True)
                def stage(which,file_name,body,unit=False):
                    return dict(name=which,report=file_name,unit=unit,argv=[
                        sys.executable,"-c","from pathlib import Path; import sys; "
                        "Path(sys.argv[1]).write_text(sys.argv[2])",
                        "{run}/"+("unit.xml" if unit else file_name),body])
                p=dict(id=rid,created_at="2026-12-20",title="CPU receipt fixture",
                    config={"kind":"network"},stages=[
                        stage("unit summary","unit.json",xml,True),
                        stage("remaining native evidence","native.json",small_native)])
                (run/"plan.json").write_text(json.dumps(p))
                subprocess.run([sys.executable,str(executable),"--root",str(root),"--run",str(run)],
                               env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"),check=True,timeout=10)
                value=manager.detail({"run":rid})
                self.assertEqual(value["job"]["status"],"complete")
                self.assertEqual(value["job"]["id"],rid)
                reports[name]=value["reports"]
                self.assertEqual((run/"unit.xml").read_text(),xml)
                self.assertEqual((run/"native.json").read_text(),small_native)
                if name=="new":
                    self.assertEqual(EvidenceStore(root).read_bytes("benchmark",rid,"native.json"),
                                     small_native.encode())
                    self.assertFalse((run/"unit.json").exists())
                else:
                    self.assertTrue((run/"unit.json").is_file())
            counts[name]=sum(p.is_file() for p in manager.runs.rglob("*"))
        self.assertEqual(reports["legacy"],reports["new"])
        self.assertEqual(counts,{"legacy":24,"new":20})
        # Even across four experiments, the two equal immutable result bodies
        # are represented just once each, in the already-existing registry DB.
        with sqlite3.connect(submission_path(new_root)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM workbench_evidence_refs_v1").fetchone(),(8,))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM workbench_evidence_objects_v1").fetchone(),(2,))
        self.assertEqual(list(new_root.rglob("*.sqlite3")),[submission_path(new_root)])
        # A read outage also degrades: recreate only this known derivative
        # from original JUnit + the existing closed stage outcome.
        database=submission_path(new_root)
        database.rename(database.with_suffix(".temporarily-offline"))
        manager=BenchmarkManager(new_root)
        self.assertEqual(manager.detail({"run":"20261220-195216-00000003"})["reports"],reports["legacy"])
        self.assertFalse(database.exists())


    def test_busy_or_corrupt_existing_database_does_not_fail_the_native_worker(self):
        from io import StringIO
        from time import monotonic
        from workbench.jobs.benchmark_worker import _finalized_report
        for failure in ("busy","corrupt"):
            with self.subTest(failure=failure):
                root=self.root/failure
                run=root/"20261220-195216-01234567"
                run.mkdir(parents=True)
                (run/"unit.xml").write_text('<testsuite tests="1" failures="0" errors="0"/>')
                expected=dict(type="unit",passed=True,tests=1,failures=0,errors=0,skipped=0)
                conn=None
                database=submission_path(root)
                try:
                    if failure=="busy":
                        SubmissionRegister(database).submit("evaluation","existing",{"task":40},
                                                         lambda:{"job_id":"previous"})
                        conn=sqlite3.connect(database)
                        conn.execute("BEGIN EXCLUSIVE")
                    else:
                        database.parent.mkdir(parents=True)
                        database.write_bytes(b"not a SQLite file")
                    start=monotonic()
                    log=StringIO()
                    result=_finalized_report(root,run,{"id":run.name},{"unit":True,"report":"unit.json"},0,log)
                    self.assertLess(monotonic()-start,3)
                    self.assertEqual(result,expected)
                    self.assertEqual(json.loads((run/"unit.json").read_bytes()),expected)
                    self.assertIn("保留原生",log.getvalue())
                finally:
                    if conn:
                        conn.close()

    def test_concurrent_seals_do_not_replace_a_frozen_reference(self):
        from concurrent.futures import ThreadPoolExecutor
        same=("benchmark","existing-native-id","report.json")
        self.store.seal_bytes(*same,b"winner")
        def seal(data):
            try:
                return self.store.seal_bytes(*same,data)["sha256"]
            except ValueError as exc:
                return str(exc)
        with ThreadPoolExecutor(max_workers=4) as workers:
            values=list(workers.map(seal,[b"winner",b"other",b"winner",b"other"]))
        self.assertEqual(values[::2],[hashlib.sha256(b"winner").hexdigest()]*2)
        self.assertTrue(all("cannot be overwritten" in v for v in values[1::2]))
        self.assertEqual(self.store.read_bytes(*same),b"winner")
        with sqlite3.connect(submission_path(self.root)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM workbench_evidence_refs_v1").fetchone(),(1,))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM workbench_evidence_objects_v1").fetchone(),(1,))


if __name__ == "__main__":
    unittest.main()
