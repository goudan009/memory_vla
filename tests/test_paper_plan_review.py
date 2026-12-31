"""Real Workbench entry-point tests. Every decision is a synthetic temp fixture; no jobs configured."""
import concurrent.futures
import hashlib
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from workbench.api import server as wb
from workbench.paper_plan_review import BASE, TAILNET_ORIGIN, _write_context


class PlanHTTP(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = self.root/"private"/"approvals"
        self.manuscript_store = self.root/"private"/"manuscripts"
        self.man = self.root/"paper/traceability/manifest.json"
        self.man.parent.mkdir(parents=True)
        self.md = self.root/"paper/drafts/demo.md"
        self.md.parent.mkdir(parents=True)
        self.md.write_text("# Test\n## Protocol\nA question.\n")
        sha = hashlib.sha256(self.md.read_bytes()).hexdigest()
        self.scope = dict(paper_id="test-paper", revision_id="v1", paper_revision="a"*40, manuscript_sha256=sha)
        self.p = dict(paper_id=self.scope["paper_id"], title="Synthetic proposal",
                      manuscript="paper/drafts/demo.md", paper_revision=self.scope["paper_revision"],
                      manuscript_sha256=sha, current_revision=dict(id="v1",label="test"), experiments=[
                          dict(claim_id="E2", question="Is the comparison informative?", anchors=[dict(revision_id="v1",heading="Protocol",quote="A question.")])],
                      future_plans=[dict(plan_id="plan-A",claim_id="E2",revision_id="v1",title="Test A",
                                         proposal="Compare two options.",acceptance="Report both results.",
                                         prerequisites=["Independent verification."])])
        self.save_registry()
        class FixtureHandler(wb.Handler):
            paper_plan_state_dir = self.store
            paper_manuscript_state_dir = self.manuscript_store
            def log_message(self, *args):
                pass
        project = patch.object(wb,"PROJECT_ROOT",self.root)
        project.start()
        self.addCleanup(project.stop)
        self.http = ThreadingHTTPServer(("127.0.0.1",0),FixtureHandler)
        self.thread = threading.Thread(target=self.http.serve_forever,daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)
        self.url = "http://127.0.0.1:"+str(self.http.server_port)
        self.hdr = {"Origin":self.url,"Content-Type":"application/json","X-MemoryVLA-Paper-Intent":"review-plan"}

    def stop(self):
        self.http.shutdown()
        self.thread.join()
        self.http.server_close()

    def save_registry(self):
        self.man.write_text(json.dumps(dict(schema="paper-traceability-v1",papers=[self.p])))

    def req(self, path, body=None, headers=None):
        request=Request(self.url+path, data=None if body is None else json.dumps(body).encode(),
                        headers={} if headers is None else headers,method="GET" if body is None else "POST")
        try:
            response=urlopen(request,timeout=5)
        except HTTPError as exc:
            response=exc
        with response:
            return response.status,json.load(response)

    def listing(self, **overrides):
        return self.req(BASE+"?"+urlencode({**self.scope,**overrides}))

    def decision(self, current, status, version=None, reason=""):
        return dict(**self.scope,plan_id=current["plan_id"],fingerprint=current["fingerprint"],
                    expected_version=current["version"] if version is None else version,
                    decision=status,reason=reason,confirmed=True)

    def post(self,body,hdr=None):
        return self.req(BASE+"/decision",body,self.hdr if hdr is None else hdr)

    def road_body(self, digit="a", version=0, **changes):
        entry = dict(date="2028-02-29", title="门把手阶段", status="planned", prs=["123"],
                     experiments=["Eval049"], conclusion="")
        return dict(scope=self.scope, id=digit*32, expected_version=version, entry=entry | changes)

    def road_get(self, **query):
        return self.req(BASE+"/roadmap?"+urlencode(self.scope | query))

    def road_post(self, body, **headers):
        return self.req(BASE+"/roadmap", body, self.hdr | {"X-MemoryVLA-Paper-Intent":"edit-roadmap"} | headers)

    def test_daily_read_legacy_and_new_stores_without_mutation(self):
        self.assertEqual(self.road_get()[1]["groups"], [])
        self.assertFalse(self.store.exists())
        p=self.listing()[1]["plans"][0]
        self.assertEqual(self.post(self.decision(p, "approved"))[0], 200)
        self.assertEqual(self.road_get()[1]["groups"], [])
        with sqlite3.connect(self.store/"decisions.sqlite3") as db:
            self.assertIsNone(db.execute("select name from sqlite_master where name='daily_roadmap'").fetchone())
        self.assertEqual(self.road_post(self.road_body())[0], 201)
        self.assertEqual(self.listing()[1]["plans"][0]["status"], "approved")

    def test_daily_group_sort_and_update(self):
        for digit,day in [("c","2027-12-30"),("b","2028-01-01"),("a","2027-12-30")]:
            st,r=self.road_post(self.road_body(digit,date=day))
            self.assertEqual((st,r["entry"]["version"]),(201,1))
        groups=self.road_get()[1]["groups"]
        self.assertEqual([g["date"] for g in groups],["2028-01-01","2027-12-30"])
        self.assertEqual([r["id"][0] for r in groups[1]["entries"]],["c","a"])
        self.assertEqual(self.road_get(order="asc")[1]["groups"], list(reversed(groups)))
        body=self.road_body("a",1,date="2028-01-01",status="done",conclusion="已复核",
                            prs=["1","1","37"],experiments=["T005","Eval049"])
        self.assertEqual(self.road_post(body)[1]["entry"]["version"],2)
        saved=self.road_get()[1]["groups"][0]["entries"][1]
        self.assertEqual((saved["conclusion"],saved["status"],saved["prs"]),("已复核","done",["1","37"]))
        self.assertEqual(saved["experiments"],["T005","Eval049"])
        self.assertEqual(self.road_post(body)[0],409)
        self.assertEqual(self.road_post(self.road_body("a"))[0],409)

    def test_daily_validations_and_security(self):
        for changes in [dict(date="2027-02-29"),dict(date="20280101"),dict(title=" "),
                        dict(status="approved"),dict(experiments=["x"+"z"*128]),dict(prs=["#2"])]:
            self.assertEqual(self.road_post(self.road_body(**changes))[0],400)
        self.assertEqual(self.road_get(order="unexpected")[0],400)
        self.assertEqual(self.road_post(self.road_body(),Origin="https://other.invalid")[0],403)
        self.assertEqual(self.road_post(self.road_body(),**{"X-MemoryVLA-Paper-Intent":"review-plan"})[0],403)
        st,private=self.req(BASE+"/roadmap?"+urlencode(self.scope),headers={"Host":"other.invalid"})
        self.assertEqual(st,403)
        self.assertNotIn("groups",private)
        self.assertEqual(self.road_post(self.road_body() | {"scope":self.scope | {"revision_id":"old"}})[0],409)
        self.assertFalse(self.store.exists())

    def test_daily_delete_is_controlled_and_versioned(self):
        row = self.road_body()
        delete = dict(scope=self.scope, id=row["id"], action="delete", expected_version=1)
        self.assertEqual(self.road_post(row)[0], 201)
        self.assertEqual(self.road_post(self.road_body("b", date="2028-03-01"))[0], 201)
        for request, status in [
            (delete | {"expected_version": 0}, 400),
            (delete | {"expected_version": True}, 400),
            (delete | {"entry": row["entry"]}, 400),
            (delete | {"scope": self.scope | {"paper_id": "unknown"}}, 404),
        ]:
            self.assertEqual(self.road_post(request)[0], status)
        self.assertEqual(self.road_post(delete, Origin="https://elsewhere.invalid")[0], 403)
        self.assertEqual(self.road_post(delete, **{"X-MemoryVLA-Paper-Intent": "review-plan"})[0], 403)
        self.assertEqual(self.road_post(self.road_body(version=1,status="done"))[0], 200)
        self.assertEqual(self.road_post(delete)[0], 409)
        self.assertEqual(self.road_get()[1]["groups"][1]["entries"][0]["status"], "done")
        deletion = delete | {"expected_version": 2}
        code, receipt = self.road_post(deletion)
        self.assertEqual((code, receipt), (200, dict(**self.scope, deleted=row["id"], version=3)))
        self.assertEqual([g["date"] for g in self.road_get()[1]["groups"]], ["2028-03-01"])
        self.assertEqual(self.road_post(deletion)[0], 409)
        self.assertEqual(self.road_post(row)[0], 409)
        self.assertEqual(self.road_post(self.road_body(version=3))[0], 409)

    def test_daily_concurrent_edits_cannot_overwrite(self):
        self.road_post(self.road_body())
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            statuses=list(pool.map(lambda s:self.road_post(self.road_body(version=1,status=s))[0],
                                   ["in_progress","blocked"]))
        self.assertEqual(sorted(statuses),[200,409])
        self.assertEqual(self.road_get()[1]["groups"][0]["entries"][0]["version"],2)

    def test_reads_are_side_effect_free_and_current_revision_only(self):
        st,out=self.listing()
        self.assertEqual(st,200)
        self.assertTrue(out["can_review"])
        self.assertEqual((out["plans"][0]["status"],out["plans"][0]["version"]),("pending",0))
        self.assertFalse(self.store.exists())
        self.assertEqual(self.listing(paper_id="unknown")[0],404)
        self.assertEqual(self.listing(revision_id="old")[0],409)
        self.assertEqual(self.listing(manuscript_sha256="b"*64)[0],409)
        self.md.write_text("changed!")
        self.assertEqual(self.listing()[0],409)
        self.assertFalse(self.store.exists())

    def test_durable_auditable_conflict_and_reversal(self):
        md=self.md.read_bytes(); reg=self.man.read_bytes()
        p=self.listing()[1]["plans"][0]; body=self.decision(p,"approved")
        st,out=self.post(body)
        self.assertEqual(st,200,out)
        self.assertEqual(self.post(body)[0],409)
        self.assertEqual(self.post(self.decision(out["plan"],"needs_revision",reason="Specify endpoint."))[0],200)
        p=self.listing()[1]["plans"][0]
        self.assertEqual([(x["version"],x["decision"]) for x in p["history"]],[(2,"needs_revision"),(1,"approved")])
        self.assertEqual(p["history"][0]["reason"],"Specify endpoint.")
        self.assertEqual(self.post(self.decision(p,"pending"))[1]["plan"]["status"],"pending")
        self.assertEqual(self.post(self.decision(p,"approved"))[0],409)
        path=self.store/"decisions.sqlite3"
        with sqlite3.connect(path) as db:
            self.assertEqual(db.execute("SELECT count(*), count(distinct fingerprint) FROM decision").fetchone(),(3,1))
        self.assertEqual(path.stat().st_mode & 0o777,0o600)
        self.assertEqual(self.store.stat().st_mode & 0o777,0o700)
        self.assertEqual((self.md.read_bytes(),self.man.read_bytes()),(md,reg))

    def test_failed_first_write_does_not_poison_state(self):
        p=self.listing()[1]["plans"][0]
        self.assertEqual(self.post(self.decision(p,"pending"))[0],409)
        self.assertEqual(self.listing()[1]["plans"][0]["version"],0)
        self.assertEqual(self.post(self.decision(p,"approved"))[0],200)

    def test_rejects_unconfirmed_foreign_or_stale_decisions(self):
        p=self.listing()[1]["plans"][0]; body=self.decision(p,"approved")
        for changes,expected in [
                ({"confirmed":False},400),({"decision":"run"},400),({"actor":"owner"},400),({"expected_version":True},400),
                ({"decision":"needs_revision"},400),({"plan_id":"none"},404),({"revision_id":"old"},409),
                ({"fingerprint":"b"*64},409)]:
            with self.subTest(changes=changes): self.assertEqual(self.post({**body,**changes})[0],expected)
        for headers in [{}, {**self.hdr,"Origin":"https://elsewhere.invalid"},
                        {**self.hdr,"Sec-Fetch-Site":"cross-site"},
                        {**self.hdr,"Origin":TAILNET_ORIGIN,"Host":"other.example"},
                        {**self.hdr,"X-MemoryVLA-Paper-Intent":"schedule"}]:
            self.assertEqual(self.post(body,headers)[0],403)
        hdr = {**self.hdr,"Host":"other.example","Origin":"https://other.example"}
        self.assertEqual(self.post(body,hdr)[0],403)
        self.assertFalse(self.store.exists())

    def test_changed_proposal_does_not_inherit_previous_approval(self):
        old=self.listing()[1]["plans"][0]
        self.assertEqual(self.post(self.decision(old,"approved"))[0],200)
        self.p["future_plans"][0]["acceptance"]="Change the definition of success."; self.save_registry()
        fresh=self.listing()[1]["plans"][0]
        self.assertNotEqual(fresh["fingerprint"],old["fingerprint"])
        self.assertEqual((fresh["status"],fresh["version"]),("pending",0))
        self.assertEqual(self.post(self.decision(old,"needs_revision",reason="Test."))[0],409)
        self.p["experiments"][0]["anchors"]=[]; self.save_registry()
        self.assertEqual(self.listing()[0],503)

    def test_relocating_claim_or_changing_question_invalidates_decision(self):
        old=self.listing()[1]["plans"][0]
        self.assertEqual(self.post(self.decision(old,"approved"))[0],200)
        self.p["experiments"][0]["question"]="Is it a distinct scientific claim?"; self.save_registry()
        fresh=self.listing()[1]["plans"][0]
        self.assertNotEqual(fresh["fingerprint"],old["fingerprint"])
        self.assertEqual(fresh["version"],0)
        self.assertEqual(self.post(self.decision(old,"needs_revision",reason="Different question."))[0],409)
        a=self.p["experiments"][0]["anchors"][0]; a["quote"]="Not in this paragraph."; self.save_registry()
        self.assertEqual(self.listing()[0],409)
        a["quote"]="A question."; a["heading"]="Wrong section"; self.save_registry()
        self.assertEqual(self.listing()[0],409)

    def test_registry_rechecked_after_waiting_for_write_lock(self):
        from contextlib import contextmanager
        from workbench import paper_plan_review as pr
        old=self.listing()[1]["plans"][0]; original=pr.ledger
        @contextmanager
        def changed_while_waiting(directory,write):
            with original(directory,write) as db:
                if write:
                    self.p["future_plans"][0]["acceptance"]="Updated before receipt.";self.save_registry()
                yield db
        with patch.object(pr,"ledger",changed_while_waiting):
            self.assertEqual(self.post(self.decision(old,"approved"))[0],409)
        self.assertEqual(self.listing()[1]["plans"][0]["version"],0)

    def test_untrusted_host_does_not_disclose_local_review_state(self):
        p=self.listing()[1]["plans"][0]
        self.assertEqual(self.post(self.decision(p,"needs_revision",reason="Private feedback"))[0],200)
        st,result=self.req(BASE+"?"+urlencode(self.scope),headers={"Host":"other.example"})
        self.assertEqual(st,200)
        self.assertFalse(result["can_review"])
        row=result["plans"][0]
        self.assertEqual((row["status"],row["version"],row["history"]),("private",None,[]))
        self.assertNotIn("Private feedback",json.dumps(result))
        self.assertEqual(self.listing()[1]["plans"][0]["status"],"needs_revision")

    def test_concurrent_confirmation_one_winner_and_restore_from_disk(self):
        p=self.listing()[1]["plans"][0]; body=self.decision(p,"approved")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(lambda _: self.post(body)[0],range(2)))
        self.assertEqual(sorted(results),[200,409])
        # Fresh Handler/new HTTP server reads the same host-local file.
        self.http.shutdown(); self.thread.join(); self.http.server_close()
        self.http=ThreadingHTTPServer(("127.0.0.1",0),self.http.RequestHandlerClass)
        self.thread=threading.Thread(target=self.http.serve_forever,daemon=True); self.thread.start()
        self.url="http://127.0.0.1:"+str(self.http.server_port)
        self.assertEqual(self.listing()[1]["plans"][0]["status"],"approved")
        self.assertEqual(self.listing()[1]["plans"][0]["version"],1)

    def test_cleartext_or_untrusted_peer_never_writable(self):
        from email.message import Message
        from types import SimpleNamespace
        h=SimpleNamespace(headers=Message(), client_address=("10.0.0.7",8888))
        h.headers["Host"]="localhost"
        h.headers["X-Forwarded-For"]="127.0.0.1"
        self.assertFalse(_write_context(h,"http://localhost"))
        hdr={**self.hdr,"Host":TAILNET_ORIGIN.split("//")[1],"Origin":TAILNET_ORIGIN}
        body=self.decision(self.listing()[1]["plans"][0],"approved")
        with patch.dict(os.environ,{"MEMORYVLA_PAPER_REVIEW_TRUSTED_ORIGIN":TAILNET_ORIGIN}):
            self.assertEqual(self.post(body,{**hdr,"Origin":hdr["Origin"].replace("https://","http://")})[0],403)
            self.assertEqual(self.post(body,hdr)[0],200)
        with patch.dict(os.environ,{"MEMORYVLA_PAPER_REVIEW_TRUSTED_ORIGIN":""}):
            self.assertEqual(self.post(body,hdr)[0],403)

    def test_corrupt_existing_database_fails_closed_no_reset(self):
        self.store.mkdir(mode=0o700,parents=True)
        db=self.store/"decisions.sqlite3"
        db.write_bytes(b"damaged");db.chmod(0o600)
        self.assertEqual(self.listing()[0],503)
        self.assertEqual(db.read_bytes(),b"damaged")

    def test_empty_manifest_returns_200_empty_state_and_404_for_unknown_scope(self):
        self.man.write_text(json.dumps(dict(schema="paper-traceability-v1", papers=[])))
        self.md.unlink()
        st, out = self.req(BASE)
        self.assertEqual(st, 200, out)
        self.assertEqual(out["plans"], [])
        self.assertFalse(out["can_review"])
        self.assertTrue(out["empty"])
        self.assertIsNone(out["paper_id"])
        self.assertEqual(self.listing()[0], 404)
        repo_root = Path(__file__).resolve().parents[1]
        with patch.object(wb, "PROJECT_ROOT", repo_root):
            st, out = self.req(BASE)
            self.assertEqual(st, 200, out)
            self.assertEqual(out["plans"], [])
            self.assertTrue(out["empty"])
            self.assertEqual(self.listing()[0], 404)

    def test_local_draft_allows_plan_get_and_roadmap_while_keeping_decisions_fail_closed(self):
        from workbench import paper_manuscript as manuscripts
        self.man.write_text(json.dumps(dict(schema="paper-traceability-v1", papers=[])))
        text = "# Draft Title\n## I. Introduction\nWorking copy text.\n"
        digest = manuscripts._sha256_text(text)
        draft_scope = dict(
            paper_id="local-draft-paper",
            revision_id="draft-initial",
            paper_revision="draft:" + digest,
            manuscript_sha256=digest,
        )
        # Absent manuscript store returns 404 without creating any files.
        self.assertEqual(self.req(BASE + "?" + urlencode(draft_scope))[0], 404)
        self.assertFalse(self.manuscript_store.exists())
        with manuscripts.ledger(self.manuscript_store, True) as db:
            db.execute(
                "INSERT INTO draft VALUES(?,?,?,?,?)",
                ("local-draft-paper", "Draft Title", text, digest, "2026-12-31T00:00:00+00:00"),
            )
        # Valid local_draft GET /api/paper-plan-review returns 200 with empty plans & can_review=True.
        st, out = self.req(BASE + "?" + urlencode(draft_scope))
        self.assertEqual(st, 200, out)
        self.assertEqual(out["plans"], [])
        self.assertTrue(out["can_review"])
        self.assertEqual(out["paper_revision"], draft_scope["paper_revision"])
        # Valid local_draft GET/POST /api/paper-plan-review/roadmap succeeds.
        st, road = self.req(BASE + "/roadmap?" + urlencode(draft_scope))
        self.assertEqual(st, 200, road)
        self.assertEqual(road["groups"], [])
        road_hdr = {**self.hdr, "X-MemoryVLA-Paper-Intent": "edit-roadmap"}
        st, saved = self.req(BASE + "/roadmap", dict(
            scope=draft_scope, id="a" * 32, expected_version=0,
            entry=dict(date="2026-12-31", title="Draft roadmap item", status="in_progress",
                       prs=["150"], experiments=["eval088"], conclusion="Verified."),
        ), road_hdr)
        self.assertEqual(st, 201, saved)
        st, road = self.req(BASE + "/roadmap?" + urlencode(draft_scope))
        self.assertEqual(st, 200, road)
        self.assertEqual(len(road["groups"]), 1)
        # Mismatched local_draft fields return 404 (not 200); malformed paper_revision still 400.
        for bad, code in [
            (dict(draft_scope, paper_id="missing-draft"), 404),
            (dict(draft_scope, revision_id="draft-v2"), 404),
            (dict(draft_scope, manuscript_sha256="0" * 64), 404),
            (dict(draft_scope, paper_revision="draft:" + "0" * 64), 404),
            (dict(draft_scope, paper_revision=digest), 400),
        ]:
            with self.subTest(bad=bad, code=code):
                self.assertEqual(self.req(BASE + "?" + urlencode(bad))[0], code)
                self.assertEqual(self.req(BASE + "/roadmap?" + urlencode(bad))[0], code)
        # POST /api/paper-plan-review/decision remains fail-closed 404 for local_draft.
        st, dec = self.post(dict(
            **draft_scope, plan_id="plan-A", fingerprint="a" * 64,
            expected_version=0, decision="approved", reason="", confirmed=True,
        ))
        self.assertEqual(st, 404, dec)

        # A mismatched body or untrusted caller never exposes a validated draft.
        st, private = self.req(BASE + "?" + urlencode(draft_scope), headers={"Host": "other.invalid"})
        self.assertEqual(st, 403)
        self.assertNotIn("plans", private)
        with manuscripts.ledger(self.manuscript_store, True) as db:
            db.execute("UPDATE draft SET text=? WHERE paper_id=?", ("stale content", "local-draft-paper"))
        self.assertEqual(self.req(BASE + "?" + urlencode(draft_scope))[0], 503)
        self.assertEqual(self.req(BASE + "/roadmap?" + urlencode(draft_scope))[0], 503)
