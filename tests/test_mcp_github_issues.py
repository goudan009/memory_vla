from __future__ import annotations

import json
import os
import httpx
from contextlib import nullcontext
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from workbench.mcp import github_issues as issues, server
from workbench.mcp.workbench_client import WorkbenchError


REPO = {"full_name":issues.REPO, "has_issues":True, "private":False, "archived":False}
REQ = {"op":"create","title":"修复测试","body":"# 说明\n\n内容。"}
ROW = {"repository_url":f"https://api.github.com/repos/{issues.REPO}",
       "html_url":f"https://github.com/{issues.REPO}/issues/123",
       "number":123,"title":REQ["title"],"body":REQ["body"],"state":"open"}


def fake_api(method, endpoint, payload=None):
    if (method, endpoint) == ("GET", "user"):
        return {"login":"example"}
    if (method, endpoint) == ("GET", f"repos/{issues.REPO}"):
        return REPO
    if (method, endpoint) == ("POST", issues.ENDPOINT):
        assert payload == issues.normalize(REQ)
        return ROW
    if (method, endpoint) == ("GET", issues.ENDPOINT + "/123"):
        return ROW
    raise AssertionError((method,endpoint))


class IssueTests(unittest.TestCase):
    def test_preview_only_and_exact_readback(self):
        with patch.object(issues,"_api",side_effect=fake_api) as api:
            preview=issues.prepare(REQ)
            self.assertEqual(preview["request"],issues.normalize(REQ))
            self.assertTrue(preview["access"]["authenticated"])
            self.assertFalse(preview["created"])
            self.assertEqual([r.args[0] for r in api.call_args_list],["GET","GET"])
            with self.assertRaises(WorkbenchError) as invalid:
                issues.execute({**REQ,"title":"changed"},preview["preview_sha256"])
            self.assertEqual(invalid.exception.code,"preview_mismatch")
            self.assertEqual(api.call_count,2)
            result=issues.execute(REQ,preview["preview_sha256"])
            self.assertEqual(result["issue"],{"number":123,"url":ROW["html_url"]})
            self.assertTrue(result["readback_verified"])
            self.assertEqual([r.args[0] for r in api.call_args_list].count("POST"),1)

    def test_strict_fixed_scope_and_reject_invalid(self):
        for request in ({"op":"read"}, {"op":"create","title":" "},
                        {**REQ,"repository":"other/repo"}, {**REQ,"url":"https://example.org"},
                        {**REQ,"title":"multiple\nlines"}, {**REQ,"body":"a"*61000+"京"*1000},
                        {**REQ,"body":5}, {**REQ,"body":"\x00"}):
            with self.subTest(request=str(request)[:80]), self.assertRaises(WorkbenchError):
                issues.normalize(request)
        with patch.object(issues.subprocess,"run") as run:
            for method,path in (("POST","repos/other/repo/issues"),("DELETE",issues.ENDPOINT+"/1"),
                                ("GET","https://example.org"),("GET",issues.ENDPOINT+"/../../user")):
                with self.assertRaises(WorkbenchError):
                    issues._api(method,path,{} if method=="POST" else None)
            run.assert_not_called()

    @patch.object(issues, "_read_token", return_value=None)
    @patch.object(issues, "_github_cli", return_value="gh")
    def test_command_uses_stdin_and_does_not_expose_error(self, *_):
        malicious={**issues.normalize(REQ),"body":"--token=secret; echo not-command"}
        with patch.object(issues.subprocess,"run",return_value=subprocess.CompletedProcess([],0,json.dumps(ROW),"")) as run:
            issues._api("POST",issues.ENDPOINT,malicious)
        args, kwargs = run.call_args
        self.assertEqual(args[0][:5],["gh","api","--hostname","github.com","--method"])
        self.assertIn("--input",args[0])
        self.assertNotIn(malicious["body"],args[0])
        self.assertEqual(json.loads(kwargs["input"]),malicious)
        self.assertEqual(kwargs["env"]["GH_PROMPT_DISABLED"],"1")
        with patch.object(issues.subprocess,"run",return_value=subprocess.CompletedProcess([],1,"raw private body","SECRET (HTTP 403)")):
            with self.assertRaises(WorkbenchError) as err:
                issues._api("POST",issues.ENDPOINT,issues.normalize(REQ))
            self.assertEqual(err.exception.code,"github_auth_or_permission")
            self.assertNotIn("SECRET",str(err.exception))
        with patch.object(issues.subprocess,"run",side_effect=subprocess.TimeoutExpired("gh",20)):
            with self.assertRaises(WorkbenchError) as err:
                issues._api("POST",issues.ENDPOINT,issues.normalize(REQ))
            self.assertEqual(err.exception.code,"submission_unknown")

    def test_service_path_fallback_requires_secure_user_install(self):
        with tempfile.TemporaryDirectory() as td:
            home=Path(td)
            binary=home/".local"/"bin"/"gh"
            binary.parent.mkdir(parents=True)
            binary.parent.parent.chmod(0o755)
            binary.parent.chmod(0o755)
            binary.write_text("test-only executable")
            binary.chmod(0o700)
            with patch.object(issues.shutil,"which",return_value=None), \
                 patch.object(issues.Path,"home",return_value=home):
                self.assertEqual(issues._github_cli(),str(binary.resolve()))
                binary.chmod(0o722)
                with self.assertRaises(WorkbenchError):
                    issues._github_cli()
                binary.chmod(0o700)
                binary.parent.chmod(0o777)
                with self.assertRaises(WorkbenchError):
                    issues._github_cli()
                binary.parent.chmod(0o755)
                binary.unlink()
                with self.assertRaises(WorkbenchError):
                    issues._github_cli()
        with patch.object(issues.shutil,"which",return_value="/usr/bin/gh"):
            self.assertEqual(issues._github_cli(),"/usr/bin/gh")

    def test_protected_token_file_rejects_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"token"
            path.write_text("github_pat_FAKE_test_only\n")
            path.chmod(0o600)
            with patch.dict(os.environ,{"MEMORY_VLA_GITHUB_ISSUES_TOKEN_FILE":str(path)}):
                self.assertEqual(issues._read_token(),"github_pat_FAKE_test_only")
                path.chmod(0o644)
                with self.assertRaises(WorkbenchError):
                    issues._read_token()
                path.chmod(0o600)
            symlink = Path(td)/"symlink"; symlink.symlink_to(path)
            with patch.dict(os.environ,{"MEMORY_VLA_GITHUB_ISSUES_TOKEN_FILE":str(symlink)}):
                with self.assertRaises(WorkbenchError):
                    issues._read_token()

    def test_rest_no_cli_redirect_or_token_leak(self):
        seen=[]
        real_client=httpx.Client
        def factory(**kwargs):
            self.assertFalse(kwargs["trust_env"])
            self.assertFalse(kwargs["follow_redirects"])
            def handler(req):
                seen.append(req)
                self.assertEqual(req.url.host,"api.github.com")
                self.assertEqual(req.headers["authorization"],"Bearer github_pat_FAKE_test_only")
                endpoint=req.url.path.lstrip("/")
                payload=json.loads(req.content) if req.content else None
                return httpx.Response(201 if req.method=="POST" else 200,
                                      json=fake_api(req.method,endpoint,payload))
            return real_client(transport=httpx.MockTransport(handler),**kwargs)
        with patch.object(issues,"_read_token",return_value="github_pat_FAKE_test_only"), \
             patch.object(issues.httpx,"Client",side_effect=factory), \
             patch.object(issues.subprocess,"run") as cli:
            preview=issues.prepare(REQ)
            result=issues.execute(REQ,preview["preview_sha256"])
            self.assertTrue(result["readback_verified"])
            self.assertNotIn("github_pat_FAKE_test_only",json.dumps(result))
            self.assertEqual(sum(r.method=="POST" for r in seen),1)
            cli.assert_not_called()
        with patch.object(issues,"_read_token",return_value="github_pat_FAKE_test_only"), \
             patch.object(issues.httpx,"Client",side_effect=lambda **kw:real_client(
                 transport=httpx.MockTransport(lambda r:httpx.Response(302,
                     headers={"location":"https://example.invalid/"})),**kw)):
            with self.assertRaises(WorkbenchError) as exc:
                issues._api("POST",issues.ENDPOINT,issues.normalize(REQ))
            self.assertEqual(exc.exception.code,"submission_unknown")

    def test_missing_auth_and_known_created_unverified(self):
        with patch.object(issues,"_api",side_effect=WorkbenchError("github_auth_or_permission","auth required")) as api:
            with self.assertRaises(WorkbenchError):
                issues.prepare(REQ)
            self.assertEqual(api.call_count,1)
        def no_readback(method,endpoint,payload=None):
            if endpoint == issues.ENDPOINT+"/123":
                raise WorkbenchError("github_unavailable","offline")
            return fake_api(method,endpoint,payload)
        with patch.object(issues,"_api",side_effect=no_readback) as api:
            result=issues.execute(REQ,issues._digest(issues.normalize(REQ)))
            self.assertFalse(result["ok"])
            self.assertTrue(result["created"])
            self.assertEqual(result["status"],"created_unverified")
            self.assertEqual(result["issue"]["url"],ROW["html_url"])
            self.assertEqual([r.args[0] for r in api.call_args_list].count("POST"),1)


class ThreadTests(unittest.TestCase):
    def setUp(self):
        self.issue = {**ROW, "comments": 2}
        self.comment = {"id": 45, "issue_url": f"https://api.github.com/{issues.ENDPOINT}/123",
                        "html_url": ROW["html_url"] + "#issuecomment-45",
                        "user": {"login": "me"}, "body": "old"}
        self.writes = []
        client = httpx.Client
        transport = httpx.MockTransport(self.handle)
        for mock in (patch.object(issues, "_read_token", return_value="test_only"),
                     patch.object(issues.httpx, "Client", side_effect=lambda **kw: client(transport=transport, **kw))):
            mock.start()
            self.addCleanup(mock.stop)

    def handle(self, req):
        path = req.url.path
        issue = "/" + issues.ENDPOINT + "/123"
        comment = "/" + issues.ENDPOINT + "/comments/45"
        if req.method == "GET":
            if path == issue + "/comments":
                self.assertEqual(str(req.url.query, "ascii"), "per_page=1&page=1")
                return httpx.Response(200, json=[self.comment])
            return httpx.Response(200, json={issue: self.issue, comment: self.comment,
                                             "/user": {"login": "me"}}[path])
        data = json.loads(req.content)
        self.assertEqual(data, {"body": "new"})
        self.writes.append((req.method, path))
        target = {("POST", issue + "/comments"): self.comment, ("PATCH", issue): self.issue,
                  ("PATCH", comment): self.comment}[(req.method, path)]
        target.update(data)
        return httpx.Response(201 if req.method == "POST" else 200, json=target)

    def test_paged_read(self):
        data = issues.prepare({"op": "read", "number": 123, "per_page": 1})
        self.assertEqual(data["issue"]["body"], ROW["body"])
        self.assertEqual(data["comments"][0]["comment_id"], 45)
        self.assertEqual(data["next_page"], 2)
        self.assertFalse(self.writes)

    def test_writes_and_readback(self):
        for op in ("edit", "edit_comment", "comment"):
            request = {"op": op, "number": 123, "body": "new"}
            if op == "edit_comment":
                request["comment_id"] = 45
            before = len(self.writes)
            preview = issues.prepare(request)
            self.assertEqual(len(self.writes), before)
            result = issues.execute(request, preview["preview_sha256"])
            self.assertTrue(result["readback_verified"])
            self.assertEqual(len(self.writes), before + 1)

    def test_reject_stale_or_out_of_scope(self):
        req = {"op": "edit", "number": 123, "body": "new"}
        preview = issues.prepare(req)
        self.issue["body"] = "changed"
        with self.assertRaises(WorkbenchError):
            issues.execute(req, preview["preview_sha256"])
        edit = {**req, "op": "edit_comment", "comment_id": 45}
        self.comment["user"]["login"] = "other"
        with self.assertRaises(WorkbenchError):
            issues.prepare(edit)
        self.comment["issue_url"] += "4"
        with self.assertRaises(WorkbenchError):
            issues.prepare(edit)
        self.issue["pull_request"] = {}
        for bad in (req, {**req, "number": True}, {**req, "state": "closed"}):
            with self.assertRaises(WorkbenchError):
                issues.prepare(bad)
        self.assertFalse(self.writes)


class FacadeTests(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_preview_submit_receipt_duplicate_and_no_replay(self):
        with tempfile.TemporaryDirectory() as td, \
             patch.object(server,"ledger",server.RequestLedger(Path(td)/"requests.json")), \
             patch.object(server,"maintenance_guard",lambda *_:nullcontext()), \
             patch.object(issues,"_api",side_effect=fake_api) as api:
            tools=await server.mcp.list_tools()
            engineering=next(t for t in tools if t.name=="engineering_action")
            self.assertIn("github_issue",engineering.description)
            args={"action":"receipt","storage_operation":"github_issue","script_args":[json.dumps(REQ)]}
            preview=await server.engineering_action(**args,request_id="issue-preview-test")
            self.assertTrue(preview["ok"],preview)
            self.assertFalse(preview["created"])
            self.assertEqual(api.call_count,2)
            invalid=await server.engineering_action(**args,request_id="issue-invalid-test",preview=False)
            self.assertFalse(invalid["ok"])
            self.assertEqual(api.call_count,2)
            invalid=await server.engineering_action(**args,request_id="issue-invalid-test2",artifacts=["x"])
            self.assertFalse(invalid["ok"])
            self.assertEqual(api.call_count,2)
            submitted={**args,"request_id":"issue-submit-test","preview":False,
                       "preview_sha256":preview["preview_sha256"]}
            result=await server.engineering_action(**submitted)
            self.assertTrue(result["ok"],result)
            self.assertEqual(api.call_count,6)
            replay=await server.engineering_action(**submitted)
            self.assertEqual(replay["status"],"duplicate_replayed")
            self.assertEqual(replay["prior_result"],result)
            self.assertEqual(api.call_count,6)
            conflicting=await server.engineering_action(**{**submitted,"script_args":[json.dumps({**REQ,"title":"other"})]})
            self.assertEqual(conflicting["status"],"request_id_conflict")
            self.assertEqual(api.call_count,6)

    async def test_uncertain_submit_never_auto_retries(self):
        def unknown(method,endpoint,payload=None):
            if method=="POST":
                raise WorkbenchError("submission_unknown","timeout")
            return fake_api(method,endpoint,payload)
        with tempfile.TemporaryDirectory() as td, \
             patch.object(server,"ledger",server.RequestLedger(Path(td)/"requests.json")), \
             patch.object(server,"maintenance_guard",lambda *_:nullcontext()), \
             patch.object(issues,"_api",side_effect=unknown) as api:
            args={"action":"receipt","storage_operation":"github_issue","script_args":[json.dumps(REQ)]}
            preview=await server.engineering_action(**args,request_id="unknown-preview")
            submit={**args,"request_id":"unknown-submit","preview":False,"preview_sha256":preview["preview_sha256"]}
            result=await server.engineering_action(**submit)
            self.assertFalse(result["ok"])
            self.assertEqual(result["error"]["code"],"submission_unknown")
            self.assertFalse(result["recovery"]["automatic_retry"])
            self.assertEqual((await server.engineering_action(**submit))["status"],"duplicate_replayed")
            self.assertEqual([r.args[0] for r in api.call_args_list].count("POST"),1)


if __name__=="__main__":
    unittest.main()
