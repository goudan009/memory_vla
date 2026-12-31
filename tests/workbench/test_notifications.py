import tempfile
import unittest
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from workbench.notifications import NotificationCenter,feishu_signature,payload,validate_url,send
from workbench.notifications import EVENTS, GITHUB_REPO, github_read, github_public_read, poll_workbench
import workbench.notifications as notifications_module

class NotificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.now=1800000000
        self.deliveries=[]
        self.center=NotificationCenter(self.tmp.name,lambda:self.now,lambda c,m,t:self.deliveries.append(m))
    def tearDown(self):
        self.tmp.cleanup()
    def enable(self):
        self.center.configure(dict(enabled=True,url="https://open.feishu.cn/open-apis/bot/v2/hook/dummy",secret="mock-secret"))
    def test_disabled_no_event(self):
        self.center.observe("train","training",[dict(id="a",state="running")])
        self.assertEqual(self.center.public()["history"],[])
    def test_signature_and_validation(self):
        import hmac,hashlib,base64
        self.assertEqual(feishu_signature("mock-secret",1800000000),base64.b64encode(hmac.digest(b"1800000000\nmock-secret",b"","sha256")).decode())
        for u in ("http://open.feishu.cn/open-apis/bot/v2/hook/a","https://open.feishu.cn.evil/open-apis/bot/v2/hook/a","https://open.feishu.cn@evil/open-apis/bot/v2/hook/a","https://127.0.0.1/a"):
            with self.assertRaises(ValueError):validate_url("feishu",u)
    def test_config_redacted_and_permission(self):
        self.enable()
        public=str(self.center.public())
        self.assertNotIn("mock-secret",public)
        self.assertNotIn("/hook/",public)
        self.assertEqual((Path(self.tmp.name)/"notifications.sqlite3").stat().st_mode&0o777,0o600)
    def test_baseline_transition_dedup_and_restart(self):
        self.enable()
        self.center.observe("train","training",[dict(id="a",state="complete")])
        self.assertEqual(self.center.public()["history"],[])
        for status in ("running","running","complete","complete"):
            self.center.observe("train","training",[dict(id="b",state=status,step=20)])
        self.assertEqual(len(self.center.public()["history"]),2)
        self.center=NotificationCenter(self.tmp.name,lambda:self.now,lambda c,m,t:self.deliveries.append(m))
        self.center.observe("train","training",[dict(id="b",state="complete")])
        self.center.deliver();self.center.deliver();self.center.deliver()
        self.assertEqual(len(self.deliveries),2)
    def test_evaluation_native_count_and_exception(self):
        self.enable()
        self.center.observe("eval","evaluation",[])
        self.center.observe("eval","evaluation",[dict(id="e",state="complete",native_metrics=[dict(success=True,valid=True),dict(success=False,valid=True),dict(success=True,valid=False)])])
        self.center.observe("eval","evaluation",[dict(id="f",state="failed")])
        self.center.deliver();self.center.deliver()
        self.assertTrue(any("1/2" in v for v in self.deliveries))
        self.assertEqual({i["event"] for i in self.center.public()["history"]},{"evaluation_complete","exception"})
    def test_retry_and_no_secret_in_error(self):
        self.enable()
        calls=[]
        def fail_once(c,m,t):
            calls.append(m)
            if len(calls)==1:raise RuntimeError("mock-secret")
        self.center.transport=fail_once
        self.center.test()
        self.center.deliver();self.center.deliver()
        self.assertEqual(len(calls),1)
        self.now+=30
        self.center.deliver()
        self.assertEqual(self.center.public()["history"][0]["status"],"sent")
        self.assertNotIn("mock-secret",str(self.center.public()))
    def test_queue_and_daily(self):
        self.enable()
        self.center.observe_queue("local",True)
        self.now+=299;self.center.observe_queue("local",True)
        self.assertEqual(self.center.public()["history"],[])
        self.now+=1;self.center.observe_queue("local",True);self.center.observe_queue("local",True)
        self.assertEqual(len(self.center.public()["history"]),1)
        self.center.daily();self.center.daily()
        self.assertLessEqual(sum(x["event"]=="daily" for x in self.center.public()["history"]),1)
    def test_provider_change_cancels_pending(self):
        self.enable();self.center.test()
        self.center.configure(dict(provider="wecom",url="https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=dummy",enabled=True))
        self.center.deliver()
        self.assertEqual(self.deliveries,[])
        self.assertEqual(self.center.public()["history"][0]["status"],"cancelled")
        self.assertFalse(self.center.public()["signed"])
        self.assertEqual(payload(dict(provider="wecom"),"hello",self.now)["msgtype"],"text")
    def test_mock_http_provider_response(self):
        from unittest.mock import MagicMock
        response=MagicMock();response.__enter__.return_value=response
        response.read.return_value=b'{"code":0}'
        with patch("workbench.notifications.build_opener") as builder:
            builder.return_value.open.return_value=response
            send(dict(provider="feishu",url="https://open.feishu.cn/open-apis/bot/v2/hook/dummy",secret="mock-secret"),"hello",self.now)
            response.read.return_value=b'{"code":19021}'
            with self.assertRaises(RuntimeError):
                send(dict(provider="feishu",url="https://open.feishu.cn/open-apis/bot/v2/hook/dummy"),"hello",self.now)

class IssueNotificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now = 1800000000
        self.sent = []
        self.calls = []
        self.comments = []
        self.events = []
        self.issue = dict(number=89, title="手臂卸载", state="open", user={"login": "owner"},
                          repository_url=f"https://api.github.com/repos/{GITHUB_REPO}",
                          html_url=f"https://github.com/{GITHUB_REPO}/issues/89")
        self.pr = dict(number=90, title="实现卸载（Issue #89）", body="refs #89",
                       merged_at="2027-01-15T08:00:00Z",
                       html_url=f"https://github.com/{GITHUB_REPO}/pull/90",
                       base={"repo": {"full_name": GITHUB_REPO}})
        self.center = NotificationCenter(self.tmp.name, lambda: self.now,
            lambda c, m, t: self.sent.append(m), github=self.read)
        self.center.configure(dict(enabled=True,
            url="https://open.feishu.cn/open-apis/bot/v2/hook/dummy", events=["issue_result"]))

    def tearDown(self):
        self.tmp.cleanup()

    def read(self, path):
        self.calls.append(path)
        if path == f"repos/{GITHUB_REPO}":
            return {"full_name": GITHUB_REPO}
        if "/issues/comments?" in path:
            return self.comments
        if "/issues/events?" in path:
            return self.events
        if path == f"repos/{GITHUB_REPO}/issues/89":
            return self.issue
        if path.startswith(f"repos/{GITHUB_REPO}/pulls/"):
            return self.pr
        raise AssertionError(path)

    def comment(self, ident=1, body="已修复，CPU 测试通过", author="engineer", offset=1):
        return dict(id=ident, body=body, user={"login": author},
            created_at=datetime.fromtimestamp(self.now + offset, timezone.utc).isoformat(),
            issue_url=f"https://api.github.com/repos/{GITHUB_REPO}/issues/89",
            html_url=f"https://github.com/{GITHUB_REPO}/issues/89#issuecomment-{ident}")

    def closed(self, ident=10, issue=None):
        return dict(id=ident, event="closed", issue=issue or dict(self.issue, state="closed"),
            created_at=datetime.fromtimestamp(self.now + 1, timezone.utc).isoformat())

    def baseline(self):
        self.assertFalse(self.center.poll_issues())
        self.now += 10

    def test_first_poll_baselines_without_history_then_reply_and_close_deduplicate(self):
        self.comments = [self.comment(offset=-100)]
        self.events = [dict(self.closed(), created_at=self.comments[0]["created_at"])]
        self.baseline()
        self.assertEqual(self.center.public()["history"], [])
        self.comments.append(self.comment(2))
        self.events.append(self.closed(11))
        self.assertFalse(self.center.poll_issues())
        self.assertFalse(self.center.poll_issues())
        self.center.deliver()
        self.center.deliver()
        self.assertEqual(len(self.sent), 2)
        self.assertTrue(any("新回复" in m for m in self.sent))
        self.assertTrue(any("状态：已关闭" in m for m in self.sent))
        self.assertTrue(all("已解决" not in m for m in self.sent))
        self.center = NotificationCenter(self.tmp.name, lambda: self.now,
            lambda c, m, t: self.sent.append(m), github=self.read)
        self.center.poll_issues()
        self.center.deliver()
        self.assertEqual(len(self.sent), 2)

    def test_old_config_and_unsubscribed_event_do_no_github_io(self):
        self.center.configure(dict(events=["training_start", "daily"]))
        self.center.poll_issues()
        self.assertEqual(self.calls, [])
        with tempfile.TemporaryDirectory() as directory:
            other = NotificationCenter(directory)
            self.assertNotIn("issue_result", other.public()["events"])
            self.assertIn("issue_result", EVENTS)

    def test_empty_comments_new_tasks_old_edits_and_pr_comments_are_not_results(self):
        self.baseline()
        self.comments = [self.comment(1, " "), self.comment(2, "<!-- empty -->"),
            self.comment(3, "请增加一个按钮", "owner"),
            self.comment(4, "已完成旧任务", offset=-100),
            self.comment(5, "已修复", "owner")]
        self.center.poll_issues()
        self.assertEqual(len(self.center.public()["history"]), 1)
        self.issue["pull_request"] = {"url": "ignored"}
        self.comments = [self.comment(6)]
        self.center.poll_issues()
        self.assertEqual(len(self.center.public()["history"]), 1)

    def test_linked_pr_results_preserve_issue_open_and_deduplicate(self):
        self.baseline()
        pr_issue = dict(self.issue, number=90, pull_request={"url": "ignored"})
        self.events = [self.closed(issue=pr_issue)]
        for _ in range(2):
            self.center.poll_issues()
        self.center.deliver()
        self.assertEqual(len(self.sent), 1)
        self.assertIn("关联 PR #90 已合并（Issue 当前仍开放）", self.sent[0])
        self.assertNotIn("已解决", self.sent[0])
        self.pr["merged_at"] = None
        self.events = [self.closed(11, pr_issue)]
        self.center.poll_issues()
        self.center.deliver()
        self.assertIn("已关闭未合并", self.sent[-1])

    def test_pull_request_submitted_ready_and_merged_are_distinct_and_deduplicated(self):
        self.baseline()
        self.pr.update(number=93, title="通知提醒（Issue #89）", html_url=f"https://github.com/{GITHUB_REPO}/pull/93")
        pr_issue = dict(self.issue, number=93, pull_request={"url": "ignored"})
        self.events = [dict(self.closed(20, pr_issue), event="opened")]
        self.center.poll_issues()
        self.center.deliver()
        self.assertIn("GitHub Issue #89", self.sent[-1])
        self.assertIn("关联 PR #93 已提交（待审）", self.sent[-1])

        self.now += 2
        self.pr["draft"] = False
        self.events = [dict(self.closed(21, pr_issue), event="ready_for_review",
                            created_at=datetime.fromtimestamp(self.now + 1, timezone.utc).isoformat())]
        self.center.poll_issues()
        self.center.deliver()
        self.assertIn("关联 PR #93 待审（已就绪）", self.sent[-1])

        self.now += 2
        self.pr["merged_at"] = "2027-01-15T08:00:00Z"
        self.events = [dict(self.closed(22, pr_issue), event="merged",
                            created_at=datetime.fromtimestamp(self.now + 1, timezone.utc).isoformat())]
        self.center.poll_issues()
        self.center.poll_issues()
        self.center.deliver()
        self.assertIn("关联 PR #93 已合并", self.sent[-1])
        self.assertEqual(sum("关联 PR #93 已合并" in message for message in self.sent), 1)

    def test_unlinked_draft_pr_reports_submission_without_claiming_completion(self):
        self.baseline()
        self.pr.update(number=93, title="工作台通知", body="", draft=True,
                       merged_at=None, html_url=f"https://github.com/{GITHUB_REPO}/pull/93")
        pr_issue = dict(self.issue, number=93, pull_request={"url": "ignored"})
        self.events = [dict(self.closed(30, pr_issue), event="opened")]
        self.center.poll_issues()
        self.center.deliver()
        self.assertIn("GitHub PR #93", self.sent[0])
        self.assertIn("已提交（草稿，待验收）", self.sent[0])
        self.assertNotIn("已完成", self.sent[0])

    def test_unlinked_pr_does_not_guess_issue_from_bare_number(self):
        self.baseline()
        self.pr.update(title="优化 89 个参数", body="Fixes other/repo#89")
        self.events = [self.closed(issue=dict(self.issue, number=90, pull_request={"url": "ignored"}))]
        self.center.poll_issues()
        history = self.center.public()["history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["id"], f"github:{GITHUB_REPO}:pr:90:merged")
        self.assertNotIn("Issue #89", history[0]["id"])

    def test_delivery_failure_uses_existing_retry_and_keeps_comment_dedup(self):
        self.baseline()
        self.comments = [self.comment()]
        self.center.poll_issues()
        attempts = []

        def transport(c, message, now):
            attempts.append(message)
            if len(attempts) == 1:
                raise RuntimeError("private credentials")

        self.center.transport = transport
        self.center.deliver()
        self.center.poll_issues()
        self.now += 30
        self.center.deliver()
        history = self.center.public()["history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["status"], "sent")
        self.assertEqual(history[0]["attempts"], 2)
        self.assertNotIn("private credentials", str(self.center.public()))

    def test_github_failure_preserves_cursor_and_retries_without_leaking_error(self):
        self.baseline()
        self.comments = [self.comment()]
        self.center.github = lambda path: (_ for _ in ()).throw(RuntimeError("token-private"))
        self.assertTrue(self.center.poll_issues())
        self.assertEqual(self.center.public()["history"], [])
        self.assertEqual(self.center.public()["issue_poll_error"], "github_unavailable")
        self.assertNotIn("token-private", str(self.center.public()))
        self.center.github = self.read
        self.center.poll_issues()
        self.assertEqual(len(self.center.public()["history"]), 1)
        self.assertIsNone(self.center.public()["issue_poll_error"])

    def test_opt_out_cancels_only_issue_pending_and_reenable_skips_gap(self):
        self.baseline()
        self.comments = [self.comment()]
        self.center.poll_issues()
        self.center.test()
        self.center.configure(dict(events=["training_complete"]))
        history = self.center.public()["history"]
        self.assertEqual(next(r["status"] for r in history if r["event"] == "issue_result"), "cancelled")
        self.assertEqual(next(r["status"] for r in history if r["event"] == "test"), "pending")
        self.now += 10
        self.center.configure(dict(events=["training_complete", "issue_result"]))
        self.comments.append(self.comment(2, offset=-1))
        self.baseline()
        self.center.poll_issues()
        self.assertEqual(len([r for r in self.center.public()["history"] if r["event"] == "issue_result"]), 1)

    def test_card_payload_uses_existing_signature_and_contains_only_issue_summary(self):
        self.baseline()
        self.comments = [self.comment()]
        self.center.poll_issues()
        self.center.deliver()
        card = payload(dict(provider="feishu", secret="dummy"), self.sent[0], self.now)
        self.assertIn("sign", card)
        self.assertIn("GitHub Issue #89", card["card"]["header"]["title"]["content"])
        self.assertIn("新回复", str(card))

    def test_poll_workbench_existing_entry_observes_issue_and_keeps_job_routes(self):
        from unittest.mock import MagicMock
        self.baseline()
        self.comments = [self.comment()]
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.side_effect = [b'{"benchmarks":{}}', b'{}']
        with patch("workbench.notifications.build_opener") as opener:
            opener.return_value.open.return_value = response
            self.assertFalse(poll_workbench(self.center, "http://local"))
        self.assertEqual(len(self.center.public()["history"]), 1)

    def test_cli_uses_fixed_read_only_command_and_no_auth_changes(self):
        from types import SimpleNamespace
        with patch("workbench.notifications.shutil.which", return_value="/usr/bin/gh"), \
             patch("workbench.notifications.subprocess.run", return_value=SimpleNamespace(stdout='[]')) as run:
            self.assertEqual(github_read(f"repos/{GITHUB_REPO}/issues/events?per_page=100"), [])
        command = run.call_args.args[0]
        self.assertEqual(command, ["/usr/bin/gh", "api", "--method", "GET",
                                   f"repos/{GITHUB_REPO}/issues/events?per_page=100"])
        self.assertEqual(run.call_args.kwargs["timeout"], 20)

    def test_cli_discovers_user_local_install_when_service_path_misses_it(self):
        from types import SimpleNamespace
        home = Path(self.tmp.name)
        executable = home / ".local" / "bin" / "gh"
        executable.parent.mkdir(parents=True)
        executable.write_text("test executable")
        executable.chmod(0o700)
        with patch("workbench.notifications.shutil.which", return_value=None), \
             patch("workbench.notifications.Path.home", return_value=home), \
             patch("workbench.notifications.subprocess.run", return_value=SimpleNamespace(stdout="[]")) as run:
            self.assertEqual(github_read(f"repos/{GITHUB_REPO}/issues/events?per_page=100"), [])
        self.assertEqual(run.call_args.args[0][0], str(executable))

    def test_cli_unavailable_is_categorized_without_echoing_install_path(self):
        home = Path(self.tmp.name)
        with patch("workbench.notifications.shutil.which", return_value=None), \
             patch("workbench.notifications.Path.home", return_value=home):
            with self.assertRaises(FileNotFoundError) as raised:
                github_read(f"repos/{GITHUB_REPO}")
        self.assertEqual(notifications_module.github_error_category(raised.exception),
                         "github_cli_unavailable")
        self.assertNotIn(str(home), notifications_module.github_error_category(raised.exception))

    def test_auth_reader_recovers_next_poll_and_deduplicates_fallback_result(self):
        self.baseline()
        comment = self.comment(8087153408)
        self.comments = [comment]
        auth_calls = []
        fallback_calls = []
        failed = False

        def auth_reader(path):
            nonlocal failed
            auth_calls.append(path)
            if "/issues/comments?" in path and not failed:
                failed = True
                raise RuntimeError("private credential detail")
            return self.read(path)

        def public_reader(path):
            fallback_calls.append(path)
            return self.read(path)

        self.center._default_github = True
        self.center.github = auth_reader
        with patch("workbench.notifications.github_public_read", side_effect=public_reader):
            self.assertFalse(self.center.poll_issues())
            self.assertFalse(self.center.poll_issues())
        self.assertGreaterEqual(len(auth_calls), 2)
        self.assertTrue(fallback_calls)
        rows = [r for r in self.center.public()["history"] if r["event"] == "issue_result"]
        self.assertEqual(len(rows), 1)
        self.assertNotIn("private credential detail", str(self.center.public()))

    def test_failed_public_fallback_is_rate_limited_but_auth_retries(self):
        self.baseline()
        self.comments = [self.comment(8087153409)]
        auth_calls = []
        public_calls = []

        def auth_reader(path):
            auth_calls.append(path)
            if "/issues/comments?" in path:
                raise RuntimeError("temporary auth read failure")
            return self.read(path)

        def public_reader(path):
            public_calls.append(path)
            raise RuntimeError("public network timeout")

        self.center._default_github = True
        self.center.github = auth_reader
        with patch("workbench.notifications.github_public_read", side_effect=public_reader):
            self.assertTrue(self.center.poll_issues())
            self.assertTrue(self.center.poll_issues())
        self.assertGreaterEqual(len(auth_calls), 2)
        self.assertEqual(len(public_calls), 1)
        self.assertEqual(self.center.public()["issue_poll_error"], "github_unavailable")

    def test_github_error_classification_is_sanitized(self):
        error = FileNotFoundError("/home/account/.local/bin/gh token=private")
        self.assertEqual(notifications_module.github_error_category(error), "github_cli_unavailable")
        error = __import__("subprocess").CalledProcessError(1, "gh", stderr="HTTP 401 token=private")
        self.assertEqual(notifications_module.github_error_category(error), "github_auth_failed")
        self.assertNotIn("private", notifications_module.github_error_category(error))

    def test_public_github_fallback_establishes_baseline_when_cli_is_unavailable(self):
        from unittest.mock import MagicMock
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps({"full_name": GITHUB_REPO}).encode()
        center = NotificationCenter(self.tmp.name, lambda: self.now,
                                    lambda c, m, t: self.sent.append(m))
        center.configure(dict(enabled=True,
            url="https://open.feishu.cn/open-apis/bot/v2/hook/dummy", events=["issue_result"]))
        with patch("workbench.notifications.subprocess.run", side_effect=FileNotFoundError), \
             patch("workbench.notifications.build_opener") as opener, \
             patch.dict("workbench.notifications._github_public_cache", {}, clear=True), \
             patch("workbench.notifications._github_public_backoff_until", 0.0):
            opener.return_value.open.return_value = response
            self.assertFalse(center.poll_issues())
            self.assertIsNotNone(center.issue_last_poll)
            request = opener.return_value.open.call_args.args[0]
            self.assertEqual(request.full_url, f"https://api.github.com/repos/{GITHUB_REPO}")
            self.assertNotIn("Authorization", request.headers)
            self.assertTrue(center.poll_issues())
            self.assertEqual(center.public()["issue_poll_error"], "github_cli_unavailable")
            self.assertEqual(opener.return_value.open.call_count, 1)

    def test_public_fallback_also_recovers_after_restart_with_existing_cursor(self):
        from unittest.mock import MagicMock
        directory = self.tmp.name
        first = NotificationCenter(directory, lambda: self.now,
                                   lambda c, m, t: self.sent.append(m))
        first.configure(dict(enabled=True,
            url="https://open.feishu.cn/open-apis/bot/v2/hook/dummy", events=["issue_result"]))

        def response(value):
            item = MagicMock()
            item.__enter__.return_value = item
            item.read.return_value = json.dumps(value).encode()
            return item

        with patch("workbench.notifications.subprocess.run", side_effect=FileNotFoundError), \
             patch("workbench.notifications.build_opener") as opener, \
             patch.dict("workbench.notifications._github_public_cache", {}, clear=True), \
             patch("workbench.notifications._github_public_backoff_until", 0.0):
            opener.return_value.open.return_value = response({"full_name": GITHUB_REPO})
            self.assertFalse(first.poll_issues())

        second = NotificationCenter(directory, lambda: self.now + 200,
                                    lambda c, m, t: self.sent.append(m))
        with patch("workbench.notifications.subprocess.run", side_effect=FileNotFoundError), \
             patch("workbench.notifications.build_opener") as opener, \
             patch.dict("workbench.notifications._github_public_cache", {}, clear=True), \
             patch("workbench.notifications._github_public_backoff_until", 0.0):
            opener.return_value.open.side_effect = lambda request, timeout: response([])
            self.assertFalse(second.poll_issues())
            self.assertIsNotNone(second.issue_last_poll)
            self.assertEqual(opener.return_value.open.call_count, 2)

    def test_public_github_403_enters_backoff_without_leaking_response(self):
        error = HTTPError("https://api.github.com/repos/x", 403, "rate",
                          {"X-RateLimit-Remaining": "0"}, None)
        with patch("workbench.notifications.build_opener") as opener, \
             patch("workbench.notifications._github_public_cache", {}), \
             patch("workbench.notifications._github_public_backoff_until", 0.0):
            opener.return_value.open.side_effect = error
            with self.assertRaises(RuntimeError) as raised:
                github_public_read(f"repos/{GITHUB_REPO}")
            self.assertEqual(notifications_module.github_error_category(raised.exception),
                             "github_rate_limited")
            self.assertGreater(notifications_module._github_public_backoff_until, time.time())

    def test_pagination_reads_all_comments_and_refuses_incomplete_batch(self):
        self.baseline()
        comments = [self.comment(i) for i in range(1, 102)]

        def read(path):
            if "/issues/comments?" in path:
                return comments[:100] if path.endswith("page=1") else comments[100:]
            return self.read(path)

        self.center.github = read
        self.center.poll_issues()
        self.assertEqual(len(self.center.public()["history"]), 30)
        with self.center._db() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM outbox").fetchone()[0], 101)
        self.center.github = lambda path: comments[:100]
        self.assertTrue(self.center.poll_issues())

    def test_existing_http_settings_opt_in_roundtrip_and_history(self):
        import http.client
        import threading
        from http.server import ThreadingHTTPServer
        from workbench.api import server as wb

        center = self.center
        center.configure(dict(events=["training_complete"]))

        class Handler(wb.Handler):
            notifications = center

            def log_message(self, *args):
                pass

        with patch.object(wb, "PROJECT_ROOT", Path(self.tmp.name)):
            with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as service:
                worker = threading.Thread(target=service.serve_forever, daemon=True)
                worker.start()
                try:
                    connection = http.client.HTTPConnection("127.0.0.1", service.server_port)
                    connection.request("GET", "/api/notifications")
                    response = connection.getresponse()
                    old = json.loads(response.read())
                    self.assertEqual(response.status, 200)
                    self.assertEqual(old["events"], ["training_complete"])
                    connection.request("POST", "/api/notifications/settings",
                        json.dumps({"events": old["events"] + ["issue_result"]}),
                        {"Content-Type": "application/json"})
                    response = connection.getresponse()
                    saved = json.loads(response.read())
                    self.assertEqual(response.status, 200)
                    self.assertEqual(saved["events"], ["training_complete", "issue_result"])
                    self.assertTrue(saved["configured"])
                    self.baseline()
                    self.comments = [self.comment()]
                    center.poll_issues()
                    connection.request("GET", "/api/notifications")
                    response = connection.getresponse()
                    history = json.loads(response.read())["history"]
                    self.assertEqual(history[0]["event"], "issue_result")
                    self.assertEqual(history[0]["status"], "pending")
                    self.assertEqual(self.sent, [])
                    connection.close()
                finally:
                    service.shutdown()
                    worker.join(timeout=3)


if __name__=="__main__":unittest.main()
