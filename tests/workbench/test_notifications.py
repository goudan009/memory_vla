import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from workbench.notifications import NotificationCenter,feishu_signature,payload,validate_url,send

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
        self.center.observe("eval","evaluation",[dict(id="e",state="complete",native_metrics=[dict(success=True),dict(success=False),dict(success=True,valid=False)])])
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

if __name__=="__main__":unittest.main()
