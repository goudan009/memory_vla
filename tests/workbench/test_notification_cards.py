import unittest
from workbench.notifications import payload, message_for
class CardTests(unittest.TestCase):
    def test_evaluation(self):
        msg=message_for("evaluation",dict(id="a",state="complete",native_metrics=[dict(success=True,valid=True),dict(success=False,valid=True)]))
        p=payload(dict(provider="feishu",secret="dummy"),msg,1800000000)
        self.assertEqual(p["msg_type"],"interactive")
        self.assertEqual(p["card"]["header"]["template"],"green")
        self.assertIn("50%",str(p))
        self.assertIn("sign",p)
    def test_exception(self):
        p=payload(dict(provider="feishu"),"训练 failed\n作业：a",0)
        self.assertEqual(p["card"]["header"]["template"],"red")
    def test_daily(self):
        p=payload(dict(provider="feishu"),'MemoryVLA 通知事件汇总\n{"training_start":2}',0)
        self.assertIn("训练启动：2",str(p))
    def test_wecom(self):
        self.assertEqual(payload(dict(provider="wecom"),"hello",0)["text"]["content"],"hello")
