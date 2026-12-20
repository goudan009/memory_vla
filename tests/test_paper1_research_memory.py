"""Isolation, strict paper binding, and existing memory revisions for paper1."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from workbench.experiments.research_graph import (
    GraphConflict, PAPER1_TOPIC_ID, ResearchGraph,
)
from workbench.experiments.research_line_memory import append, read

TOPIC = dict(
    id=PAPER1_TOPIC_ID, kind="topic", parent='["engineering","b1k2026"]',
    scope="b1k2026", title="全身动作生成与下一步可动性",
    note="paper1-ref001 的专属科研线；不限于一个既有模型版本。",
    color=0, status="验证中", conclusion="",
)
CURRENT = dict(
    objective="用机器人运动学或机构学改进轮式双臂的全身动作，让当前操作够准，也能顺利接上下一步。",
    next_step="\n".join((
        "复现同一开门末态的一小段动作，核验松爪、撤腕和接触记录。",
        "用同一候选池做配对：两组当前同样准，只看运动学排序能不能帮助下一步撤腕。",
        "只有撤出更可靠、误碰不增加，再考虑训练和完整任务。")),
    verified="\n".join((
        "论文协调｜对照缩到开门收尾到撤腕；先验同动作正控，不先训练。",
        "对照证据｜确认旧专项和完整任务不能代替实际衔接；本轮还缺可恢复的同拍快照。",
        "候选动作｜找到冻结位置 FK 权重的开门收尾采集点；未拿到同拍输入和动作历史。",
        "后续运动能力｜CPU 已能查撤腕方向的局部可行性；仍需对照真实撤出、错碰和耗时。",
        "仿真采集｜隔离候选已补连续撤腕采集；工作台现网未注册、未启动仿真。",
        "评分验收｜分项候选 52 项检查通过；综合分未启用、未上线。")),
    hypotheses="", sources="",
)


class Paper1MemoryTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.graph = ResearchGraph(self.root / "graph.json")
        self.graph.save(dict(
            self.graph.read(), items=[TOPIC, {**TOPIC, "id":"rg-old-v01",
                "parent":'["version","V0.1"]', "title":"原研究线"}],
        ))

    def write(self, *, revision=0, memory=CURRENT, line=PAPER1_TOPIC_ID):
        return append(self.graph, dict(line=line, expected_revision=revision,
                      expected_scope="b1k2026", expected_kind="topic", memory=memory))

    def test_empty_read_is_not_a_write(self):
        self.assertIsNone(read(self.graph, PAPER1_TOPIC_ID)["current"])
        self.assertFalse((self.root / "research_line_memory.sqlite3").exists())

    def test_exact_topic_not_attached_to_old_version(self):
        for parent in ('["version","V0.1"]', '["research","b1k2026"]', '["engineering","libero"]'):
            with self.subTest(parent=parent), self.assertRaises(ValueError):
                self.graph.validate(dict(revision=0, items=[{**TOPIC, "parent":parent}],
                                         links=[], styles=[]))

    def test_save_recover_compare_and_keep_old_memory(self):
        former = {**CURRENT, "verified":"旧线原文", "next_step":"保留旧研究线"}
        self.write(line="rg-old-v01", memory=former)
        self.assertEqual(self.write()["revision"], 1)
        update = {**CURRENT, "next_step":"先核同动作正控"}
        self.assertEqual(self.write(revision=1, memory=update)["revision"], 2)
        self.assertEqual([x["next_step"] for x in read(self.graph, PAPER1_TOPIC_ID)["history"]],
                         [CURRENT["next_step"]])
        self.assertEqual(read(self.graph, "rg-old-v01")["current"]["verified"], "旧线原文")
        self.assertEqual(self.write(revision=2, memory=update)["revision"], 2)
        with self.assertRaises(GraphConflict):
            self.write(revision=1, memory=CURRENT)

    def test_private_markers_and_duplicate_roles_do_not_persist(self):
        for text in ("甲｜结果见 /workspace/internal/report", "甲｜已核 \n甲｜待复核",
                     "甲｜【任务】不得写入原文", "没有分隔符",
                     "甲｜结果见（/workspace/私有/原文）"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.write(memory={**CURRENT, "verified":text})
        self.assertFalse((self.root / "research_line_memory.sqlite3").exists())

    def test_hidden_fields_cannot_smuggle_text_into_current_history(self):
        for key in ("sources", "hypotheses"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.write(memory={**CURRENT, key:"内部说明"})
        self.assertFalse((self.root / "research_line_memory.sqlite3").exists())


if __name__ == "__main__":
    unittest.main()
