from pathlib import Path
import unittest

from workbench.paper_compare import MAX_ROWS, compare_markdown
from workbench.paper_traceability import InvalidReaderQuery, UnknownDraft, traceability

ROOT = Path(__file__).resolve().parents[1]


def chapter(text):
    return "## 结果\n\n" + text


def result(before, after):
    return compare_markdown(chapter(before), chapter(after))["rows"]


class PaperCompareTest(unittest.TestCase):
    def test_aligned_measurement_and_units(self):
        [row] = result("平均耗时为 2 ms，末端误差为 2 cm。", "平均耗时为 1 ms，末端误差为 10 mm。")
        self.assertEqual(row["state"], "changed")
        self.assertEqual(row["numeric_state"], "aligned")
        self.assertEqual(row["numeric"], [dict(before="2 ms", after="1 ms", unit="ms"),
                                          dict(before="2 cm", after="10 mm", unit="cm / mm")])
        [equivalent] = result("末端误差为 1 cm。", "末端误差为 10 mm。")
        self.assertEqual(equivalent["numeric_state"], "none")
        self.assertEqual(equivalent["numeric"], [])

    def test_success_denominator_and_percent_are_conservative(self):
        [matched] = result("抓袋成功 5/10。", "抓袋成功 7/10。")
        self.assertEqual(matched["numeric"], [dict(before="5/10", after="7/10", unit="同分母比值")])
        for before, after in [("抓袋成功 5/10。", "抓袋成功 7/20。"),
                              ("任务改善为 20%。", "任务改善为 20 pp。"),
                              ("门把位置误差 20 mm。", "门把旋转误差 20 rad。"),
                              ("抓袋用了 5 个起点。", "抓袋用了 7 个起点。")]:
            with self.subTest(after=after):
                [row] = result(before, after)
                self.assertEqual(row["numeric_state"], "ambiguous")
                self.assertEqual(row["numeric"], [])

    def test_table_row_requires_same_header_and_identity(self):
        before = "| 方法 | 误差 |\n| --- | --- |\n| 模型 A | 20 mm |"
        after = "| 方法 | 误差 |\n| --- | --- |\n| 模型 A | 10 mm |"
        [row] = result(before, after)
        self.assertEqual(row["numeric"][0]["after"], "10 mm")
        different = after.replace("误差", "距离").replace("模型 A", "模型 B")
        self.assertFalse(any(r["numeric"] for r in result(before, different)))

    def test_exact_chapter_outlives_document_title_without_matching_rewrites(self):
        before = "# 原版标题\n\n## I. 引言（Introduction）\n\n旧段落描述了完整任务流程。\n\n## 保留\n\n固定记录。"
        after = "# 新版标题\n\n## I. 引言\n\n调整期刊研究范围与论文贡献。\n\n## 保留\n\n固定记录。"
        out = compare_markdown(before, after)
        section = next(s for s in out["sections"] if s["title"] == "I. 引言")
        self.assertEqual(section["path"], ["I. 引言"])
        same = next(s for s in out["sections"] if s["title"] == "保留")
        self.assertEqual((same["state"], same["unchanged"]), ("unchanged", 1))
        paragraph, = [r for r in out["rows"] if r["section"] == "I. 引言" and r["before_index"]]
        self.assertEqual(paragraph["state"], "ambiguous")
        self.assertEqual(paragraph["numeric"], [])

    def test_repeated_metric_label_is_not_authoritative(self):
        before = "| 配置 | 用时 |\n| --- | --- |\n| A | 10 ms |\n| A | 7 ms |"
        after = "| 配置 | 用时 |\n| --- | --- |\n| A | 12 ms |\n| A | 5 ms |"
        rows = result(before, after)
        self.assertEqual([r["state"] for r in rows], ["ambiguous", "ambiguous"])
        self.assertFalse(any(r["numeric"] for r in rows))

    def test_code_math_and_long_context_do_not_yield_numbers(self):
        old = "\x60\x60\x60\nclock=1 ms\n\x60\x60\x60\n\n$$\n10 mm\n$$"
        new = old.replace("1 ms", "2 ms").replace("10 mm", "5 mm")
        self.assertFalse(any(r["numeric"] for r in result(old, new)))
        [excerpt] = result("稳定前缀" * 450 + "耗时 10 ms", "稳定前缀" * 450 + "耗时 1 ms")
        self.assertTrue(excerpt["partial_excerpt"])
        self.assertEqual(excerpt["numeric"], [])
        self.assertEqual(excerpt["numeric_state"], "ambiguous")

    def test_pagination_bounds_and_no_row_overlap(self):
        src = "\n\n".join(f"段 {i} 说明" for i in range(MAX_ROWS + 12))
        first = compare_markdown("", chapter(src))
        self.assertEqual((len(first["rows"]), first["next_offset"]), (MAX_ROWS, MAX_ROWS))
        second = compare_markdown("", chapter(src), offset=first["next_offset"])
        self.assertEqual((len(second["rows"]), second["next_offset"]), (12, None))
        self.assertFalse(set(r["after"] for r in first["rows"]) &
                         set(r["after"] for r in second["rows"]))

    def test_real_paper_registered_both_directions_or_explicit_history_unavailable(self):
        def no_evidence(_):
            self.fail("版本对照不应访问实验")
        results = []
        for a, b in (("p3-v03", "p3-v04"), ("p3-v04", "p3-v03")):
            result = traceability(ROOT, no_evidence, no_evidence, view="compare",
                                  selected_paper="paper3", compare_from=a, compare_to=b)["comparison"]
            self.assertEqual((result["from"]["revision_id"], result["to"]["revision_id"]), (a, b))
            self.assertNotIn("text", result["from"])
            self.assertNotIn("text", result["to"])
            if result["state"] == "snapshot_unavailable":
                self.assertEqual(result["rows"], [])
                self.assertIn("cda3acb", (result["from"] if a == "p3-v03" else result["to"])["url"])
                continue
            self.assertEqual(result["state"], "ready")
            self.assertTrue(any(s["title"] == "摘要" and s["before_count"] and s["after_count"]
                                for s in result["sections"]))
            self.assertGreater(result["summary"]["row_count"], MAX_ROWS)
            self.assertFalse(any(r["numeric"] for r in result["rows"]
                                 if r["numeric_state"] == "ambiguous"))
            results.append(result)
        if len(results) == 2:
            self.assertEqual(results[0]["summary"]["row_count"], results[1]["summary"]["row_count"])
            self.assertEqual(results[0]["summary"]["added"], results[1]["summary"]["removed"])

    def test_unknown_pair_or_offset_never_becomes_raw_git_read(self):
        def no_evidence(_):
            self.fail("版本选择不应访问实验")
        params = dict(view="compare", selected_paper="paper3", compare_from="p3-v03", compare_to="p3-v04")
        for params_, error in [({"compare_to": "../.git"}, InvalidReaderQuery),
                               ({"compare_to": "p3-v03"}, InvalidReaderQuery),
                               ({"compare_offset": "-10"}, InvalidReaderQuery),
                               ({"compare_to": "unknown"}, UnknownDraft)]:
            with self.subTest(params_=params_), self.assertRaises(error):
                traceability(ROOT, no_evidence, no_evidence, **{**params, **params_})


if __name__ == "__main__":
    unittest.main()
