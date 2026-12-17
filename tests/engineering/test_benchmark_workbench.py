"""Offline regression checks for evaluation matrix UI navigation.

Run with: python -m unittest tests/engineering/test_benchmark_workbench.py
No browser, GPU, running service or dataset required.
"""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "workbench" / "ui" / "benchmark_workbench.js"


class EvaluationMatrixNavigationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = UI.read_text(encoding="utf-8")

    def test_matrix_detail_is_accessible(self):
        self.assertIn('role="region" aria-label="选中评估详情"', self.source)

    def test_matrix_selection_scrolls_into_view(self):
        self.assertIn("detail.scrollIntoView({block:'nearest',behavior:'smooth'})", self.source)

    def test_matrix_keeps_focus_on_refresh(self):
        self.assertIn("focus({preventScroll:true})", self.source)
        self.assertIn("replaceMatrixMarkup(host,html)", self.source)

    def test_evaluation_record_link_uses_exact_id(self):
        self.assertIn('title="评估记录 ', self.source)
        self.assertIn("window.benchmarkWorkbench.selectRun({run:button.dataset.rmEval})", self.source)

    def test_matrix_scroll_position_survives_refresh(self):
        self.assertIn("pane.scrollLeft=saved?.left||0", self.source)
        self.assertIn("pane.scrollTop=saved?.top||0", self.source)

    def test_stale_record_has_recovery_message(self):
        self.assertIn("原评估记录已失效，请在矩阵中选择仍可读取的评估", self.source)

    def test_matrix_aria_label_identifies_model_and_step(self):
        self.assertIn("const description=[matrixLabel(col.g.key),matrixStepLabel(col.step),label", self.source)

    def test_matrix_navigation_does_not_start_jobs(self):
        handler = self.source.split("host.querySelectorAll('[data-rm-cell]').forEach", 1)[1].split("});", 1)[0]
        self.assertNotIn("control_job", handler)
        self.assertNotIn("startEvaluation", handler)


if __name__ == "__main__":
    unittest.main()
