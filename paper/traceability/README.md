# 论文与科研进度

工作台「AI 工作流 → 论文与科研进度」是只读索引。清单冻结稿件版本、项目问题和证据身份，论文原稿仍在 `paper/drafts/`，评估和回执仍由工作台登记。

- 稿件、论点和论文实验 ID 不复用训练/评估身份。更换稿件时先冻结已存在的完整 Git commit 和稿件 SHA256。
- 精确绑定 run、checkpoint、eval 和有效分母。未运行、无效和未知不是 0%。
- 只用已归档可核验的条件和逐回合记录确认配对，不把固定场景的不同种子当成独立场景。
- 诊断回执验证权重和产物登记，不等于独立重算报告样本，也不改变科研或人工复核状态。

无 GPU 验收：`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest discover -s tests -p 'test_paper_traceability.py'`。


页面交互烟测：`node tests/paper_traceability_ui.cjs`（使用隔离 DOM，不调用生产服务）。
