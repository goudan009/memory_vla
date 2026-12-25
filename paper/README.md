# 论文与研究笔记

当前处于 **0 篇论文 / 从 0 重新立项写稿** 状态：历史草稿与旧版诊断材料已清理，`paper/traceability/manifest.json` 已重置为空登记（`"papers": []`）。

## 目录结构

- `paper/drafts/`：存放后续新建的正式论文 Markdown 草稿（当前为空，待从 0 新建）。
- `paper/traceability/`：工作台论文稿件追踪清单（[manifest.json](traceability/manifest.json)）及阅读/批注/交接/计划审批说明（见 [traceability/README.md](traceability/README.md)）。
- `paper/notes/`：个人研究笔记（不随工作台稿件自动发布）。

## 目录管理

论文编号及稿件版本独立于代码和模型版本。后续新建论文稿件时，将正文放在 `paper/drafts/`，并在冻结对应 Git 提交与文件 SHA-256 后登记至 `paper/traceability/manifest.json`，工作台阅读、版本对照、共享工作稿、批注交接与实验证据链即可自动启用。具体模型版本、冻结配方、回执身份及经过核验的阶段性证据留在 `Output/B1k2026/v0/vXX/`，实时作业进度与原始评估产物以工作台为准。
