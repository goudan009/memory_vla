# 论文批注交接与回执

工作台只读冻结稿件。批注保存在当前浏览器；无自动上传、模型调用或改稿。作者在右栏勾选要处理的待办，再下载 Markdown 或 JSON，交给自己授权的写作 Agent。没有勾选的批注不会包含在文件内。交接文件含选中原句、上下文和意见，请按稿件私密资料处理。

对于已启用一次性交接的工作台，也可点「交给 AI」，在确认窗口复核要共享的批注、冻结稿及可选对照，再点「确认共享并生成交接码」。只需把说明和一次性码给受信且可认领的 AI。交接码不进浏览器历史或本地存储；需要提前失效时，在关闭窗口前点「撤销交接」。发送不代表 AI 已接收，更不会授权 AI 改稿。

## 能核对什么

- 基准稿件由论文编号、登记版本 ID、完整 Git 提交标识；导出时还会附冻结原稿链接（如果当前页面提供与之匹配的官方仓库链接）。
- 批注附编号、保存时间、章节、段落、选中文本、前后文及段内 UTF-16 半开区间 `[start,end)`。定位需要复核的批注不进入交接。写作 Agent 应在基准稿核对原句，只处理作者指定的范围。
- 导入回执校验基准稿、批注编号和批注保存时间。改动过的旧批注不能接收以前的回执。声称执行或部分执行时必须给出新版本编号和完整提交；不能把原版本写成结果。未登记的结果版本只显示为 AI 声明。
- 导入不会修改论文、登记新版本或替作者确认。如果需要实际改稿，由作者另行授权，并生成新的稿件版本。

## 回执 JSON 格式

以下是**虚构示例**，不要发送给实际论文批注。制作回执时，从交接 JSON 原样复制 `paper_id`、`base_revision.id` / `.sha`、`comment_id` 和 `note_updated_at`。

```json
{
  "schema": "memoryvla.paper-review.receipts.v1",
  "paper_id": "example-paper",
  "base_revision": {
    "id": "example-r01",
    "sha": "1111111111111111111111111111111111111111"
  },
  "receipts": [
    {
      "comment_id": "example-comment",
      "note_updated_at": "2026-01-01T00:00:00.000Z",
      "resolution": "needs_confirm",
      "why": "该示例尚不能唯一定位原句。"
    }
  ]
}
```

`resolution` 可为 `applied`、`partial`、`rejected` 或 `needs_confirm`。前两者至少需要 `result_revision: {"id": "...", "sha": "..."}`。回执的“结果版本已登记”仅表明身份匹配，不证明已正确落实所述改动。

验证：`node --test tests/paper_review_handoff.cjs`。此交接机制参考 [Scientific Project Viewer 的批注与账本设计](https://github.com/deathcats4/scientific-project-viewer/blob/main/LEDGER_SPEC.md)，两者的导入导出格式并不互换。
