# train008 研究归属修复（2026-12-01）

train008 已启动正式抓袋专项，但研究图谱没有对应方案和关联，因而显示在未归类记录。原归属选择器位于详情底部，且只能选已有方案，无法在归属操作中创建抓袋方案。

通过原 `/api/research-graph` 乐观版本接口保存 revision 21：

- 主题：`rg-v00-stage`，阶段拆解训练。
- 新方案：`rg-v00-stage-bag`，抓袋专项训练。
- 关联真实训练：`["train","a100","b1k2026__v0__v00__train008","baseline"]`。

共用界面将「研究归属」放到身份标题之后，按主题列出已有方案，并支持「新建方案并归入此主题」。创建方案和关联训练在一次图谱保存中完成；仍沿用原版本冲突检查。归属只改变研究组织，不改变真实训练谱系、运行身份或配置。

验证：

- `python3 tests/experiment_management_browser.py`：运行中训练创建方案、移动、取消归属、重新关联及刷新持久化通过；三 Benchmark 往返、科研/工程隔离及五种屏宽通过，所有写入使用隔离样例。
- `PYTHONPATH=. python3 -m unittest discover -s tests -p test_research_graph.py`：2项通过。
- `node --test tests/workbench_adapters.cjs`：28项通过；两个修改的 JavaScript 文件语法检查通过。
- 在线8765只读 Firefox 核对：train_008详情顶部显示「阶段拆解训练 / 抓袋专项训练」，选择器位于视口内且只有一个。
- 工作台实际训练查询仍为 running，GPU `[0]`，PID `688549`，396/6000步；本次未提交任何训练控制请求，也未重启工作台。

共享工作区原有的图谱缩放和工程视图改动保持原状。
