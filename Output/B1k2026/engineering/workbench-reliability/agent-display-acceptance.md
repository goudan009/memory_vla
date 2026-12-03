# 工程拓扑 Agent 状态展示验收

类别：工程；主题：工作台可靠性；方案：最小工程节点活动显示验收。
Agent Session：01a23928-c5f2-7ea0-a99c-ac2e8fd80ded；机器：4090 本地；预算：仅 CPU、隔离浏览器与只读生产 API，GPU 作业 0。

## 修改范围与并行交接

本会话负责 `workbench/ui/research_graph.js`、`tests/test_engineering_catalog.py`、`tests/experiment_management_browser.py` 与本报告。ENG028 实际数据验收会话（plan-v001 的 01a23928-9bf7-75d0-9cbf-485ebfccc74c）继续负责动作模块、数据与 action-review.md；P0 执行会话继续负责协调器、续训与发布。本会话不修改这些文件及已有未提交的 `unified_workbench.js`、`server.py`。共享 registry 不写入本会话活动，避免覆盖 ENG027 的 P0 执行者及 ENG028 的数据验收者；真实归属如需修正只通过图谱 API 的 revision 校验。

## 验收顺序

1. 核对指定章节、远端五文件与本地修改，使用共同 Git 锁普通合并；保留其他会话改动。
2. 复用 catalog/graph CPU 测试；在原实验管理浏览器测试中覆盖新鲜、过期、终态、无字段历史、会话接替及并行隔离。
3. 对已复现的问题仅修改现有图谱组件，复跑对应测试；读取生产 API 与图谱实际归属，分别报告源码与线上结果。生产服务不自行重启。

## 当前证据

- 来源提交：origin/main 5dcdf89；合入后现有 catalog 3 项、research graph 3 项 CPU 测试通过。
- 初查生产图谱 revision 54：ENG027、ENG028 均无 links，实际属于工程根下未归类记录；不存在名为工作台可靠性的主题。registry 登记不等于已绑定方案。
- 合入提交 a402f93 使用普通 merge，因 ENG028 会话已提交 plan-v001 而不能快进；未 stash、覆盖或提交其他会话开发文件。

## 修复与回归

- 在原 `tests/experiment_management_browser.py` 增加活动场景后，确认过期的缓存响应仍会高亮为处理中（ENG032 fixture 失败）；原组件只读取后端 `fresh` 布尔值，未在重绘时核对时间。现按 `updated_at` 重新核对 0–30 分钟有效区间，过期、未来或无效时间不能继续活跃。
- 原活动文案会替换任务状态。现同时保留“修复中／测试中”等真实状态与活动文案，不改变工程记录状态。
- 原会话仅在 SVG 悬浮提示中，详情不可查看。现复用原详情区域和 `kv` 样式只读显示 Agent Session、最近进展及活动状态，终态／仅分配会话保留标识但不标记活动。兼容以 train 节点表示的历史工程记录。
- `python3 -m unittest discover -s tests -p 'test_engineering_catalog.py' -v`：4/4；包含真实 catalog 转换、不信任落盘 fresh、终态／blocked／queued／无会话不伪造活动、原始文件及历史身份不变。
- `python3 -m unittest discover -s tests -p 'test_research_graph.py' -v`：3/3；revision 冲突、关联校验及元数据隔离继续通过。
- `python3 tests/experiment_management_browser.py`：原浏览器全流程及新增活动场景通过。覆盖新鲜、过期、无效时间、缓存过期、终态、仅分配、无字段历史；同节点更换会话后原记录不重复、另一并行记录会话不变、完成后高亮清除、刷新无额外 POST。原三 Benchmark 往返、五种屏宽及图谱／目录／备注／受保护删除回归全部通过。
- 最后复跑暴露原训练归属测试的等待竞态：下拉值先于 POST 完成改变，旧“已保存”提示可能使测试提前继续。仅将该测试两处等待改为核对响应重绘后的实际图谱父节点；07:59 最终全流程通过。

## 生产只读验收与交接

首次实际 Firefox 读取 8765 的现有 `/workbench?benchmark=b1k2026`，切到工程实验及实验方案，得到（revision 54）：

| 工程记录 | 真实状态 | 实际图谱父节点 | 会话活动 |
| --- | --- | --- | --- |
| ENG027 | partial／部分完成 | `unassigned:["engineering","b1k2026"]` | 无 agent_session，不标记活跃 |
| ENG028 | partial／部分完成 | `unassigned:["engineering","b1k2026"]` | 无 agent_session，不标记活跃 |

GET `/api/research-graph` revision 54 的两条 link 均不存在；ENG027 的既有归属下拉框也为空。不能把 registry 的 kind 或 plan 中拟定的主题视为已经保存的图谱归属。此次核查不替 ENG027／028 负责人填写会话、不覆盖其任务状态，也未修改生产图谱。

07:59 再核对共享状态：ENG028 数据验收会话已将自身会话、源码摘要与验收证据写入其原记录，仍保持 partial；并通过 API 将 ENG028 绑定到 `rg-eng-lifecycle`。revision 55 实际归属为「工程实验 → 评估链路验收（rg-eng-eval）→ 闭环与暂停恢复（rg-eng-lifecycle）→ ENG028」。ENG027 仍无绑定，工作台可靠性主题仍不存在。该并行会话更新未被本次补丁覆盖或纳入本会话提交。

生产静态 `research_graph.js` 与工作区修复文件一致（现有服务直接读取静态文件）。8765 主进程仍是 PID3592723，未重启。线上能读取新增 registry 的28条记录；ENG028 的 partial 状态带已记录的会话标识但不应标为活动，不能据此认定运行中的 Python 进程已加载活动计算函数。

08:00 最终只读 Firefox 再验：ENG028 图谱父节点 `rg-eng-lifecycle`、归属下拉框值一致，详情显示真实会话 `01a23928-9bf7-75d0-9cbf-485ebfccc74c`、更新时间与“未标记活动”，无运行高亮；ENG027 仍为未归类、无运行高亮。已核对并保留 ENG028 会话暂存的 registry、action-review.md 及其测试，不随本次提交带入。

结论：源码、CPU、隔离浏览器及线上历史读取验收通过；真实活动会话经8765计算并显示的端到端验收、ENG027 的实际方案绑定仍待唯一集成执行者完成。ENG028 已完成既有方案绑定；ENG027 集成时按当时最新 GET／revision 保存与复核，不直接改图谱文件。本会话补丁仅含上述组件、对应两项测试与本报告；不新增页面、服务、GPU作业或管理入口。
