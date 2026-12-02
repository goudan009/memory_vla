# 工作台可靠性 · 夜间阻塞恢复

类别：工程；主题：工作台可靠性（优先复用已有主题）；方案：夜间故障恢复与配置一致性。用途：避免已批准任务因工程错误长期停摆。不占 Train 编号，不修改模型版本。状态：诊断策略 CPU 验收通过，现有协调器接入/本地部署/图谱登记待验收。

## 根因、证据和此次交付

- v058 009 从20k纠正追加遇到 HTTP400 legacy continuation 冲突；006 错误 effective Batch32；两者被 blocked 后持续不再派发。008继续正常运行，原20k四阶段40回合已完成。详见 reports/training/night-20261203/cloud-review.md。不能把模型低成功率本身当成工程错误。
- scripts/night_coordinator.py 的 runnable 仅包含 ready/running；blocked 即使资源充足也不再交给 Agent。新增 **纯诊断选择模块** scripts/night_blocker_recovery.py（8bec21d）及 tests/test_night_blocker_recovery.py（790a30b）。它没有独立入口、定时器、API或GPU调度，不另建系统。
- 云端容器镜像同一文件执行 `python -m unittest discover -s tests -p 'test_night_blocker_recovery.py' -v`：6/6 通过（历史blocked仅诊断、独立节点不受影响、冷却、有限次数、带本地修复证据的新信号、硬门禁、计划隔离、依赖）。源码 Git blob 8985e21baeed1b2359c8648e6a8a3a436fc4ba62，测试 Git blob 12cdf3c7d829a004b2526ef022addc457f699a17；尚未验收真实协调器调用链或8765。
- 因当前唯一执行者 Codex 正处理原协调器及训练入口，未确认本地具体冲突文件，云端不覆盖这些共享源码。以下接入由同一 Codex 完成。

## 最小接入（P0，不新增状态服务）

1. 按 AGENTS.md 和现有共同Git锁核对文件归属，合并已提交模块；仅在现有 scripts/night_coordinator.py 接入。保持同一计划 hash、现有 receipts、invocation.json、patrol.lock 和 timer。import 兼容脚本直跑和 tests 的模块导入（例如 try relative import，except ImportError absolute import）。
2. view() 保留原 blocked，不把它当执行 ready。将 receipt 中可选 blocker_kind、repair_signal、repair_evidence 透传到 row；receipt 无效、人工暂停/取消、权重身份不明、缺批准、安全门禁不得自动解除。历史未分类 blocked 可只读诊断并分类。明确资源等待用现有 waiting/retry_at，不消耗工程诊断次数。
3. tick() 在 deadline 校验后读取原 invocation.json；先处理 sending/failed 的原只读对账恢复。正常轮调用 `diagnoses, hints = recovery.select(rows, previous, digest, now)`。即使没有 ready/running，只要有 due diagnosis 也调用原 Agent；每轮最多一项诊断，独立 ready/running 仍照常处理。将诊断状态提示合并到现有 status.json 节点，不创建第二套状态表。耗尽诊断预算时记录具体阻塞、责任人、需要的新证据/决策和处理建议；不是默默停止。计划到期仍不得新派发。
4. 在原 invocation.json 的 sending 和 returned/failed **均持久化** `blocker_diagnoses=recovery.claim(previous, digest, diagnoses, now)`（恢复轮保留 history，不扣新诊断次数）。沿用原原子写入与锁；避免进程退出后计数归零。每节点同一证据2次诊断、间隔10分钟；有明确本地修复证据的新信号允许重新诊断，单计划最多4次；上限后明确升级而非无限重试。该阈值为工程初值，不涉及科研预算。不能把报告提交 SHA 或时间戳冒充修复信号；仅本地已测试并部署的相关修复版本/可验证证据可作为信号。云端新诊断可被读取，但须本地确认。
5. prompt_for() 新增单独的诊断任务区（diagnostic_only），不混入 runnable。对历史 unknown 先查原因；engineering 可在同一局部预算内复现、最小修复、CPU回归、发布验收；只在原授权内、对账无重复提交、预检和配置锁定均通过后，由本地执行者用含 recovery_evidence 的原回执把该节点置 ready；**本轮不得从该诊断节点启动GPU，下一轮正常派发**。不改变其他节点、不重置 cancelled/expired/complete，不把失败测试/普通Git变化作为解锁依据。增加协调器回归校验：诊断轮后旧 blocked 回执若无实际解除证据却变 ready/running/complete，则保留/恢复 blocked 并报告；不把提示词当唯一安全保证。若已出现实际提交先对账，不直接改状态掩盖真实作业。未知身份和审批问题只升级，绝不盲目启动。
6. 本地 tests/test_night_coordinator.py 补集成测试：全 blocked 仍诊断；有独立 ready 同时推进；重启保持诊断预算；到期/人工暂停/不明提交无GPU操作；新证据重入；无证据不得解除；同一节点无重复启动；旧测试全通过。只用现有CPU/模拟测试，不跑新GPU科研任务。真实服务仅验收读取状态与回执；不重启活动worker、不修改冻结源码。
7. 工程记录：使用现有 GET /api/research-graph 匹配工程主题及方案，按实际支持的工程记录入口登记本次真实CPU验收/源码与报告路径，GET复核。只创建一项持续维护记录，后续同类修复更新它，不能每次巡检创建节点。若现有接口只支持GPU工程作业，先在本记录留待接入说明，通过现有工程记录适配做最小补齐，不伪造作业、训练号或图谱绑定。实验管理默认一句话「避免工程故障导致任务长期停摆」，显示待接入/修复中/待验收/已验收；技术细节点击现有详情看。不要增加独立Bug页面。

## 后续同一工程主题的验收顺序

- P0：历史断点纠正追加（保留旧权重与谱系）；科研计划→preview→实际配置→首50步一致性；避免未经授权的错误续训。
- P1：Git2.34兼容、具体文件修改权与代码验证/发布的自动交接；按实际故障修复共用前后端。
- 每个实质Bug补失败回归，复用已有API/CPU/浏览器测试。只登记真实修复和证据，避免流程/页面/脚本膨胀。已有科研计划不因工程修复而改变。
- 仅在原有效授权下继续科研；不延长 v058 的08:00新任务派发截止，不直接启动/停止GPU、不删除权重。

完成标准：新代码真正部署且本地测试、timer行为、现有图谱登记均有证据，历史blocked能被重新诊断，工程修复验收后自动恢复已授权任务，不再仅靠反复巡检。当前不宣称这些部署与端到端验收已完成。
