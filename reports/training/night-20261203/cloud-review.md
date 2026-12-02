# 2026-12-03 06:54（UTC+08）云端故障解除交接 · v058

用户本轮要求由云端提供修复、本地唯一执行者 Codex 验收并继续已授权任务。此文件是独立诊断/交接，不修改 plan-v058.json、计划哈希、已有节点回执、科学参数或08:00新任务派发截止。它不是新科研授权，也不证明已修复或已启动。现有008正常训练和有效评估证据保持不变。

## 已核实的根因与优先级

1. **P0 009历史断点纠正性追加。** 最新本地状态 observed_at=2026-12-02T22:54:35.153783Z：原20k完整父权重SHA 2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8，错误 append001 已暂停33766且 worker 退出；preview HTTP400 “a continuation already exists; inspect/resume that phase first”。main 的 benchmarks/b1k2026/training/continuation.py prepare() 确实在 phases.glob('append*') 发现任意 job.json 就拒绝。当前 lifecycle 文档第32行亦明确禁止旧父目录重复追加；新追加实现为 in-place-v1，旧 append001 为独立历史目录。不能仅删除此判断：需显式纠正性追加入口，核对旧 append worker/队列均退出、停用错误自动续跑、原父 SHA/recipe/data/world size/optimizer/RNG/cursor 完整，并验证根目录新输出与 legacy append001 不冲突；不覆盖旧权重/指标/评估，不创建 Train010。优先检查现有 in-place-v1 能否安全承载这次纠正：根目录新25k/30k和旧 append001 内同名步数必须按完整路径及SHA分离，UI/评估解析不得混淆。若使用独立尝试目录，必须同步核对现有 manager、checkpoint index、推理解析及图谱身份，而非另写训练脚本。要求显式 microbatch8、accumulation4、effective64、双A100、constant 1e-5、warmup0、累计30k，先 preview 对照锁定配方再 start，同一请求；前50个真实更新再核验 LR/Batch。CPU回归至少覆盖旧追加仍活跃时拒绝、旧暂停后允许明确纠正、两次提交去重、旧记录/权重不覆盖、同名步数解析/评估归属、父状态继承。未能通过则保留局部 blocked，不绕过。

2. **P0 006错误Batch。** 归档原6k为1×8×8=64；06:54状态确认12k补训为1×4×8=32且已退出，旧目标20000。原始提交请求未在云端查到，先检查本地 job-before-step06000（按实际文件名）、additional_events.jsonl、job.json、effective_config.yaml、提交回执及真实 samples 差分，定位来源。不能在错误12k基础上改回Batch64并称为原6k→12k对照。只从仍完整的原6k断点纠正，保留错误12k证据，不能覆盖同名保存点。复用009的安全纠正能力；若原6k完整状态不可用则报告，不自行换方案。当前 phase_batch() 只检查 GPU×microbatch×accumulation 等于传入/推导 effective，并不会强制符合v058的64；在本计划 preview/start 前增加明确锁定值比对，不能把所有未来科学实验硬编码为64。核验预览、实际配置、首批真实指标后才继续。

3. **P0 值守解除机制。** scripts/night_coordinator.py 的 TERMINAL 含 blocked，prompt_for()/tick() 只选择 ready/running，因此后续巡检不会主动修复006/009。不是简单把所有blocked变ready。此次由唯一Codex在巡检锁内接管上述两个明确节点，先只读对账并核对修改权；完成针对性修复与测试后，在原计划哈希不变且未到截止时，使用原回执协议把已确认可执行的具体节点更新为 ready（附新代码SHA、测试、原阻塞解除证据、实际作业核对）。任何不明提交先对账，未解决的节点保持blocked。长期修复：为工程可恢复阻塞设计带 retry_at / 有界诊断次数 / 输入证据或修复版本变化的诊断状态，诊断≠GPU启动；增加回归覆盖独立任务继续、阻塞不被无限重复、证据变化后重新预检、无证据不得解除、到期不派发。当前已有恢复巡检防不明提交逻辑应保留。优先本地显式接管，不为今晚重构调度器。

4. **P1 Git 2.34与修改权。** 最新可见 sync_status 仍为03:01 local_uncommitted_changes，06:50 progress 仍声明保留其他会话未提交代码；并不证明所有相关文件均被修改。Codex先检查 git status --porcelain / git diff --name-only / git diff --cached --name-only，确认 continuation、协调器与测试等具体文件的修改归属。无重叠时，在现有共同Git锁内做限定文件修复、提交和同步；有重叠时保留双方，先完成交接或由本地负责合并；不reset/stash/force。Git2.34不支持 merge-tree --write-tree，干净 fast-forward 可复用；分叉时优先现有可验证的安全机制，不能将预检不支持视作已通过。此项不应挤占008或主线修复。

## 本轮行动顺序

- 立即读取最新8765和本地Git状态；无需再次启动一个Agent。确保008继续正确训练，12k完整发布且08:00前符合既定条件即启动10有效回合抓袋评估，晚于截止则待白天。
- 若能在截止前完成以上009/006工程验收，按v058原预算启动已批准的纠正训练；若不能，保留明确未完成项，已运行作业正常完成。没有必要为了填卡降低安全标准。先解决009，不将工程适配、三环境或Ada排查作为全局先决条件。
- 回传一份短报告：实际文件修改权/冲突路径、是否采用修复、针对性测试结果、源码SHA、工作台生效版本、preview与start结果、真实LR和Batch、未解决原因。修复未验收不能宣称已完成。不要删除任何权重，不直接编辑checkpoint index，不重启活动worker。

云端已读 main 源码与06:54状态；尚未取得本地具体冲突路径，未修改共享执行源码，未运行服务器测试或操作GPU。现有 Codex 负责安全部署和执行。
