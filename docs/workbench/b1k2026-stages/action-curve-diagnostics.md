# B1K-2026 动作曲线诊断（离线，无 GPU）

阶段评估已有 `progress/<unit>.jsonl`，每控制步记录 model_action、step.action、physical_state（真实关节位置与速度），无需重跑 Train007 或改在线执行器。

1. 先核对 Train007/step006000/eval/task040/eval001（job 571fe58ece30）及 Train005 已有开机阶段有效记录，实际路径以 workbench 为准。不要暂停或重复提交评估。优先复用终态有效回合；可以在其他回合运行时读取已完成回合。
2. 在已有 Python（numpy、matplotlib）环境执行：
   ```sh
   python scripts/plot_b1k2026_stage_actions.py <eval_root> --output <eval_root>/diagnostics/action_curves
   ```
   父目录合并记录不一定是单环境源记录；如 index 显示缺 trace，分别传 env01/env02，输出用不同独立目录。脚本对每个有效终态校验 unit/seed/attempt/控制步配对；不把无效、中断、缺数据当成功。
3. 先用当前锁定的 2026 R1Pro controller/action_idx、dof 名称及关节索引核对 `v2_1_preflight/state_action_mapping.json`（历史 2025 参考，不自动等同）。确认躯干、双臂为绝对 radian target，全部 23 维顺序与 28 维状态一致后，将核对依据及映射副本存入本次 diagnostics。再传 `--verified-mapping <已验证映射.json>` 生成同单位目标与实测叠图。无法确认则先只画原始输出/状态，不猜映射；底盘速度和夹爪不直接减关节位置。
4. 每回合输出 actions.csv、actions.npz、六组策略输出/下发曲线、28维实测位置曲线、summary.json；根 index.json 记录来源和缺失。输出保存在原 eval 下，原日志/视频不变。按实际种子对比 Train005/007 的开机评估，不把不同轨迹按步强行当标准答案。
5. 重点核对：模型输出是否先抖、下发是否一致、手臂真实响应是否随后抖；哪个关节持续偏离；保留每步 qpos/qvel 原值。预测输出是官方 policy wrapper 已处理的单步动作，并非服务内部原始 diffusion chunk；真实 qpos 不是下发指令。没有 chunk id 就不能宣称定位 chunk 边界；没有末端/按钮位姿就不能量化高度偏差。若确有必要，在下次已批准正式评估补原始 chunk、chunk index、控制器内部 target 和末端位姿，仅记录，不改变策略、控制或成功判据，不另跑冒烟。
6. 给用户交接两组 checkpoint、对应 eval/job、有效回合数、曲线/CSV/NPZ/index 路径、映射核对依据、主要异常及缺失字段。不要将大文件提交 GitHub；只同步短报告、轻量统计与路径。正式评估继续单卡双环境每配置10有效回合，已运行作业不干扰。

本工具仅处理 B1K-2026 原生阶段 trace；官方完整任务 evaluator 当前并无同格式逐步记录，不能假定可直接读取。先完成现有证据诊断，再决定是否需要扩展记录。

## 2026-12-01 已有开机数据归档

结果见 [Train007/005 开机诊断报告](action-curve-results-20261201.md)。本次未启动训练、评估或 GPU 冒烟。

- Train007/6000：`Output/B1k2026/v0/v00/train007/step006000/eval/task040/eval001/diagnostics/action_curves`，10回合，seed42–51。
- Train005/6000：`Output/B1k2026/v0/v00/train005/step006000/eval/task040/eval006/diagnostics/action_curves`，5个开机回合，seed42–46。eval006另有5个关门回合，未混入；eval007为开门，未混入。

本机可用 CPU 绘图环境为 `/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python`。已有脚本新增 `--stage-id task040_b57d225aa65a`，筛选独立开机记录；优先取 env01/env02 源日志，历史记录缺 seed/attempt 时仅从同一 unit 的冻结计划读取，显式冲突仍拒绝。每回合额外保存原始 `trace.jsonl` 及来源 SHA256。

配套 `scripts/summarize_b1k2026_action_curves.py verify` 从现有 USD 关节图、2026配置和已保存快照核验映射，`summarize <action_curves目录>` 导出逐关节/逐回合统计、全部28关节位置速度统计、异常时间点、报告与摘要清单。完整命令见结果报告。只读既有文件，不加载仿真。

躯干和双臂的下发记录是控制器内部限幅前的绝对目标；JointController仍会按关节位置限位裁剪。统计同时保留原始下发残差、越限步数和按限位计算的参考残差；派生参考不能冒充日志中实际内部 target。底盘输入为归一化速度，经控制器缩放；底盘和夹爪不计算目标减位置误差。

后续已批准的正式阶段评估继续沿用现有逐步日志，保留 `model_action`、`step.action`、`physical_state.joint_positions/joint_velocities`、恢复初态及终态身份；完成后离线归档。缺失的 chunk/内部 target/末端位姿只能随正式评估追加记录，不额外启动诊断回合。
