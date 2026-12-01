# Train007/6000 与 Train005/6000 开机动作诊断

2026-12-01，工程主题“评估链路验收 / 闭环与暂停恢复”，计划 `workflow/plan-v015.json`。main已正常同步到 `1f22a985526a8227f369a68cc27c4db37554e07c`；保留其他会话未提交内容。本次仅使用CPU处理既有数据，新增训练、评估、GPU冒烟、仿真启动均为0。

## 数据与身份

| 模型 | 已有eval/job | 开机有效回合 | 控制步 | checkpoint SHA256 |
|---|---|---:|---:|---|
| Train007/6000 | eval001 / 571fe58ece30 | 10，seed42–51 | 5340 | 81c32471c0d8ac90148dddea01672c8e802ec44f51603ea063142240e38830aa |
| Train005/6000 | eval006 / da7c36740382 | 5，seed42–46 | 2670 | 7840580fb240f8a5b041b4e5c0d9b4f465c0222dfc7cc382579078225983342b |

两组已有runner终态complete；每回合534步、30Hz、17.8仿真秒，原结果均为stage_timeout（0/10、0/5）。仅取stage `task040_b57d225aa65a` / skill_7，官方源episode8180 frames3033–3300；Train005 eval006的关门单元及eval007开门数据均排除。未因本次诊断重算成功判据。

全部15条trace通过unit/seed/attempt、恢复28维qpos、连续tick、模型动作与step一一配对、物理frame和记录步数校验；缺失/跳过0。旧Train005记录缺seed/attempt，仅从相同unit的冻结计划取得；原日志不改写。原始JSONL副本SHA与来源一致，CSV/NPZ均保存全部动作、qpos/qvel及时间。

## 2026实际映射

锁定BEHAVIOR `a8247a8cc1633fe1ca0cc66aa07243d46c64f155`，复用实际r1pro资产USD/YAML、模型r1pro.json、官方eval_utils.py、Robot/EntityPrim和已认证开机场景快照。USD图广度优先关节顺序与快照controller_groups目标吻合，最大静态差4.36008e-5 rad。未套用2025的state schema，也未启动模拟器查询DOF。

| action索引 | 分组/控制含义 | qpos索引 |
|---|---|---|
| 0,1,2 | 底盘归一化速度输入，x/y映射±0.75m/s、yaw映射±1rad/s | 0,1,5；不能直接减位置 |
| 3–6 | 躯干绝对位置rad | 6,7,8,9 |
| 7–13 | 左臂绝对位置rad | 10,12,14,16,18,20,22 |
| 14 | 左夹爪归一化指令 | 24,25；不能直接减位置 |
| 15–21 | 右臂绝对位置rad | 11,13,15,17,19,21,23 |
| 22 | 右夹爪归一化指令 | 26,27；不能直接减位置 |

双臂关节按左右交错排列。实际action_normalize=false，躯干/双臂JointController为position、use_delta_commands=false、command_input/output_limits=null；其_compute_goal仍按关节位置范围裁剪目标。每组归档含完整映射、限位、实际配置、来源副本与SHA256。

## 主要发现

8010步中模型预测和实际下发23通道逐值一致，最大差0。记录的下发动作位于JointController内部限幅之前，三线曲线中预测与下发重合。

主要残差集中于右臂第4和第6关节。第4关节资产限位约[-2.094400,0.349100] rad，第6关节约[-1.047198,1.047198] rad；模型部分目标越限，真实关节停在限位附近。源码的裁剪逻辑和饱和平台相符。

| 模型/范围 | 关节 | 下发-实测MAE(rad) | 越限步数/总步 | 绝对残差和位于越限步的比例 | 派生限幅参考MAE(rad) |
|---|---|---:|---:|---:|---:|
| Train007全部10回合 | 右4 | 0.020243 | 1851/5340 | 97.64% | 0.000483 |
| Train007全部10回合 | 右6 | 0.007327 | 1108/5340 | 96.58% | 0.000257 |
| Train007共同seed42–46 | 右4 | 0.027630 | 1221/2670 | 98.34% | 0.000464 |
| Train007共同seed42–46 | 右6 | 0.009863 | 720/2670 | 97.47% | 0.000257 |
| Train005共同seed42–46 | 右4 | 0.008155 | 728/2670 | 94.86% | 0.000430 |
| Train005共同seed42–46 | 右6 | 0.003463 | 474/2670 | 90.97% | 0.000411 |

“派生限幅参考”仅为按资产限位clip(下发目标)的计算结果，未冒充实际内部target日志。Train007较大的原始MAE主要对应更多越限目标，不能直接解读为控制器跟踪能力更差，也不能证明越限是任务失败的唯一原因。

异常时间点：Train007最大残差0.182176 rad，seed45右4 tick281（9.3667s），下发-2.276577、实测-2.094401；Train005最大残差0.244304 rad，seed43右4 tick474（15.8s），下发-2.338705、实测-2.094400。Train007最大相邻指令/实测变化分别0.176936/0.174599 rad（seed48 tick9 / seed50 tick12）；Train005为0.166502/0.141322 rad（均seed42 tick161）。首跳另列，未与相邻指令差混合。

按共同种子，右4指令二阶差分P95 Train007为0.035379、Train005为0.047626 rad；实测对应0.027778/0.031680 rad。左4对应指令0.018764/0.024866、实测0.016289/0.023679 rad。这些描述统计显示预测端已有高频变化、实测也随之变化；不能仅凭原始MAE判断抖动强弱。差分均不跨回合、未乘30²、不作为加速度估计；相同种子也不保证两策略轨迹相同。

躯干跟踪残差较小：Train007全部/Train005全部的四关节平均MAE为4.04e-5/3.39e-5 rad，最大残差0.000526/0.000482 rad。躯干第4关节在放大图中有高频波动，但全回合实测最大绝对位置仅0.000465/0.000237 rad。左臂平均MAE为0.000495/0.000259 rad；Train007左2、左4也有较小的限位平台，完整逐关节越限计数保留在CSV。

已查看两组代表性回合的躯干、左右臂叠图。缺少原始diffusion chunk/chunk id、控制器内部target及末端/按钮位姿，未推断chunk边界或末端高度。

## 报告与数据

归档根目录分别为：

- [Train007 eval001报告](/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step006000/eval/task040/eval001/diagnostics/action_curves/report.md)，同目录[index.json](/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step006000/eval/task040/eval001/diagnostics/action_curves/index.json)可查全部回合。
- [Train005 eval006报告](/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/step006000/eval/task040/eval006/diagnostics/action_curves/report.md)，同目录[index.json](/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/step006000/eval/task040/eval006/diagnostics/action_curves/index.json)可查全部回合。

每根目录有`verified_mapping.json`、`mapping_source_*`、`source_*.json`、`joint_statistics.csv/json`（分回合18关节）、`joint_aggregates.csv/json`（全部/共同种子分开）、`measured_joint_statistics.csv`（全部28关节）、`anomaly_events.csv`、`analysis_summary.json`和`archive_manifest.json`（逐文件大小/SHA256）。

每回合为`envNN/<unit>/`（Train007）或`eval006/<unit>/`（Train005），保留原`trace.jsonl`、`actions.csv`、`actions.npz`、`summary.json`和10张PNG：6组动作及4组28维qpos。躯干、双臂图均叠加模型预测、实际下发、真实位置。总计15份JSONL、15份CSV、15份NPZ、150张PNG；大文件留原eval，不加入Git。

全部文件摘要及报告链接核验通过；清单不计自身，Train007为177文件/183238835字节，Train005为101文件/158737500字节。已通过工作台统一资源API核实目录并登记为数据：Train007 `resource:1447539239c26fb4f33c`，Train005 `resource:27dfe20006c9067ea993`。

## 复现及后续

使用现成CPU环境`/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python`（numpy1.26.4 / matplotlib3.10.1）。对上面任一eval根目录设置`eval_path`后：

```sh
CUDA_VISIBLE_DEVICES='' /nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python scripts/plot_b1k2026_stage_actions.py "$eval_path" --output "$eval_path/diagnostics/action_curves" --verified-mapping "$eval_path/diagnostics/action_curves/verified_mapping.json" --stage-id task040_b57d225aa65a
CUDA_VISIBLE_DEVICES='' /nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python scripts/summarize_b1k2026_action_curves.py summarize "$eval_path/diagnostics/action_curves"
```

映射复核使用配套脚本`verify`子命令，输入已存在的固定BEHAVIOR根目录、r1pro资产目录、模型r1pro.json和快照`outputs/benchmarks/web/20261201-020825-0ea0060c/snapshots/91526346d54a1922bc8c31c36acd32a1fd159543c1b7494c40ba41e68f5de6d9.scene.json`，绝不重新采集快照。

验证：动作trace单测2项通过，涵盖历史身份来源/显式冲突、逐步配对/缺步；真实15回合逐行计数、finite、NPZ tick、原始日志SHA均通过。后续正式阶段评估继续保留已有逐步日志和相同诊断归档，仅随已批准正式评估记录，绝不追加诊断回合。
