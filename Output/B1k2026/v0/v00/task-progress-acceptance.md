# Task Progress 迁移验收（plan v038）

状态：DONE（评分链路工程验收）。两个真实仿真回合已正常封存，工作台作业complete、returncode=0。已实测状态触发加分、丢失状态后的累计保持和双环境隔离；开门、抓起、放入、启动及加热的True分支未被本模型触发，不能宣称完整操作链条或Baseline能力验收通过。

## 计算口径

| 指标 | 计算方式 | 单位与性质 |
| --- | --- | --- |
| 2025 Task Progress；2026原始字段 `legacy_task_progress` | 每步计算任务专属检查项；各项在本回合内做逻辑OR；`100 × 曾满足项数 / 检查项总数` | 0–100%，单调不降；定义 `groot_2025_ever_checks_v1` |
| 2026累计目标进度；原始字段 `task_progress` | 从 `info.done.goal_status` 累计曾满足的自然语言目标条件索引 | 0–100%，单调不降；定义 `ever_satisfied_task_conditions_v1` |
| 2026当前/终态目标进度；原始字段 `current_task_progress` | 当前满足的目标条件数 / 目标条件总数 | 0–100%，可以回退 |
| 原生Q-score | 完整成功为1；否则在每个goal option中，统计“初始未满足、终态满足”的谓词数 / 该option全部谓词数，再取最大值 | 0–1，按终态；旧版与新版非空目标的公式一致 |
| 原生Success | 仿真原生任务成功判据 | 布尔值，不能由Task Progress替代 |

迁移checker与本机2025固定副本的Git blob完全相同：`8851047071b98866e51a0d061dcb7f91b280a308`。2025累计逻辑见 `Isaac-GR00T-n1d6-9b37aa1/gr00t/eval/sim/BEHAVIOR/behavior_env.py` 的 `step()`；新适配见 `benchmarks/b1k2026/evaluation/legacy_progress.py`。2026仅包装每个逻辑环境自己的object scope，不修改策略观测、动作、reward、Q或终止条件。

Task40有8个等权检查项，每项12.5个百分点：接近微波炉、接近台面、微波炉曾打开、袋子曾离开台面、袋子曾在微波炉内、微波炉曾关闭、微波炉曾启动、熟爆米花对象曾存在。检查项没有阶段先后约束；开和关可以在不同时间均得分，初始关门也可能直接得分。“抓起”沿用原始 `OnTop(countertop)==False` 的代理定义，不证明真正夹持；“接近”按底座/末端与目标link的XY距离小于0.5m，不检查高度。保留这些近似是为了旧口径一致，不应将100%视作完整任务成功。

2025默认评估超时为示教平均步数的2倍，当前2026协议为1.5倍。这影响跨年能力对比；本次保留2026协议，不为了提高分数延长回合。即使Task Progress公式相同，也不能忽略场景/数据/控制/超时等差异，直接把历史45%与新结果归因到模型或学习率。

## 本次真实仿真

- 工作台作业：`35dd9da32a61`；提交后真实PID `779137`。
- 权重：`b1k2026__v0__v00__train001__step006000`，SHA256 `a74cb3304218b5cffaeadb59190c999df901b47ed22db24bf9e335af10b20a7b`。
- Task40，public-test实例0/1映射301/302；seed0/1；每环境1回合，共2回合。
- TE开启、RTC关闭、timeout1.5倍（4856步配置）；原始任务说明；录像每24步写一帧，不改变动作控制。
- 4090 GPU0两个独立环境，A100 GPU3一个共享推理服务8033，PID2944681/start_ticks1436881853。
- 新产物：`train001/step006000/eval/task040/eval002/`；原有eval001不追加、不覆盖。

| 场景 / seed | 实际动作步数 / 终止原因 | 2025 Task Progress | 累计 / 终态目标进度 | Q-score | 原生完整成功 |
| --- | --- | --- | --- | --- | --- |
| 301 / 0 | 4857 / timeout | 37.5%（3/8） | 0% / 0% | 0 | False |
| 302 / 1 | 4857 / timeout | 25%（2/8） | 0% / 0% | 0 | False |

均值Task Progress31.25%；完整成功0/2（Wilson 95%区间0–65.8%，小样本仅用于工程核验）。配置max_steps4856，原生计数在4857步超时；没有延长预算。两个回合动作阶段实际各约1331秒，初始化另计。

真实状态证据：两个场景第一步均仅 `microwave_closed=True`，Task Progress12.5%，两个原生目标均False。301在step426的 `robot_near_countertop=False→True` 得25%，step457变回False而累计仍25%，step2273首次满足 `robot_near_microwave` 后升至37.5%；302在step218的 `robot_near_microwave=False→True` 得25%。完整时间线校正了实时巡检曾引用的2281步，该步不是首次加分。301共25条事件、11次检查项由True回到False，302共4条事件、1次回退；所有事件的8项OR结果、分数计算及单调性均逐项通过，终态与原生JSON及工作台API一致，无 `incompatible` 或部分失败分数。两个环境的不同累计项和时间线独立。

已通过ffprobe验证两份录像均可解码：672×448、20fps、203帧、10.15秒；抽查帧0、95、200，对应起始/中段/末段，画面呈现机器人视角移动。录像抽样和全部状态时间线未提供开门/抓取/放入/加热完成的证据。这是有界工程验收，不是模型能力的统计比较。

作业根目录为 `train001/step006000/eval/task040/eval002/`，下表链接相对于本报告：

| 环境 | 原生结果 | 逐项状态时间线 | 录像 |
| --- | --- | --- | --- |
| env01 | [JSON](train001/step006000/eval/task040/eval002/env01/json/make_microwave_popcorn_301_0.json) | [301_0.jsonl](train001/step006000/eval/task040/eval002/env01/progress/301_0.jsonl) | [MP4](train001/step006000/eval/task040/eval002/env01/videos/make_microwave_popcorn_301_0.mp4) |
| env02 | [JSON](train001/step006000/eval/task040/eval002/env02/json/make_microwave_popcorn_302_0.json) | [302_0.jsonl](train001/step006000/eval/task040/eval002/env02/progress/302_0.jsonl) | [MP4](train001/step006000/eval/task040/eval002/env02/videos/make_microwave_popcorn_302_0.mp4) |

原生JSON SHA256依次为 `f00eb4e0c7d453956b1d80968c24e2e497da6f41923751843f9ff5858fad55ac`、`a936dcc631a5ecf6bdcec88da52dc88f3ca31b0bb48ac74a8628fe6e61b38ee5`。时间线SHA256依次为 `3e7a44ab53d02a2f1df76530e97ed6f8383dbb97b195e34320807805686727d0`、`c007afb4d4ce6efce83fe6c9a447b155aef68cba69d29750a61f8618bf5e2c99`。

## 历史与回归保护

发现并修复了两处问题：前端把分数换成legacy时definition仍沿用goal；终态查询因新增空指标字段而重写旧归档。现在前端保留两个指标各自definition，后端比较归档时忽略仅新增的空字段。真实结果变更仍会更新，旧记录缺失指标仍为空，不能由Q推算Task Progress。

仿真前及终态查询后，历史65份文件的聚合SHA256均为 `6d3e69b0a9288463a3ccee9785409d867dba551a7897903c805937318b518eb4`。范围为原train*/run.json、data_manifest.json及既有eval001的job/evaluation/runner和原生回合JSON。排序路径后依次hash `path + NUL + SHA256(file bytes)`。该指纹是在发现查询重写问题、首次历史读取之后取的审计基线，不声称更早没有发生过归档schema刷新；原生历史成绩未被回填。

相关Python回归35通过、2因依赖跳过；Node适配器27通过；隔离Firefox通过非阻塞详情、共享评估控件、三Benchmark往返隔离及5种宽度检查。新增断言覆盖跨环境独立累计、状态丢失仍保留得分、reset、异常无部分分数、历史缺失不改写与字段definition。

## 资源收尾与结论

工作台确认8033没有运行/排队依赖后，通过 `/api/inference/stop` 停止本次唯一服务PID2944681/start_ticks1436881853；复查状态stopped，远端进程及GPU进程表均已无该PID，GPU3推理占用已释放。其他项目及独立性能预检未停止。未新增训练、未清理或覆盖正式训练/评估产物。

运行中一次实测4090 GPU0共27867/49140MiB、A100 GPU3共6777/81920MiB；这是双仿真+共享推理的有界工程核验，没有为显存占用目标额外派生回合或服务。保留全部正式验收录像、原生结果和时间线。

迁移的2025检查器及有效回合累计公式与旧实现一致，现已获得真实状态变化及终态落盘的证据，可在统一协议下记录Task Progress供后续比较。尚未覆盖的操作True分支必须在实际触发后再报告通过；当前模型两回合均超时、Q0、无完整成功，不能据此宣称Baseline操作能力达标。历史未记录Task Progress的评估继续标为未记录；如需该指标，使用新评估编号实跑，不能回填推算。
