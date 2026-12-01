# 20 最终闭环验收与四个未认证阶段的定向诊断

依据19报告与051fad7。已发布开门、抓袋、关门、开机，真实认证4/8。不得重跑16下载/visual、全量capture、双次校准或已认证四阶段，也不改其冻结物理源码/目录。不修改原整卡互斥，不停止其他作业。

## P0 先完成真实模型闭环（不等待剩余四项）

复用 workflow/stage18-open-door-request.json，GPU和策略服务按实际ready/空闲情况重新preview，严格保持checkpoint SHA、task prompt、seed、bundle和stage选择。启动前核对原作业已经正常退出；没有队列时不得标记queued，也不绕过锁。若原服务退出，走原服务管理器恢复同权重，不借用另一权重。按原18工程授权的预算执行：
1. 开门独立单元1轮，真实GR00T动作、有效/无效/失败、录像和artifact。
2. 开门+关门独立各1单元，首单元结束后暂停，再恢复只剩余单元；核对每次独立restore与录像归档。不得为制造暂停而修改物理过程。
3. 关门→开机连续1轮，两段不reset，记录真实衔接。两阶段用于验证连续执行代码，明确不是18要求的连续三段验收。若前阶段失败导致后阶段未达，照实记录；不能声称衔接成功。模型失败不等于工程失败，检查真实控制和正确分母。
不新增正式训练，不为工程验收更换已锁定模型。

## P1 定向定位失败（新增独立只测量模式）

19明确：前往微波炉/袋子原动作跑完但不达3cm/0.03rad、3tick；未记录逐步误差。携袋/放袋官方旧raw完全缺失_AG_MAGIC尾块，恢复后held=false，不能手工建立约束或以近邻冒充抓持。

同步本次提交并运行：
```sh
python3 -m unittest discover -s tests -p 'test_b1k2026_stage_failure_trace.py'
python3 -m pytest -q tests/test_b1k2026_stage*.py
```

仅在GPU实际可用且按现有工程资源授权后，通过原BenchmarkManager提交以下请求（gpu编号必须按实际调整）：
```json
{"kind":"b1k2026_stage_restore","mode":"official_stage_failure_trace","episode":8180,"max_actions":2610,"capture_job":"20261201-001920-c8eb0e81","gpu":0,"notes":"定位导航误差与真实抓取约束连续重建","certification":{"seed":42,"propagation_steps":4,"roundtrip_atol":0.002,"stability_atol":0.003,"position_tolerance_m":0.03,"yaw_tolerance_rad":0.03,"hold_steps":3}}
```
max_actions=2610是原始帧上界，不是每次回放长度或GPU训练步数。现有真实候选、物理restore和动作序列复用，两个导航分别恢复并执行原区间，逐步记录XY/yaw误差、真值、达到原阈值的最长连续tick数，不放宽原门禁。另从1377已认证的抓袋起点恢复，连续执行到2610（包括阶段间原始间隙），不reset、不逐帧注入、不手工生成AG。1840/2190边界如果实际held且前置成立且目标未达，调用原生save生成新的派生诊断候选及真实AG证据，全部restore_verified=false，不写stage_bundle，不改变当前catalog。若连续回放丢袋、没有真实AG或不达终点，保留发生的帧/真值和失败证据。

分析：导航先报告终点、最小联合XY/yaw误差及持续tick数；如果是累计动力学偏差，不能直接为通过而扩大阈值。可进一步使用任务操作可达性作为独立诊断定义，但须先建立依据和单独验收，不修改既有协议。携袋/放袋派生候选必须与官方边界图、机器人/袋子状态对比，并在新环境双次恢复和原动作余段认证；只有证明真实AG可恢复才讨论独立新证书。派生状态不是原始记录等价状态，不允许替换原候选或直接复用原证书。当前公开四项保持有效。最终连续三段只能在真实认证连续组合存在后执行。

本轮新增代码未运行本地Python/Isaac；先完成P0后再安排P1，不抢占现有GPU。报告真实job及证据，更新progress。无需继续自研跨版本状态迁移。
