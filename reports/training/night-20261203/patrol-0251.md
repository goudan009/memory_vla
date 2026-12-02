# v058 02:51(+08:00)有限巡检

02:51(+08:00)有限巡检：008实跑6784/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效8（八次stage_timeout），关门7e25517e0311成功3/有效9（六次stage_timeout），均无效0、分别余2/1且仍running，未人工视频复核。8033四会话配额仍由两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:55:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。

计划SHA256：6ba01e01e54069087132e5d0a53a3922f3b669d5a89a0d5b381b178b55197578。类别：科研；主题沿用阶段拆解与低LR续训既有方案。唯一执行者Codex /root；所有GPU状态经8765查询，未新增preview/start/恢复请求。

作业归属：开门PID3709502、4090 GPU0、train009/step020000/eval/task040/eval004；关门PID3709688、GPU1、eval005；008 PID2887761、A100 GPU0、原train008输出。原20k SHA2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8，策略8033/PID2661336 ready，A100 GPU3、4会话上限。逐回合seed、有效性、失败原因、录像路径及训练指标见同名JSON，结果未人工视频复核。

8765设备遥测：local/remote/Ada均ok，snapshot checked_at及显存见JSON。A100 GPU0约36.3/81.9GB、GPU3约13.5/81.9GB；GPU1/2约32MiB。4090两卡仍运行现有评估；可用显存不代表共享策略会话可新增。未达显存利用目标的设备保留现状，不扩大预算补占。

006 paused12000、009错误append001 paused33766、007 complete12000且worker均退出。抓袋b0ded3c75cd8 complete 0/10、旧30k f16ea76cebe4 complete只复用。009安全回退、006 Batch32不符、Git旧版预检、Ada部署及NVMe2未验收沿用局部阻塞，不重试。下一轮2026-12-03T02:55:00+08:00重新查资源与所有running；完整12k前不派发008评估，08:00后不派发新任务。

本轮原子更新本地回执，维护night state、morning_report与progress，按共同Git锁精确提交；保留其他会话未提交代码。
