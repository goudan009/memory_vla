# v058 有限巡检 · 2026-12-03 02:26 +08:00

本地唯一执行者Codex /root；main读取时0151862。计划SHA256为6ba01e01e54069087132e5d0a53a3922f3b669d5a89a0d5b381b178b55197578，有效期至08:00+08:00。类别科研，主题沿用rg-v00-stage及已有方案；工程仅执行记录回传。本轮读取handoff并保留局部blocked，全部GPU查询通过8765；无preview/start、恢复、修复或删除，不等待GPU结束。协调器父进程已持有patrol.lock（invocation=sending），不再启动第二执行者。其他会话未提交代码保持原状。

02:26(+08:00)有限巡检：008实跑6326/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch64，6001–6050首50步验收保持通过；9k/12k未发布。原20k开门ce825e6e0099成功0/有效2（两个stage_timeout），关门7e25517e0311成功1/有效4（三个stage_timeout），均无效0、分别余8/6且仍running；未人工视频复核。8033四会话配额仍由两双环境评估预留，开机waiting，retry_at=2026-12-03T02:30:00+08:00。本轮GPU提交/修复0，已完成与blocked沿用；006 paused12000、009错误append paused33766、007 complete12000且worker均退出已由jobs复核。证据见reports/training/night-20261203/patrol-0226.md及.json。

## 证据与边界

- 真实接口快照：reports/training/night-20261203/patrol-0226.json，观测时间2026-12-03T02:26:16+08:00。包含services、全部training/jobs、全部running launch/jobs、活动inference/jobs及008的配置/指标/checkpoint索引摘要。
- 008实际Batch1×8×8=64、constant/warmup0，Adam/RNG/cursor retain，保存9000/12000。step6326 lr_used=0.00001、梯度范数0.2845088243484497、25.27361676530455 samples/s。当前完整保存仍step6000 SHA7c7fc07a1db6c09bd329b3dfab44a9aa2c4c981e572dbc266377b293e79095c9；未解锁eval008-12k。
- 开门ce825e6e0099/PID3709502，4090 GPU0双环境，原20k/eval004。seed42/43均stage_timeout，各858步。关门7e25517e0311/PID3709688，GPU1双环境，eval005，seed42/44/45均stage_timeout480步，seed43成功239步。物理判据的部分结果，不作最终成功率结论；stage_summary与stage_records一致。
- 两评估权重SHA2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8。录像以stage_records.video_ref为准；开门已有4个视频文件但仅2条有效记录，不将文件数量当有效分母。完整路径和所有已记录视频在JSON中。
- 8033 ready/PID2661336、A100 GPU3、connection-v1/max_envs_per_service4，匹配原20k。两项running双环境仍预留全部4会话；未因表面显存余量超配。8034属于旧30k，本轮未改动。
- services local checked_at02:26:11，GPU0 29036/49140MiB、GPU1 33991/49140MiB；remote checked_at02:27:11、last_seen02:26:12，GPU0 36299/81920MiB、GPU1/2各32MiB、GPU3 13519MiB。远端checked_at有约一分钟时钟偏移，保留原值；空processes不代表无作业。
- train006 paused12000/worker_alive=false且既有Batch32不合规；错误009append paused33766/worker_alive=false；007 complete12000/worker_alive=false。只读核对终态，没有自行解锁、重试或续跑。抓袋0/10与旧30k10回合完成证据沿用，不重复。Ada/Git旧版本/NVMe2阻塞沿用。

下一轮于2026-12-03T02:30:00+08:00后重查全部running与至少两个策略会话余量；开机资源就绪后重新GET认证stage，再沿既有请求先写意图、preview、核预算、start。008完整12k后才可解锁其评估，原20k优先；08:00以后不派发新作业。状态、progress与原子节点回执同步，调用已有协调器汇总；共同Git锁内仅精确暂存本轮执行记录并fetch/push，分叉且预检不可用则记录局部阻塞。
