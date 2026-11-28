# B1K-2026 V0_0 四 A100 严格恢复验收

2026-11-29，8765工作台提交并恢复 `v0_0__test04__exp01__run002__preflight001`。该作业为工程验收，不计正式训练次数；正式候选run002从通用N1.7重新初始化。

配置：Task40 180/20隔离划分、官方通用N1.7摘要 `6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d`、上游ace36d935b376fbf25cd56371e23877b95407c40、4×microbatch4×accum8=128、torchcodec、6000步scheduler、每2000步定期保存。工程作业仅在step2强制安全保存/暂停、恢复后step4提前结束。上游支持的DDP、workers0及梯度检查点是已记录的工程选择，区别于官方示例默认ZeRO2/workers8。

| 证据 | 实测 |
| --- | --- |
| 四GPU UUID | 182f3808-2eaa-8d68-36cf-47cc6a008d70；a9b38e95-c9d0-2d81-d4cc-793682058936；996ed9bb-ef43-12e7-2d63-be949b64988b；1bf501ca-0d49-a508-ea75-17e5c5a35e82（均以GPU-开头） |
| 初次提交 | torchrun PID3061207；rank PID3061725–3061728 |
| step2 | 每rank64样本、合计256；有限非零梯度，各rank记录非零参数变化1.81e-7至3.26e-7 |
| 安全暂停 | state=paused、step2完整checkpoint；worker退出后GPU0–2回到32–35MiB，GPU3保留原LeRobot约19391MiB |
| 恢复提交 | Workbench resume preview通过后同run提交，torchrun PID3123551 |
| optimizer恢复 | ranks0–3各537个state条目，最大optimizer step=2，与trainer step=2一致 |
| scheduler恢复 | ranks0–3的last_epoch均为2，延续6000步原scheduler |
| 数据恢复 | ranks0–3 cursor samples均从64继续，最终每rank128、总512 |
| 实际继续更新 | step3/4，各rank均测到非零更新；普通step2/4耗时9.57/10.05秒，加载与保存另计 |
| 完整状态 | optimizer.pt、scheduler.pt、trainer_state.json、4份rng_state_N.pth、4份dataset_state_rankN.json，逐文件SHA256登记 |
| 最终终态 | state=complete、step4、worker已退出、rank_update_verified=[0,1,2,3] |
| step4权重摘要 | dff8665e9449d99924ae303b4e10f3b42eae6030a29911c3f58aaa00a1c47535 |
| GPU训练峰值 | 45018196480字节，约41.93GiB allocated；nvidia-smi总占用约43.85GiB，GPU3含原LeRobot约62.7GiB |

第1步处于warmup的初始LR=0，所测参数变化为0；从step2开始四rank实际更新已验证。未以该步误判训练失败，也未修改学习率。

证据ZIP：`four-rank-preflight-evidence.zip`，SHA256 `b87edb4fef1012c7e9e267424251817ea715c23365252c17445ea55c25607808`。其中保留job/config、全部metrics、rank恢复事件、checkpoint索引及训练日志。目标checkpoint位于A100的 `/nvme3/projects/memory_vla/training/b1k2026/v0_0__test04__exp01__run002__preflight001/checkpoints/v0_0__test04__exp01__run002__preflight001__step000004`。

本项证明四rank训练及严格恢复，不证明6000步已完成或Task40任务成功；本次没有新增仿真回合。原GPU3 LeRobot和V2.1暂停作业保留。
