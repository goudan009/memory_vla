# 运行进度

> 当前动作：执行用户新授权的V0_0 Task40 N1.7正式6000步训练准备；已通过8765复查A100、资源下载作业、训练能力和身份查重。训练尚未提交。
> 完成量：数据已完成；GPU训练4/4 optimizer steps；严格暂停恢复完成；闭环1/1有效回合，任务成功0/1，Q-score0。正式run002当前0/6000步。
> 下一步：先补齐受控的4090→A100资源传输/登记入口或管理员配方，再准备固定N1.7源码、权重、Task40切分及兼容环境；实现并真实验收2026 A100四rank与完整恢复入口；匹配preview通过后才启动run002。
> Agent Session：Codex root / 2026-11-28
> 机器：4090-WYH，本机GPU1（真实UUID见task.md）
> 代码版本：数据/请求f075360；首次启动修复57ebcb3；完整断点恢复接口修复6fe2660。
> 配置：docs/v1_2/task40-6000-proposal.json；run001原配置保持不变。

| 阶段 | 状态 | 记录 |
| --- | --- | --- |
| 身份与配置锁定 | 已完成 | b1k2026 / V0 / V0_0；test04 exp01 run001；Task40-only；用户授权查重分配 |
| Task40 数据物化 | 已完成 | 180训练/583195帧、20验证/64360帧，tasks=[40]；资源resource:3f17d7b73cf4c0d41e00；manifest SHA256 24d71f4d7ff2a8a5832e95598789a0dbc7f378aacecf6fe5e03c29c46d5217fc；原始数据不改 |
| Task40 真实训练 | 已完成 · 2/4步安全暂停 | 实际job v0_0__test04__exp01__run001；首次PID2999500初始化失败未更新，原始DeepSpeed错误保留。修复commit57ebcb3后工作台同run attempt2 PID3003023，Loss1.1937/1.1071，有限非零梯度，step2测到参数更新3.69e-5..8.60e-5；峰值35.88GiB。step2模型/optimizer/scheduler/RNG/cursor齐全，权重摘要d60948bf1b70c3ef51c6ea60afd5da352175c3481f4b485b047c141190e66683；worker已退出，GPU1回到原有6188MiB。recipe SHA256 126ae184563e0515d07979754eab93daa3a7785a25499b564a9badc06bf69295不变 |
| 同 run 严格恢复 | 已完成 | 首次恢复PID3005755因上游bool字段赋str失败，无额外更新；6fe2660修复并保存原错误和工程源码摘要。PID3023701恢复optimizer537项、累计step2、scheduler与数据游标2；继续step3/4，Loss1.0556/1.2040，两步均有非零梯度与参数更新，样本游标到4。19:03:37保存完成；工作台state=complete、step4、worker_alive=false。最终权重摘要20e6ea6d2a322f6ca6b3c1de028d21a2b5063e47c0d309b87f5aa4928d53e286，完整状态见checkpoint_index.json。26 passed/7 skipped、原生13 tests OK |
| Task40 自训练闭环 | 已完成 · 1/1有效回合 | job076b8962918c，19:08:43→19:46:15，returncode0；Task40 index0/instance301/seed0，GPU1、port8040、task_description、temporal ensemble、RTCoff。原生4857步，success=false/Q-score0；正式训练0步。输出evaluation/b1k2026/V_0_0/self_trained/v0_0__test04__exp01__run001__step000004__task40__instance00__attempt01 |
| 验收与归档 | 已完成 | 原生JSON529字节、MP4 25437478字节/4857帧/161.9s；完整解码通过，工作台GET四份产物均匹配。evaluator/策略/runner已退出、8040释放、GPU1回到6188MiB；report.md及training-acceptance-v031.json于e0756ea推送main，8765重载HTTP实测engineering_training_verified=true、正式训练false，3条原生job及6份JSON/视频保持一致；证据b1k2026-training-http-v031.json |

19:15更新：Task40 index0解析为官方instance301，seed0，原生timeout4856；场景导入完成，1个policy instance已加载，WebSocket health和connection通过，视频make_microwave_popcorn_301_0.mp4已写入。继续等待原生终态；下次检查不超过1分钟。训练证据ZIP已通过工作台导出，SHA256 c8896f832c699d636eb55a911c6111672bc23814a8dd0555febd5e6a2426becc。后端能力读取器及相关回归40 passed/7 skipped，commit be9f5ed已推送main；尚未创建真实闭环验收证据，能力不会提前标记通过。

19:31巡检：继续现有job076b8962918c，未重复提交。runner=ready（策略就绪、evaluator仍运行），原生JSON尚未生成，视频已增长至11534384字节；无新增异常。已整理report.md草稿，仍明确标为RUNNING，等待实际终态/可播放视频/资源退出后封存。git fetch确认本地main与origin/main一致。下次巡检不超过1分钟；不更改原生4856步终止条件、权重、实例或回合预算。

2026-11-29 00:06复查正式run准备：8765及A100在线；A100 GPU0–2各32–35MiB，GPU3占19391MiB/81920MiB且利用率约99%，原LeRobot作业保留。N1.7下载配方`b1k2026-n17-a100-task40-training-base`仍绑定直接HF下载，A100状态返回`LocalEntryNotFoundError`；当前资源管理没有4090→A100文件传输配方，禁止绕过工作台手工rsync。A100 `/nvme3` 空余约921GB；N1.7目标权重尚未出现。8765 `registered_model_versions.V_0_0.launch_ready=false`、`formal_training_available=false`；只提供本机工程训练链路。run001既有且完成，run002未创建。故本轮未preview/提交训练，也未改动既有作业、checkpoint或结果。
