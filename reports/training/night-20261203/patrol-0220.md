# v058 有限巡检 · 2026-12-03 02:20 +08:00

本地唯一执行者Codex /root，main读取时8bdc2a0。计划SHA256为6ba01e01e54069087132e5d0a53a3922f3b669d5a89a0d5b381b178b55197578，期限08:00+08:00。类别科研，沿用阶段拆解训练主题rg-v00-stage及既有方案归属。本轮仅通过8765查询，GPU提交、重试与工程修复均0；其他会话未提交代码保留。

## 真实运行证据（02:19:51–02:19:56 +08:00）

- GET /api/training/detail?device=a100&benchmark=b1k2026&run=b1k2026__v0__v00__train008&arm=baseline：job b1k2026__v0__v00__train008，running，PID2887761，worker_alive=true，A100 GPU0，6215/12000。step6215实际lr_used=0.00001，梯度范数0.3104426860809326，25.52889919547038 samples/s。6001–6050共50条lr_used全1e-5；Batch1×8×8=64，constant/warmup0，Adam/RNG/cursor retain；保存策略9000/12000。checkpoint_index仍complete=true/step6000，SHA7c7fc07a1db6c09bd329b3dfab44a9aa2c4c981e572dbc266377b293e79095c9，checkpoints仅列6k/4k，无9k/12k，不解锁eval008-12k。输出Output/B1k2026/v0/v00/train008。
- GET /api/launch/jobs?benchmark=b1k2026：所有running评估为开门ce825e6e0099/PID3709502/GPU0双环境及关门7e25517e0311/PID3709688/GPU1双环境。开门task040_8f4e844fcf43成功0/有效2、失败2、无效0、not_reached0、计划10/余8，seed42/43均stage_timeout（858步）；关门task040_ffd654eaff30成功1/有效2、失败1、无效0、not_reached0、计划10/余8，seed42 stage_timeout（480步），seed43 success（239步）。均仍running，不将部分成绩当终态；物理判据记录，未人工视频复核。
- 开门输出Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval004，视频env01/videos/env01-ep8180-f780-f1209-r001-a01.mp4、env02/videos/env02-ep8180-f780-f1209-r001-a01.mp4；关门输出同step/task的eval005，视频env01/videos/env01-ep8180-f2640-f2880-r001-a01.mp4、env02/videos/env02-ep8180-f2640-f2880-r001-a01.mp4。两项checkpoint SHA均2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8，阶段计数以stage_summary/stage_records为准。
- GET /api/inference/jobs?benchmark=b1k2026&device=a100：172.28.62.17:8033，ready/PID2661336，A100 GPU3，原20k路径和SHA匹配；serve_spec为connection-v1/max_envs_per_service4。两个活动双环境预留全部4会话，无至少2会话余量；开机waiting，retry_at=2026-12-03T02:23:00+08:00。本轮未preview/start。
- GET /api/services：local checked_at02:18:51，GPU0 28935/49140MiB、GPU1 34017/49140MiB；remote checked_at02:19:51（last_seen02:18:52），GPU0 36299/81920MiB、GPU1/2各32MiB、GPU3 13519MiB。processes数组为空不当作作业退出。设备报告沿用现有archive真实产物，本轮无存储操作。
- 额外核对抓袋b0ded3c75cd8仍complete，0/10有效、无效0、10录像、相同原20k SHA；不重跑。006已确认12k暂停与错误Batch32、009回退冲突、Ada及Git旧版预检阻塞均沿交接保留，本轮不重复尝试；旧30k完成结果沿用。eval006-12k依赖阻塞，eval008-12k依赖未完成。

## 下一轮

有限巡检继续核对所有running；至少两个策略会话和仿真资源释放后，开机须重新GET认证task040_b57d225aa65a，再按现有请求先写意图、preview、核预算、start。008完整12k证据通过后才处理其10回合抓袋评估，原20k优先。08:00后不派发，活动作业正常保留。本轮回执原子rename，状态与progress同步；调用现有coordinator生成status，在共同Git锁内仅精确暂存本轮记录、fetch并正常推送；分叉且预检不可用时局部阻塞。
