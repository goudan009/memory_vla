# v058 03:50 有限巡检

03:50(+08:00)有限巡检：008实跑7818/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，首50步均1e-5；9k/12k未发布。原20k开机4f069ed91379已complete，成功0/有效10、无效0，十条记录均stage_timeout534步；四阶段开门0/10、抓袋0/10、关门3/10、开机0/10，均未人工视频复核。全部原20k评估终态且无活动依赖后，经8765停止8033/PID2661336，复查stopped，A100 GPU3显存13519→6777MiB；8034旧30k服务未操作。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T03:55:07+08:00。本轮GPU提交/工程修复0，释放本批推理服务1；证据：reports/training/night-20261203/patrol-0350.json。

唯一执行者Codex /root；main d83b332；主题rg-v00-stage、抓袋方案rg-v00-stage-bag沿用。开门/抓袋/开机0/10的Wilson95%区间0–27.8%，关门3/10为10.8–60.3%；各阶段独立，不合并为完整任务成功率。全部running节点已对账，原job与配置保留。
