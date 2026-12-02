# v058 03:27 有限巡检

03:27(+08:00)有限巡检：008实跑7420/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，成功0/有效4、无效0、剩余6；seed42–45均stage_timeout534步，未人工视频复核。8033 ready/PID2661336/A100 GPU3仍有开机依赖，保留；8034旧30k服务未操作。已完成开门0/10、抓袋0/10、关门3/10复用。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T03:33:00+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0327.json。

唯一执行者Codex /root；类别科研，沿用rg-v00-stage及rg-v00-stage-bag。仅通过8765只读核对全部running节点、jobs/services/checkpoint，未启动新GPU作业；现有定时器后续巡检。其他会话公共代码保持原样。
