# v058 05:11 生产巡检

05:11(+08:00)有限巡检：008实跑9254/12000、末条指标9254，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条均1e-5；9k完整断点已发布（SHA256 b6c0cd699329686cd72b9c84f26830515264cc010023e73e453c941580a8ab72），12k未发布。原20k四阶段均complete：开门0/10、抓袋0/10、关门3/10、开机0/10，均无效0且未人工视频复核；8033已stopped，8034旧30k服务保留。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k等待完整12k，retry_at=2026-12-03T05:16:30.310963+08:00。本轮GPU提交/工程修复/服务停止均0；证据：reports/training/night-20261203/patrol-0511.json。

真实job b1k2026__v0__v00__train008，A100 GPU0，原train008输出；类别科研，主题rg-v00-stage、方案rg-v00-stage-bag，图谱revision54绑定已核对。全量jobs未见其他running训练或评估。未提交GPU动作或尝试修复，blocked保持；保留其他会话开发改动，有限巡检后由现有timer继续。
