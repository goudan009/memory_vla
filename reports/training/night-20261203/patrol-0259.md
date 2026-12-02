# v058 02:59(+08:00)有限巡检

02:59(+08:00)有限巡检：原20k关门7e25517e0311已complete，成功3/有效10、无效0（7次stage_timeout）；开门ce825e6e0099已complete，成功0/有效10、无效0（10次stage_timeout），均未人工视频复核。关门释放两会话后，沿原20k SHA与认证开机task040_b57d225aa65a请求，先落盘意图并通过8765 preview，核对2×5=10预算后仅start一次；真实job4f069ed91379/PID3762784/4090 GPU1双环境，输出train009/step020000/eval/task040/eval006，running，已记录0/计划10。本轮GPU提交1、工程修复0。008实跑6926/12000，PID2887761、worker_alive=true、实际lr_used1e-5、Batch1×8×8=64，前50步全1e-5，9k/12k未发布；eval008-12k waiting，retry_at=2026-12-03T03:05:00+08:00。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked不解锁。证据：reports/training/night-20261203/patrol-0259.json及同名.md。

执行者：Codex /root；只通过8765启动，保留其他会话未提交代码。方法V0.0，原20k checkpoint SHA256 2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8；认证源8180、registry ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0、原任务语言、seed42–51，Temporal Ensemble/RTC off不变。

关门独立阶段3/10=30%，Wilson 95%区间10.8%–60.3%；开门0/10与既有抓袋0/10，Wilson区间0%–27.8%。均为自动物理判据结果，未人工视频复核，不解释为完整任务成功率。逐回合seed、状态、步数与真实视频路径见同名JSON。开机尚无完成回合，服务8033因在跑开机继续保留。

下一轮由现有timer核对开机与008；008完整12k发布前不提交其评估。009/006/Ada的blocked等待人工或云端诊断解锁，不再重复预检或修复。08:00后不派发新任务。
