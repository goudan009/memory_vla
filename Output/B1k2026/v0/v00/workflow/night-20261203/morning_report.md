# v058 晨间交接（持续更新，尚未完成）

03:11(+08:00)有限巡检：008实跑7118/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，已记录0/计划10有效、无效0，输出train009/step020000/eval/task040/eval006；8033 ready/PID2661336/A100 GPU3仍有该评估依赖，保留。已完成开门0/10、抓袋0/10、关门3/10复用，阶段结果未人工视频复核。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k waiting，retry_at=2026-12-03T03:16:00+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0311.json及同名.md。

03:05(+08:00)有限巡检：008实跑7030/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开机4f069ed91379/PID3762784/4090 GPU1双环境仍running，已记录0/计划10、无效0，输出train009/step020000/eval/task040/eval006；8033 ready/PID2661336/A100 GPU3仍有该评估依赖，保留服务。已完成开门0/10、抓袋0/10、关门3/10及旧30k结果复用，均不重跑；阶段结果未人工视频复核。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked保持。eval008-12k waiting，retry_at=2026-12-03T03:11:00+08:00。本轮GPU提交/工程修复0；证据：reports/training/night-20261203/patrol-0305.json及同名.md。

02:59(+08:00)有限巡检：原20k关门7e25517e0311已complete，成功3/有效10、无效0（7次stage_timeout）；开门ce825e6e0099已complete，成功0/有效10、无效0（10次stage_timeout），均未人工视频复核。关门释放两会话后，沿原20k SHA与认证开机task040_b57d225aa65a请求，先落盘意图并通过8765 preview，核对2×5=10预算后仅start一次；真实job4f069ed91379/PID3762784/4090 GPU1双环境，输出train009/step020000/eval/task040/eval006，running，已记录0/计划10。本轮GPU提交1、工程修复0。008实跑6926/12000，PID2887761、worker_alive=true、实际lr_used1e-5、Batch1×8×8=64，前50步全1e-5，9k/12k未发布；eval008-12k waiting，retry_at=2026-12-03T03:05:00+08:00。006 paused12000、错误009append paused33766、007 complete12000且worker均退出；既有blocked不解锁。证据：reports/training/night-20261203/patrol-0259.json及同名.md。

02:51(+08:00)有限巡检：008实跑6784/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效8（八次stage_timeout），关门7e25517e0311成功3/有效9（六次stage_timeout），均无效0、分别余2/1且仍running，未人工视频复核。8033四会话配额仍由两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:55:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0251.md及.json。

02:47(+08:00)有限巡检：008实跑6703/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效6（六次stage_timeout），关门7e25517e0311成功2/有效8（六次stage_timeout），均无效0、分别余4/2且仍running，未人工视频复核。8033四会话配额仍被两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:51:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0247.md及.json。

02:42(+08:00)有限巡检：008实跑6610/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效6（六次stage_timeout），关门7e25517e0311成功2/有效7（五次stage_timeout），均无效0、分别余4/3且仍running，未人工视频复核。8033四会话配额仍被两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:46:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0242.md及.json。

02:37(+08:00)有限巡检：008实跑6520/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效4（四次stage_timeout），关门7e25517e0311成功2/有效6（四次stage_timeout），均无效0、分别余6/4且仍running，未人工视频复核。8033四会话配额仍被两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:41:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0237.md及.json。

02:30(+08:00)有限巡检：008实跑6409/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效4（四次stage_timeout），关门7e25517e0311成功1/有效4（三次stage_timeout），均无效0、各余6且仍running，未人工视频复核。8033四会话配额仍被两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:37:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0230.md及.json。

02:26(+08:00)有限巡检：008实跑6326/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch64，6001–6050首50步验收保持通过；9k/12k未发布。原20k开门ce825e6e0099成功0/有效2（两个stage_timeout），关门7e25517e0311成功1/有效4（三个stage_timeout），均无效0、分别余8/6且仍running；未人工视频复核。8033四会话配额仍由两双环境评估预留，开机waiting，retry_at=2026-12-03T02:30:00+08:00。本轮GPU提交/修复0，已完成与blocked沿用；006 paused12000、009错误append paused33766、007 complete12000且worker均退出已由jobs复核。证据见reports/training/night-20261203/patrol-0226.md及.json。

02:20(+08:00)有限巡检：008实跑6215/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch64，首50步验收保持通过；9k/12k未发布。原20k开门ce825e6e0099成功0/有效2（两个stage_timeout），关门7e25517e0311成功1/有效2（一个stage_timeout），均无效0、各余8且仍running；结果依据物理判据，未人工视频复核。两双环境仍占8033全部4会话配额，开机waiting，retry_at=2026-12-03T02:23:00+08:00。既有blocked及已完成结果沿用，无GPU提交/修复；证据见reports/training/night-20261203/patrol-0220.md。旧02:15记录保留作历史。

首次接管记录见startup_receipt.md；实时节点见reports/training/night-20261203/status.json与本目录state.json。当前尚非晨间终态，不将截止时间等同验收完成。

晨间须更新原20k四阶段的成功/有效/无效、失败类型及录像；三训练的实测步数、lr_used、完整保存点SHA；列明009安全回退、006 Batch不符、Git旧版本/Ada部署/NVMe2兼容阻塞及可执行下一步。08:00后不提交新作业，已运行作业正常完成，08:45前按真实证据归档回传。

02:15(+08:00)有限巡检：008真实6125/12000，PID2887761，Batch64，6001–6050共50条lr_used全部1e-5，首50步验收通过；训练仍running，9k/12k保存未发布。原20k开门ce825e6e0099仍running、有效0/10；关门7e25517e0311仍running、成功1/有效1、无效0、余9，不作最终成功率结论，未人工视频复核。两个作业占8033全部4会话配额，开机waiting，02:18+08:00重查资源后preview/start；本轮新增GPU操作0。

006已paused12000且worker_alive=false，完整checkpoint SHA256 202f0e9a7d9879bd5ea99edaeeb56edac0bb69064b73169c2379524f7170f8ed；实际Batch32，科研节点仍blocked，不触发eval006-12k。009、Ada与Git旧版预检阻塞沿用；007保持complete12000、不追加。复用抓袋0/10与旧30k归档，不重跑。具体接口、PID、计数和后续触发见reports/training/night-20261203/patrol-0215.md及本地receipts。
