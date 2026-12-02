# v058 02:30 有限巡检

02:30(+08:00)有限巡检：008实跑6409/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效4（四次stage_timeout），关门7e25517e0311成功1/有效4（三次stage_timeout），均无效0、各余6且仍running，未人工视频复核。8033四会话配额仍被两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:37:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0230.md及.json。

唯一执行者：本地Codex /root；main a8e31a0；计划SHA256 6ba01e01e54069087132e5d0a53a3922f3b669d5a89a0d5b381b178b55197578，匹配且未改动。

类别科研；沿用研究图谱revision54、主题rg-v00-stage、抓袋方案rg-v00-stage-bag；只读核对图谱。两个评估分别归属原20k/eval004和eval005；完整输出路径、逐回合seed、步数、视频引用和SHA见同名JSON。

原20k共享策略8033 ready/PID2661336/A100 GPU3，connection-v1最大4会话；两个双环境作业预留4会话。旧30k的8034 ready/PID2620795保留原归属，本轮不停止服务。services remote的checked_at比本机约快1分钟，同时保存其last_seen02:30:47。真实设备报告由既有归档生成，observed_at02:30:57(+08:00)，未手造报告。

006 Batch32、009回退门禁、Ada部署及旧Git预检阻塞保持；复用已完成抓袋与旧30k，不重跑。没有资源操作、部署、源码修复或GPU提交；其他会话未提交代码保留。下一轮核对全部running及8033余量，资源释放后按原请求preview/start推进开机；008完整12k且原20k优先项满足后才推进评估。有限巡检后退出，不等待GPU结束。
