# v058 02:42(+08:00)有限巡检

02:42(+08:00)有限巡检：008实跑6610/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效6（六次stage_timeout），关门7e25517e0311成功2/有效7（五次stage_timeout），均无效0、分别余4/3且仍running，未人工视频复核。8033四会话配额仍被两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:46:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0242.md及.json。

原20k开门/关门checkpoint SHA256 2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8；008父6k SHA256 7c7fc07a1db6c09bd329b3dfab44a9aa2c4c981e572dbc266377b293e79095c9。阶段成功率为实测中间计数，Wilson 95%区间：开门0/6 0.0%–39.0%，关门2/7 8.2%–64.1%；尚非最终结果，不与完整任务成功率混算。

唯一执行者Codex /root；main a60c70c，required_source_revision为ancestor。沿用主题rg-v00-stage、抓袋方案rg-v00-stage-bag；输出与真实PID见JSON。services本地02:42:06、远端last_seen 2026-12-03 02:42:07；远端checked_at 02:43:06与本地时钟约差一分钟，未据此假定来自未来的遥测。自动归档设备快照observed_at=2026-12-02T18:41:07.270859+00:00，status=ok；未手造设备报告。

blocked节点及已完成抓袋/旧30k结果沿用，不重新修复或派发。GPU提交/工程修复为0。回执以同目录临时文件原子替换；共同Git锁内只提交本轮精确执行记录路径，其他会话代码保持原状；退出后由既有timer继续。
