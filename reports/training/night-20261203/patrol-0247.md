# v058 02:47(+08:00)有限巡检

02:47(+08:00)有限巡检：008实跑6703/12000，PID2887761、worker_alive=true，实际lr_used1e-5、Batch1×8×8=64，6001–6050共50条lr_used均1e-5；9k/12k未发布。原20k开门ce825e6e0099成功0/有效6（六次stage_timeout），关门7e25517e0311成功2/有效8（六次stage_timeout），均无效0、分别余4/2且仍running，未人工视频复核。8033四会话配额仍被两个双环境作业预留，开机waiting，retry_at=2026-12-03T02:51:00+08:00。本轮GPU提交/工程修复0；006 paused12000、009错误append paused33766、007 complete12000且worker均退出。既有blocked保持；008未完整12k不解锁评估。证据：reports/training/night-20261203/patrol-0247.md及.json。

本地唯一执行者Codex /root，main afa4768；计划SHA256 6ba01e01e54069087132e5d0a53a3922f3b669d5a89a0d5b381b178b55197578，required_source_revision已核对为HEAD祖先。类别科研，沿用rg-v00-stage主题及rg-v00-stage-bag方案。父协调器本轮invocation=sending并持有patrol.lock；本轮没有启动第二执行者。

| 节点 | 状态 | 真实作业与证据 |
| --- | --- | --- |
| eval20-open | running | ce825e6e0099 / PID3709502 / 4090 GPU0 / eval004；0/6有效、无效0、剩余4；6条stage_records均858步超时。 |
| train008-continue | running | b1k2026__v0__v00__train008 / PID2887761 / A100 GPU0；6703/12000，lr_used=0.00001，grad_norm=0.3219583332538605，25.37374598979513 samples/s。 |
| eval20-close | running | 7e25517e0311 / PID3709688 / 4090 GPU1 / eval005；2/8有效、无效0、剩余2；seed46/43分别432/239步成功，其余六条480步超时。 |
| eval20-switch | waiting | 172.28.62.17:8033 ready / PID2661336 / A100 GPU3，connection-v1最大4会话被两双环境作业预留；至少释放2会话并通过门禁后才可preview/start。 |

两项评估输出分别为`Output/B1k2026/v0/v00/train009/step020000/eval/task040/eval004`与`eval005`，锁定SHA256 `2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8`均匹配；逐回合视频相对路径、seed、物理判据见同名JSON的evaluations[].records。阶段计数不冒充完整任务成功率；结果尚未人工视频复核。

008配置仍为constant、warmup0、optimizer/RNG/cursor retain、9k/12k保存；父6k complete=true，SHA256 `7c7fc07a1db6c09bd329b3dfab44a9aa2c4c981e572dbc266377b293e79095c9`；checkpoint列表仅6k/4k。冻结源码沿用`/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/068b2d31b915a1692564e65e5c074fd8424f11ca7d003359ec07580ef47ccda9`，未部署或修改。

services读取成功；local checked_at02:47:06，remote last_seen2026-12-03 02:47:07（checked_at02:48:06存在已知时钟偏差），Ada last_seen02:47:06。4090 GPU0/1分别29044/34029 MiB，A100 GPU0/1/2/3分别36299/32/32/13519 MiB。未达到资源利用目标的设备受既有blocked、策略会话容量或当前合法配方限制；不为占用率改科学参数、另派任务。006/009/Ada/Git/NVMe2局部阻塞沿用，不重复修复；已有抓袋及旧30k完成作业仅对账，不重跑。

四个已处理节点原子更新回执，night state/morning_report及progress同步。仅提交本轮精确记录和已有归档器生成的真实设备快照，保留其他会话未提交代码；共同Git锁内commit/fetch后，无分叉正常push，有分叉且规定预检不可用则局部blocked。本轮退出后由现有timer接续。
