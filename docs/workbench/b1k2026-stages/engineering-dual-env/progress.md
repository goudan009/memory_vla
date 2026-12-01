# 工程任务1进度

> 当前动作：核心接入与CPU回归通过，原工作台恢复同权重共享服务并准备真实GPU冒烟。
> 完成量：真实新GPU单元0；正式训练0步。
> Agent Session：当前Codex会话（未提供ID）。
> 机器：server-4090；main@42c3753。
> 配置：见workflow/plan-v001.json。身份及预算由用户任务锁定。

| 阶段 | 状态 | 证据 |
| --- | --- | --- |
| 身份、资源与接口核对 | 已完成 | main共享修改保留；登记eng026。旧8068在14:36后被其他会话释放，SSH确认PID/端口消失；经原推理preview恢复同权重服务到空闲A100 GPU2。不停止其他进程 |
| 阶段双环境与统一协议接入 | CPU通过 | 复用parallel父子执行、GPU锁、共享服务容量；2×5有效单元、seed42–51、同一认证场景；无效attempt保留及去重；stage_summary归档修复 |
| CPU、native与浏览器回归 | 部分通过 | 广pytest242 passed/7 skipped/15 subtests（68.51s）；后加双环境剩余续跑/显存门禁4项通过。sim Python unittest101项、6 skipped。官方wrapper/真实WS隔离3项通过（预期异常注入）；Node28项通过；阶段浏览器及shared browser通过。完整推理评估浏览器768px旧裁切失败，按任务边界暂缓 |
| 空闲4090真实双环境冒烟 | 已提交 · 0/4 | 原preview200/start202，job1fe7757ed01c、parent1819556/start345578938；env01/02父进程1819560/1819561。GPU1实测49140MiB、free35000≥24576MiB，外部teleop/2025进程保留。共享8068新PID645203/start1444677072、A100 GPU2，工程2×2、seed42/44与43/45；十回合2×5预览通过，未正式提交 |
| 验收与统一评估交接 | 待开始 | 10回合正式验收未执行，后续队列不发布 |

14:36 HTTP-only安全重载：原main PID1693074→1811784，KillMode=process；重载前确认2026所有训练终态，其他GPU进程保持。共享服务旧PID3433784/start1442557038已由其他会话释放，不将历史ready当作当前可用。14:40原工作台training sync成功，仅部署源码，不启动训练；新推理preview200核对train005/step006000、原任务prompt、temporal_ensemble/RTC off、connection-v1/max4及GPU2。

14:43查到其他会话train008__preflight002 starting，遵守活动训练保护，不再次重载HTTP。14:44本轮工程冒烟start202；当前尚未终态，不宣布真实恢复/reset/动作通过。GPU显存以原nvidia-smi每2秒采集到gpu-device.csv及gpu-processes.csv，区分本作业与其他进程。既有归档入口refresh-run train005完成、errors={}；旧两个阶段批次各10有效（每阶段5），不再误显示0，Q明确不适用；不回填历史未记录指标。
