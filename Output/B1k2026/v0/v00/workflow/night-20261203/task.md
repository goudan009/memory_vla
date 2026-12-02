# 2026-12-03 夜间试运行 · v058

唯一执行计划：[plan-v058.json](../plan-v058.json)。目标：完成原009 20k四阶段能力判别，推进三组已讨论的低LR续训，并验证云端/本地闭环。到期 08:00 UTC+08 后不提交新任务，已运行作业不强停。

## 本地 Agent 首次接入（先完成独立的高优先级评估，不因其他节点受阻而停摆）

1. 读取 AGENTS.md、实验操作 Skill、docs/workbench/night-operations.md 与 v058；共同 Git 锁内核对并同步 main。旧版 UI 同步白名单不会自动接受此次升级。活动任务冻结源、现有服务及进程不变。
2. CPU 回归：`python3 -m unittest discover -s tests -p 'test_workbench_git_sync.py'`、`python3 -m unittest discover -s tests -p 'test_training_archive.py'`、`python3 -m unittest discover -s tests -p 'test_night_coordinator.py'`。确认 8765 及作业正常、Git 同步/归档定时器实际启用；生成真实设备报告。
3. 查现有本地 Agent CLI 或已运行会话的真实唤醒方式。只使用已安装、已授权的 Agent；配置一个本地（不提交 Git）JSON 文件，含 argv 数组和 timeout_seconds（30–900），指定能够接收 stdin UTF-8 提示并执行一次有限巡检的现有入口。不得猜测命令、安装新Agent或扩大权限。
4. 先 dry-run：`python3 scripts/night_coordinator.py --plan Output/B1k2026/v0/v00/workflow/plan-v058.json --dry-run`。再用实际本地配置调用同一入口（`--agent-config <实际本地配置路径>`），做隔离无GPU回执测试；通过后复用已有夜间systemd巡检模式，每2–5分钟调用一次。若现有夜间timer尚负责其他计划，保留并核对任务归属，不重复启动。不得为接入而停止其他作业；无法自动唤醒则记录真实阻塞，由当前本地Agent执行已批准计划并复用已有值守机制。
5. 本地回执位于 outputs/shared/night-coordinator/night-20261203/receipts/。云端读 reports/training/night-20261203/status.json 和归档报告。任务进度写入实验 progress.md，状态与工件由实际证据确认。不要重复编写独立训练/评估脚本。
6. 优先用两张4090对原009 20k做四项认证阶段评估各10有效回合；同时推进009、006、008训练。旧30k仅保留已有评估及证据。6000Ada最多20分钟适配诊断；不可用则继续独立任务。NVMe2未通过跨盘兼容测试时不得把权重直接软链接发布。
7. 若错误续训回退、恒定LR修复、路径适配等受阻，仅阻塞关联训练；保留原权重及日志。前50个真实更新检查 lr_used，禁止再用错误的LR继续。今晚不清理历史权重，不测三环境，不增加编号，不改科学配方。遇到瞬时故障先查真实提交再有限重试。

## 晨间交付

以真实成功率和录像核查为主：四阶段原20k结果（成功/有效、无效及失败类型），三训练当前步数及真实LR、保存点SHA、剩余任务，6000Ada及存储适配证据，任何阻塞与下一步。不能因计划到期将未完成标为完成。云端巡检只分析并提供有证据的修复建议，不直接控制服务器GPU。
