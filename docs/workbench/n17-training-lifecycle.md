# N1.7 训练排队、严格续跑与预检清理

B1K-2026 使用共用 `/api/training`、训练四步表单及 `workbench/jobs/training_queue.py`；原生适配器负责 N1.7 完整状态和产物校验。历史 2025 入口保留兼容，不另开 HTTP 服务或私人调度器。

## 提交与排队

先查询当前 benchmark/device 的 `options`、`jobs` 和服务资源。以 `options.queue_capabilities` 为准，使用相同请求 `preview → start`，显式传规范身份、备注和 Agent 计划绑定。

- `enqueue:true`：预览核对 GPU 真实容量，但允许当前显存繁忙。启动时才重新检查剩余显存、冻结源码、数据清单和验收凭证。
- `depends_on:[run_id]`：仅接受已登记的同 Benchmark 训练。依赖暂停时等待；依赖失败、取消或丢失时不启动后续训练。
- 同设备队列共享 FIFO 记录和 `.gpu_queue.lock`。GPU 不重叠的作业可独立启动；不得抢占现有 worker。推理共存依实际剩余容量判断。
- 正式 trainNNN 默认等待前一个正式训练完成。尚未验收的正式请求仅可入队等待该训练号自己、配方完全一致的自动预检，不接受别的训练号的凭证。

持久记录位于设备训练根的 `queues/<run>/`：`config.json`、`status.json`、`process.json` 和 `supervisor.log`。监督进程脱离 HTTP 生命周期；生命周期文件锁防止重复启动。HTTP 重载不终止它。监督进程自身退出后，可通过同一 `resume` 的预览/提交重启原队列；等待记录保留原 FIFO 时间，取消后重新入队则重新排位。

`POST /api/training/cancel` 只取消未启动的等待项，保留记录/断点，不向训练 worker 发信号。运行中的训练通过 `stop` 安全保存暂停，不用 cancel 杀进程。

## 严格续跑

先从 `detail.job.resume` 核对可用性，以 `preview:true` 调用 `/api/training/resume`，再提交同一请求去掉 preview。`enqueue:true` 可等待资源后继续。GUI 使用同一个「续跑训练」窗口和「加入队列」控件。

保留原 run、初始化谱系、科学参数、有效 Batch 和原累计预算；加载完整模型、optimizer、scheduler、适用的 scaler、各 rank RNG 及采样游标。worker 沿用原冻结快照，不因管理界面更新而替换执行源码。完成 6000 步后自动扩展预算不属于本次严格续跑功能。

故障发生在完整保存点之后时，界面必须明确说明将舍弃的未保存更新数。用户确认确切 checkpoint、源码和原因后，先归档旧指标，再回到最后完整保存点；不能把没有保存的更新伪称为可恢复。没有完整断点的初始化故障仍走既有显式工程重试，不冒充严格恢复。

## 自动预检和清理

排队预检显式传 `preflight_only:true`、`auto_resume_preflight:true`、`pause_after_steps:50`、`stop_after_steps:100`，而 scheduler 保留正式 6000 步预算。监督进程使用相同严格恢复入口完成 50→100；人工暂停请求不会被自动撤销。

正式训练默认 `cleanup_preflight:true`。确认正式 worker 至少完成一次更新后，仅清理其 `accept_preflight` 指向的、已完成且进程退出的专属预检。先调用原受保护删除预览，再携输出身份和摘要确认永久删除；保存验收 receipt、轻量证据 ZIP 和 `preflight_cleanup.json`。临时模型/optimizer 张量释放的是磁盘空间；预检进程退出后才释放显存。

失败、暂停、仍被引用或尚需续跑的预检不自动误删；清理被保护条件拒绝时记录 `cleanup_pending` 并重试。清理不是 GET 查询的副作用，也不扫描删除正式 checkpoint。已归档凭证仍核对配方、数据、上游和实际训练执行源码，不能用旧 receipt 隐藏训练代码变化。

## 验收与上线边界

- `tests/test_n17_training_queue.py`：隔离状态/配方校验、排队、恢复、失败尾部归档、受保护清理；CPU 子进程实际等待、去重、取消，不启动模型。
- `python3 tests/n17_training_browser.py`：系统 Firefox 加载共用页面，所有 API 写请求被隔离夹具拦截；覆盖身份、50/100、待验收正式队列、续跑和取消恢复。
- `PYTHONPATH=.:evaluation/scripts:train python3 tests/workbench_shared_browser.py`：三 Benchmark 切换、草稿/确认隔离及五种屏宽。

上述测试不等于新队列的真实 GPU 验收。当前 8765 的远端管理类与同步 manifest 在进程启动时载入；只刷新页面不足以发布后端功能。按现行架构规则，活动快照训练期间不得重启 8765。应等待训练结束，或取得用户对仅 HTTP 控制进程重载的明确授权，再按现有同步入口发布、只读核对既有 worker，并使用获批训练执行真实队列验收；不得绕开入口自建排队任务。
