# N1.7 训练排队、严格续跑与预检清理

B1K-2026 使用共用 `/api/training`、训练四步表单及 `workbench/jobs/training_queue.py`；原生适配器负责 N1.7 完整状态和产物校验。历史 2025 入口保留兼容，不另开 HTTP 服务或私人调度器。

## 提交与排队

先查询当前 benchmark/device 的 `options`、`jobs` 和服务资源。以 `options.queue_capabilities` 为准，使用相同请求 `preview → start`，显式传规范身份、备注和 Agent 计划绑定。

- `enqueue:true`：预览核对 GPU 真实容量，但允许当前显存繁忙。启动时才重新检查剩余显存、冻结源码、数据清单和验收凭证。
- `depends_on:[run_id]`：仅接受已登记的同 Benchmark 训练。依赖暂停时等待；依赖失败、取消或丢失时不启动后续训练。
- 同设备队列共享 FIFO 记录和 `.gpu_queue.lock`。GPU 不重叠的作业可独立启动；不得抢占现有 worker。推理共存依实际剩余容量判断。
- 正式 trainNNN 默认等待前一个正式训练完成；显式 `depends_on` 则按该已登记正式参考训练判断，不强制等待无关的上一序号。尚未验收的正式请求仅可入队等待该训练号自己、配方完全一致的自动预检，不接受别的训练号的凭证。已清理的预检依赖仍须通过完整归档凭证校验，不因临时目录消失而跳过验收。

持久记录位于设备训练根的 `queues/<run>/`：`config.json`、`status.json`、`process.json` 和 `supervisor.log`。监督进程脱离 HTTP 生命周期；生命周期文件锁防止重复启动。HTTP 重载不终止它。监督进程自身退出后，可通过同一 `resume` 的预览/提交重启原队列；等待记录保留原 FIFO 时间，取消后重新入队则重新排位。

`POST /api/training/cancel` 只取消未启动的等待项，保留记录/断点，不向训练 worker 发信号。运行中的训练通过 `stop` 安全保存暂停，不用 cancel 杀进程。

## 严格续跑

先从 `detail.job.resume` 核对可用性，以 `preview:true` 调用 `/api/training/resume`，再提交同一请求去掉 preview。`enqueue:true` 可等待资源后继续。GUI 使用同一个「续跑训练」窗口和「加入队列」控件。

保留原 run、初始化谱系、科学参数、有效 Batch 和原累计预算；加载完整模型、optimizer、scheduler、适用的 scaler、各 rank RNG 及采样游标。worker 沿用原冻结快照，不因管理界面更新而替换执行源码。完成 6000 步后自动扩展预算不属于本次严格续跑功能。

故障发生在完整保存点之后时，界面必须明确说明将舍弃的未保存更新数。用户确认确切 checkpoint、源码和原因后，先归档旧指标，再回到最后完整保存点；不能把没有保存的更新伪称为可恢复。没有完整断点的初始化故障仍走既有显式工程重试，不冒充严格恢复。

## Observation Stride 与追加训练

新训练请求可选 `observation_stride:1|2|4|8`（默认1）及 `sampling_phase:0`。只减少训练观测锚点，仍由原生机制打乱/拆分/分片，action delta保持0..15；固定验证协议不受影响。非默认采样身份纳入cursor校验，stride1历史状态兼容。训练输出新增 `sampling_summary.json`，详情分别展示原始帧、有效锚点、已消费决策、采样等效Epoch与实际Shard遍历；未记录的历史数值保留空值。

完成的正式训练通过原 `/api/training/resume` 显式传 `mode:"additional"`，区别于严格恢复。先 `preview:true`，核对后同请求去掉preview：`run`为父训练，`expected_checkpoint`为完成时确切断点，`additional_steps`为正整数，`learning_rate`、`scheduler`、`warmup_ratio`都需明确填写。调度器支持constant/constant_with_warmup/cosine，constant要求warmup0。保留模型、Adam、RNG及采样进度，仅在父断点边界启动新的阶段调度；阶段中断后的严格恢复加载阶段自身状态。

追加结果保存在父训练 `continuations/append001/`，工作台ID追加 `__append001`，训练run ID和累计step不变。父配方/结果不覆盖，父checkpoint与状态摘要纳入谱系校验和依赖保护。本次实现一个父训练的一次追加阶段；已有阶段从其记录严格恢复，不重复创建。追加阶段暂不支持排队，要求父配方GPU可立即使用。Train001仅预留6000+9000→15000，LR/scheduler未决定；当前用户要求所有GPU预检和训练暂停，不得因接口就绪自动启动。

## 自动预检和清理

排队预检显式传 `preflight_only:true`、`auto_resume_preflight:true`、`pause_after_steps:50`、`stop_after_steps:100`，而 scheduler 保留正式 6000 步预算。监督进程使用相同严格恢复入口完成 50→100；人工暂停请求不会被自动撤销。

正式训练默认 `cleanup_preflight:true`。确认正式 worker 至少完成一次更新后，仅清理其 `accept_preflight` 指向的、已完成且进程退出的专属预检。先调用原受保护删除预览，再携输出身份和摘要确认永久删除；保存验收 receipt、轻量证据 ZIP 和 `preflight_cleanup.json`。临时模型/optimizer 张量释放的是磁盘空间；预检进程退出后才释放显存。

失败、暂停、仍被引用或尚需续跑的预检不自动误删；清理被保护条件拒绝时记录 `cleanup_pending` 并重试。清理不是 GET 查询的副作用，也不扫描删除正式 checkpoint。已归档凭证仍核对配方、数据、上游和实际训练执行源码，不能用旧 receipt 隐藏训练代码变化。

## 固定学习率对照与自动归档

V0_0 的批准配方支持 LR1e-5 的 `constant_with_warmup`，6000步预算、5% warmup（300步）；既有 cosine 保持不变。调度器属于配置指纹，严格恢复不允许改换调度器。train004 已通过真实四 rank 50→100 严格续跑，正式首次更新后工作台自动永久清理其预检张量；具体凭证见实验 `workflow/train004-submission-receipt.json`。这是执行链路验收，不代表闭环能力合格。

共用 `memory-vla-training-archive.timer` 每5分钟收集原生正式训练终态及本机已结束的原生评估。N1.7 目录映射在 `benchmarks/b1k2026/training/archive.py`，仍使用共用采集器、SHA-256清单、报告和校验入口；不另起服务。报告位于 `reports/training/runs/a100/<run>/baseline/training_report.md`，模型、optimizer张量及视频不复制。原视频路径保留在评估记录。

新 worker 记录每优化步全 rank 的分组 masked flow velocity MSE、实际使用/下一步 LR、全局梯度范数、各可训练模块的参数变化抽样、采样游标、速度与显存；每1000步输出窗口均值、CSV和SVG。参数变化抽样不等于逐参数全量差分，采样游标不等于唯一episode覆盖率。原生 Trainer 的 `loss.jsonl` 日志区间 Loss 单独汇总，不能与分组MSE混算；历史未采集的分组指标不回填。

正在追加的评估不当作终态归档。固定离线验证、物理动作误差、抖动和关键阶段仅在实际执行并记录后报告；自动归档不代替执行这些评估。

## 验收与上线边界

## Epoch 与固定验证

训练详情默认展示训练步数、真实 Epoch、训练 Loss、验证 Loss，以及分开的训练/验证曲线。验证 Loss 绑定 checkpoint 的训练步数；尚无结果时显示未验证。学习率、梯度、分部件损失、动作误差、验证操作及统计细节默认折叠。

详情API保留每一步的标量、分组Flow Loss及紧凑游标，不传每步重复的各rank参数名/调试张量统计；真实Epoch仍先用完整全rank游标计算。完整原始metrics.jsonl保持不变，可从原证据ZIP下载。共用前端对尚未完成的相同详情请求复用在途请求，9秒刷新缓存从响应完成时计算，避免慢响应期间重复堆积。

N1.7 单训练集的原生调度先打乱全部分片，再循环下一遍。仅当全部 rank 的已消费游标越过同一轮全部分片时，才计一个完整数据 Epoch。分片数和有效样本数读取真实初始化日志，不以累计样本/原始帧数、Trainer预算比例或100000分片调度轮数冒充数据 Epoch；预取不计入。train004为567分片、580495个有效动作窗口起点，6000步后仍是第1轮、已完成0轮。日志不足以核对历史遍历时显示未记录。Epoch训练均值只汇总本轮原生训练Loss记录；跨轮区间不混入均值，未完成轮明确标记，完整Epoch曲线不纳入未完成轮。

已发布完整 checkpoint 可在「Epoch 明细与验证管理」选择验证 GPU，检查配置后启动固定验证。接口为同一 `/api/training/validation-preview|validation-start|validation-stop`，带 `benchmark=b1k2026`、`device=a100`、`run`；预览/启动带精确 `checkpoint` 和 `gpu`，启动回传预览的 `expected_checkpoint_sha256`，停止带 `job_id`。共用 BenchmarkManager/benchmark_worker 执行持久作业，不另开HTTP或推理端口。训练详情返回 `validation_jobs`、真实结果及验证日志。

协议 `n17-heldout-five-anchors-v1`：原20条预留Episode各均匀取5个有效位置，固定seed42及按episode/frame派生的噪声/时间步，关闭训练增强和dropout，使用checkpoint中保存的训练统计量。输出mask加权Flow Matching MSE、完整积分后的归一化动作MAE/MSE及原生反归一化预测对原始物理标签的分机构误差；不同物理单位不跨机构求总平均。记录样本、噪声/时间、数据、统计量及checkpoint摘要，供跨权重核对。短轨迹去重后实际样本数可能不足100，始终报告实际数。

验证预览通过已登记的 N1.7 Python 校验 Arrow 数据；实际 worker 继承与训练相同的本地模型缓存环境。动作生成只传观测，不传动作标签或 mask，避免 N1.7 将标签误作 RTC 的上一动作片段；标签仅用于独立误差计算，RTC 保持关闭。

结果保存在共用作业目录及所属训练 `validation/<job_id>.json`，无模型/optimizer副本。保护正在验证的权重，终态报告变化触发原归档timer更新报告与证据；已有运行中的训练worker、科学配置及其数据流保持原值。验证能力不等于闭环能力，成功率/Q另行评估。

- `tests/test_n17_training_queue.py`：隔离状态/配方校验、排队、恢复、失败尾部归档、受保护清理；CPU 子进程实际等待、去重、取消，不启动模型。
- `python3 tests/n17_training_browser.py`：系统 Firefox 加载共用页面，所有 API 写请求被隔离夹具拦截；覆盖身份、50/100、待验收正式队列、续跑和取消恢复。
- `PYTHONPATH=.:evaluation/scripts:train python3 tests/workbench_shared_browser.py`：三 Benchmark 切换、草稿/确认隔离及五种屏宽。

上述测试不等于新队列的真实 GPU 验收。当前 8765 的远端管理类与同步 manifest 在进程启动时载入；只刷新页面不足以发布后端功能。按现行架构规则，活动快照训练期间不得重启 8765。应等待训练结束，或取得用户对仅 HTTP 控制进程重载的明确授权，再按现有同步入口发布、只读核对既有 worker，并使用获批训练执行真实队列验收；不得绕开入口自建排队任务。
