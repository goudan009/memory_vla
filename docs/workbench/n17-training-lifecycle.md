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

新增追加训练直接复用原 `trainNNN/`、原工作台ID和累计step。新权重保存到同级 `stepNNNNNN/`，原 Loss/metrics/日志继续追加；当前 `job.json` 更新，旧配方原字节保存在 `job-before-stepNNNNNN.json`，提交历史记录于 `additional_events.jsonl`。完成后可再次追加；已有旧 `continuations/appendNNN/` 记录保持只读兼容及原执行恢复，禁止自动迁移或在旧父目录重复追加。追加阶段暂不支持排队，要求所选GPU可立即使用。历史Train001仅预留6000+9000→15000，LR/scheduler未决定；该记录不构成自动启动授权。

### 追加训练控件修复（工程）

用户确认修复阶段追加、选卡及checkpoint保存配置，仅做隔离测试，不启动真实训练。主线为「复现并补失败测试 → 后端完整状态与阶段谱系 → 共用界面 → CPU/浏览器验收」。界面和后端都依赖明确的字段契约；最终验收要求预检不创建输出、确认后请求不变、取消/切换不提交、旧作业及父结果保持原状。本维护不申请训练号或创建GPU作业。

- 已完成正式阶段训练可追加。仍核验父训练真实预检与held-out证据、完成断点及阶段绑定；追加计划冻结父`job.json`摘要，保留全部阶段执行源码。派发和严格恢复继续走`stage_worker.py`，不回落完整任务，不拿新的LR指纹冒充旧凭证。
- `gpus`支持同设备1/2/4卡；`microbatch`、`gradient_accumulation_steps`和`effective_batch`可显式设置，满足「卡数 × 每卡样本 × 累积 = 有效Batch」。默认原配置，检查/提交继续核对GPU占用和容量。追加表单复用新建训练的配置区域。
- 卡数变化时保留全部父Rank数据游标：缩卡交错合并，扩卡按样本位置拆分；阶段断点保存各原始数据流和待跳过位置，可严格恢复。模型RNG以新rank模父卡数映射原状态，计算顺序随卡数变化，不承诺位级一致；模型、Adam状态和累计优化步保留。上游Trainer的旧microbatch通过独立元数据视图更新，不改父断点。
- 保存策略二选一：`checkpoint_interval`为正整数，按累计步数整数倍保存；`checkpoint_steps`为不重复的累计整数步列表，必须在父步数之后且不超过新预算。允许空列表表示只保留终点；终点自动补入，安全暂停也始终完整保存。追加阶段不自动轮转删除这些权重，更多保存点会占用更多磁盘。未指定策略沿用原间隔。
- 保存策略由追加worker在每次更新结束时执行，覆盖父`TrainerState`的旧保存间隔；阶段严格恢复保留本阶段LR/scheduler、GPU映射和保存策略。父模型、Adam、各rank RNG与已消费采样位置仍按原完整状态路径载入。
- 用户明确：GPU训练预检仅用于大版本迭代或网络架构大改；追加预算、学习率、同卡数选卡与保存策略不重复跑GPU预检。界面按钮称为「检查配置并追加训练」，只做轻量配置、已有凭证和资源校验。父预检已受保护清理时，从原清理证据ZIP读取原始配方、各rank恢复、checkpoint身份和held-out报告，逐项匹配父正式记录冻结的摘要，不恢复张量、不新建预检。

验证入口：`tests/test_n17_additional_controls.py`、`tests/test_n17_continuation.py`、`tests/additional_training_adapters.cjs`、`tests/n17_training_browser.py`及共用`tests/workbench_shared_browser.py`。隔离CPU/浏览器检查不等于新增真实GPU执行凭证。部署须通过原工作台代码同步；有活动冻结训练时不擅自重启8765，不修改旧源码快照。

2026-12-01已通过原工作台同步发布；Train008在线`preview:true`接受6000→12000、LR1e-5、constant/warmup0、GPU0及累计8000/10000/12000保存点，并复用已清理预检的原始证据ZIP。只检查配置，未提交追加训练、未创建追加作业；前端覆盖选卡/保存策略、确认取消、Benchmark切换及320–1440宽度。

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

上述测试不等于新队列的真实 GPU 验收。8765本机管理类在进程启动时载入，但B1K-2026远端RPC每次从live目录重新导入管理实现；本次仅修改既有远端模块，可通过原`/api/training/sync`发布，无需重启8765。前端静态资源强制刷新后生效；既有worker的冻结快照不替换。若后续改动确需HTTP进程重载，活动冻结训练期间仍须先获明确授权，不绕开原入口。

## 固定参考

运行选项、队列、预览以[工作台](agent.md)为准。旧训练编号规则和完整归档命令见[历史证据](../archive/README.md)；不重复已有合格预检，不把工程回合纳入正式结果。

<a id="training-archive"></a>

## 训练归档

归档保留工作台运行证据，不启动、停止或修改训练与评估。GPU 作业仍由原工作台控制。

### 运行与核验

4090 上的用户定时器 `memory-vla-training-archive.timer` 每五分钟扫描。新证据写到本地 `outputs/shared/training_archive/evidence/`，扫描状态写在 `outputs/shared/training_archive/state.json`。旧单元里即使仍有 `--publish`，当前 CLI 也只做本地归档，不暂存、提交或推送 Git。已发布的 [历史索引](../../reports/training/README.md) 和归档保留，不由定时器改写。

```sh
systemctl --user status memory-vla-training-archive.timer
journalctl --user -u memory-vla-training-archive.service -n 30 --no-pager
python3 scripts/training_archive.py --verify-only
```

需要授权后手动补录时，用 `python3 scripts/training_archive.py --once --devices a100 --backfill <run>`，仍只写本地。重复扫描按实际作业和终态去重；单设备离线不会阻断另一设备，恢复连接后可补收终态。删除作业或回收输出前，先核对原始证据及归档。

### 归档哪些证据

- 运行配置、数据划分、checkpoint 元数据、恢复事件及冻结源码身份。
- 原始逐步指标 JSONL、日志尾部；完整日志保留在原设备，归档注明截取边界。
- 已完成或中断的闭环结果及实际有效回合。缺失身份或指标保留未知，不从训练 loss 推断闭环成功。
- 每次归档的 `MANIFEST.json` 记录来源、字节数和 SHA-256；原指标可按分块重组，历史源码从已有归档兼容入口校验。

### Git 提交范围

只提交审阅过的方案、终态摘要和必要最小证据，注明 job/run/checkpoint、有效分母、源码与数据身份及原始证据位置。生成日志、运行目录、源码镜像和复刻备份留在本地或实验存储，不作为源码提交；这不影响原始保存、读取和验证。

已验收的 Exp13 原始导出固定在 `Output/test_01/experiment_13/diagnostics/step016000/`，其它步数的新导出不沿用该历史 Git 例外。[旧实现与原始验收记录](https://github.com/goudan009/memory_vla/blob/a07a55756be1c71d4034b8b09d62bb8bfec635e9/docs/workbench/training_archive.md) 保留备查。边界由 [Git 跟踪回归](../../tests/test_gitignore_policy.py) 和 [本地归档回归](../../tests/test_training_archive.py) 校验。
