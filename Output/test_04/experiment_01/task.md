# B1K-2026 / V0_0 / Task40 训练链路工程验收

> 用户于 2026-11-28 确认：V0_0属于V0；仅训练任务40；授权查重分配实验编号。沿用已提交审阅的4步工程方案，其余配置不变，Task0不进入本次训练或闭环。正式训练预算为0。

> 用户于2026-11-28后续授权：全面转向N1.7；同步至A100并通过8765工作台跑通Task40训练流程。正式训练6000步、每2000步保存；有效Batch目标128由Agent按实时A100资源选定，torchcodec；新run沿用V0_0，不覆盖四步run001。此授权取代上文仅针对run001的“正式训练预算为0”，历史记录不改写。

## 后续正式基线训练（2026-11-28授权，计划v002）

- 身份：B1K-2026 / V0 / V0_0，test04 / exp01；经当前本机和A100工作台作业查重，候选新run为`v0_0__test04__exp01__run002`。须在工作台preview再核唯一性；不得续跑或覆盖run001。
- 仅 Task40 `make_microwave_popcorn`，通用官方GR00T-N1.7-3B重新初始化。训练180条、隔离验证20条沿用既有已审核切分；训练只用训练统计，无技能监督。
- 官方核心配置：冻结LLM/vision，训练projector/diffusion，无LoRA；AdamW LR1e-4，WD1e-5，cosine，warmup0.05，clip1.0，BF16/TF32，state dropout0.2，seed42，R1Pro相对动作及原horizon。
- 6000 optimizer steps；每2000步保存完整模型、optimizer、scheduler、各rank RNG及数据游标；严格同run暂停/恢复验收。torchcodec，decode_only_used_frames=true。完整参数见`docs/v1_2/task40-6000-proposal.json`。
- A100候选4 ranks、目标有效Batch128；microbatch/accumulation按实际显存和训练实现实测锁定。保留GPU3当前LeRobot作业及V2.1暂停作业，只有多卡共存安全且吞吐可接受才提交。
- 当前启动先决条件：Workbench登记的A100资源recipe、A100上精确N1.7权重/固定源码/Task40切分、兼容训练环境、2026正式多卡训练与各rank完整恢复入口，以及同配置preview通过。缺少资源recipe时遵守统一资源管理，不绕过工作台传输/下载。
- 终止与验收：6000实际optimizer updates、step2000/4000/6000完整checkpoint可校验；loss/梯度/参数更新有限；真实多rank保存恢复通过；从8765记录job ID和备注。用户未授权新增仿真回合预算，不自动增加评估。

进度与阶段计划：`workflow/plan-v002.json`、`progress.md`。

## 用户后续修订（2026-11-29，计划v003）

接续工程计划见`workflow/plan-v004.json`：使用固定上游支持的四rank DDP（显式`use_ddp=true`，区别于官方示例默认ZeRO2），不改变冻结范围、优化器或有效Batch；workers0保证各rank游标可严格恢复，官方示例workers8尚未认证。短测保持6000步scheduler和2000步定期保存，在step2暂停、恢复至step4提前结束；工程短测不计正式次数。旧run001归档后仍保留其历史ID，正式#1使用查重后的run002。

- 资源策略先查4090/A100/A6000的已登记资源；如果另一台已有与锁定revision/manifest和摘要完全匹配的副本，不重复联网下载，优先从Workbench走可审计的受控传输并在目标机逐文件校验。
- 正式训练入口改为同一B1K-2026 Workbench链路的4×A100 torchrun；显式暴露四卡、每卡microbatch、accumulation/global batch口径、effective batch、workers、冻结、optimizer/LR/WD/scheduler/warmup/clip、BF16/TF32、梯度检查点、torchcodec/used-frame、shard采样、max/save steps、总步数及完整恢复等配置。科学值仍按上文已锁定方案；不改变官方算法。
- 既有run001及一回合结果是工程测试，不计入正式训练次数；正式训练成功验收后记为**正式训练#1**。用户要求清理先前测试；必须先用Workbench新增的精确预览/确认保护入口列出目标与依赖，再仅清理本V0_0 Task40工程训练及其关联工程评估。清理前保留审计回执；V2.1和其他Benchmark不动。正式run身份在清理后的duplicate-check中确定，不能预先复用占用ID。
- 新计划：`workflow/plan-v003.json`。计划v002及run001历史配置/结果仅作原始证据，不覆盖改写。

## 身份

benchmark=b1k2026；系列V0；具体版本V0_0（API V_0_0）；test04 / exp01 / run001；run_id=v0_0__test04__exp01__run001。
查重：当前主仓库仅有test01/02，其他历史V3 checkout占用test03；本次使用未占用的test04，独立记录2026。训练与评估产物分别在training/b1k2026及evaluation/b1k2026/V_0_0中。

## 固定配方

- 通用底座 /nvme3/models/GR00T-N1.7-3B，摘要6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d；全部模型权重从底座继承，不新增/重置网络，不用radio专用权重，不加入技能监督。
- 固定上游ace36d935b376fbf25cd56371e23877b95407c40，单GPU官方无记忆R1Pro，BF16、AdamW、原生cosine、clip1.0。
- 仅B1K-2026 Task40 make_microwave_popcorn，训练episodes8000..8179（180），验证8180..8199（20）；物理过滤聚合Parquet，保留原视频span，重新计算各split统计，训练只读train统计。验证集仅隔离和检查，本次不承诺离线验证指标。
- task_description完整任务语言；状态61→25，物理动作23，有效horizon16，padded40；relative动作沿用官方R1Pro。
- tune_llm=false，tune_visual=false，tune_projector=true，tune_diffusion_model=true；LR1e-4，WD1e-5，warmup0.05，dropout0.2，seed42；无LoRA。
- world_size1 × microbatch1 × accumulation1 = effective_batch1；workers0，gradient_checkpointing=false；shard_size4，episode_sampling_rate0.1，num_shards_per_epoch100。
- 累计4 optimizer steps，save_steps2；step2保存并安全暂停、退出释放资源，同run恢复到step4；保存模型、optimizer、scheduler、RNG、cursor和hash。
- 4090本机GPU1，UUID GPU-5c0dd939-b099-8f50-60a4-48f1bab85bb0；提交/恢复前查当前容量，至少30000MiB空闲，不抢占其他作业。

## 闭环与终止

最终step4 checkpoint只跑Task40 public-test index0一回合，从官方初态开始，官方post2/IsaacSim5.1、WebSocket、temporal ensemble、RTCoff、单环境单服务；固定任务语言、控制器及原生超时/成功/Q-score。保留原生JSON、视频、日志、源码/权重身份。工程执行完成与任务成功分别报告；4步不用于学习效果结论。

NaN、无梯度/参数更新、缺少训练状态或OOM时停止问题作业并留证；同配置工程修复记录revision/attempt，保留run身份，不改科学配方。

## 验收

真实有限loss、预期可训练参数进入optimizer、有非零梯度和权重更新；step2完整存档且进程释放；工作台同run恢复后optimizer/cursor和累计step前进至4；确切step4权重重载并输出Task40原生JSON/可播放MP4。已有实验、权重、结果、其他Benchmark及正在运行作业保留。不开发V2.2，不新建前端。

执行计划：workflow/plan-v001.json。实际请求：configs/training.json、configs/dataset-preview.json。进展：progress.md。所有新训练/评估均填写V0_0简短备注。

2026-11-29接续计划v005：四rank工程作业已真实更新并完成step2保存/退出，正从原完整checkpoint严格恢复。另一会话的git add正在读取run001权重，证据归档和工程分类先完成；文件回收等其退出后经Workbench保护入口执行，与正式训练并行。保留历史run001编号，正式完成计数仍为0，正式#1候选run002；配方、数据、底座、预算不变。

## 用户确认的两卡提速重启（2026-11-29，计划v006）

- 原正式`v0_0__test04__exp01__run002`经8765安全暂停于optimizer step1858；完整四rank训练状态保留，不能在同run改成两卡严格恢复。用户确认保留该checkpoint，另从通用N1.7底座新开两卡run；旧run不删除、不覆盖。
- 两卡预检候选`v0_0__test04__exp01__run003__preflight001`，GPU0/1；Batch由Agent选择为`2×microbatch8×accumulation4=64`，workers0保证rank本地cursor严格恢复；先实测显存和吞吐。使用fused AdamW实现（保持AdamW更新规则），gradient checkpointing先保留以控制显存。
- 工程预检最多100步，step50安全暂停、退出并严格同run恢复至100。正式6000步、每2000步保存只在性能门槛通过后提交；正式身份另做工作台查重，不复用run002。
- 速度门槛、失败停机条件、工作台适配和验收证据见`workflow/plan-v006.json`。预检不通过就不重启正式训练；根据可观测profile定位再做单变量预检。无新增仿真预算。

## 两卡提速实测及正式方案（计划v007）

- 两卡工作台工程预检`v0_0__test04__exp01__run003__preflight001`经8765完成100 optimizer steps，在step50保存完整checkpoint并由同一两rank恢复至100；worker已退出，预检不计正式训练次数。
- 测量步11–100：step中位1.2955秒、均值3.3532秒（包含偶发分片载入长停顿）、Batch64聚合吞吐19.08 decisions/s；>20秒3/90步（3.33%）；峰值40.45GiB/GPU。达到v006门槛（median≤6s、≥12 decisions/s、长步≤5%、峰值≤70GiB、严格恢复通过）。
- 根因证据：run002四rank中217/1847步超过20秒，四rank在同一步同步变慢；GPU3由其他PI05/LeRobot进程100%利用、约19GiB占用。两卡GPU0/1避开该争用后常态step约1.3秒。剩余少数约50秒长步的数据等待来自上游按需读取/解码新视频分片；此次占比3.33%，保留torchcodec、used-frame decoding及workers0的精确恢复语义，不为提速改数据或科学设置。
- 正式run候选`v0_0__test04__exp01__run003`，从通用N1.7底座独立初始化，Task40、两卡Batch64、6000步、每2000步完整保存。显式supersedes暂停的run002，但不删除或改写run002的正式尝试历史；只有新run完整成功后正式训练计数为#1。详细值见`configs/a100-two-gpu-formal.json`与`workflow/plan-v007.json`。
