# Task40 开门专项训练

> 验证目标：去除其他任务阶段的监督干扰后，独立通用 GR00T N1.7 基座能否学会精准开门。
> 状态：用户已冻结006、A100 GPU1、seed42；历史006受保护清理回执已核实。磁盘容量不足，尚无本任务 GPU 作业。

## 已锁定研究配置

- B1K-2026 / V0.0 / Task40，仅原标注开门阶段，完整任务原始语言，不改标签或动作。
- 从 train007 实际配置绑定的 registry 核对全部 200 条 `skill_1`，原语义均为 `open door`，稳定 ID 为 `task040_8f4e844fcf43`。registry canonical SHA：`ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0`。
- 独立通用基座 `/nvme3/models/GR00T-N1.7-3B-b1k2026`，SHA `6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d`；不从 train005 或 train007 微调权重初始化。
- 原 180/20 划分；stride1，action offsets 0..15，全部 16 个有效动作必须位于开门 occurrence 内，不跨边界或间隙。
- 单张A100 GPU1，UUID `GPU-a9b38e95-c9d0-2d81-d4cc-793682058936`，宿主机172.28.62.17；6000 optimizer steps，Effective Batch64，LR1e-4，cosine，warmup5%；保存2000/4000/6000，并保留必要严格恢复状态直到验收。
- 继承 train007 实际配置：冻结 LLM/视觉，训练 projector/diffusion；state dropout0.2，WD1e-5，fused AdamW，grad clip1，BF16/TF32，gradient checkpointing开启，torchcodec，workers0，shard_size1024，episode_sampling_rate0.1，num_shards_per_epoch100000。准确原请求及执行源码逐文件摘要见核对证据。
- train007实际为2×micro8×accum4=64。单卡草案为1×micro8×accum8=64，保留实际microbatch；单卡不启用DDP，必须通过最终同配方严格预检，不复用双卡凭证。
- seed42由用户明确指定冻结。

原任务语言：

> In the kitchen, take the popcorn bag from the countertop, put it into the microwave, and heat it until the popcorn is cooked so the cooked popcorn ends up inside the bag.

## 身份与启动门禁

正式身份 `b1k2026__v0__v00__train006`；新匹配预检 `b1k2026__v0__v00__train006__preflight002`，不覆盖旧001。核实原006工程输出已于2026-11-30T19:55:25.410636通过受保护流程永久清理；证据ZIP、历史映射及验收凭证保留。清理回执SHA `4cc96b9a2f9c1d18202298c3f826d73461da1b5fdddee32647fdc649012e88e6`，验收凭证SHA `f594a7cf2d697bd2faf511a485b383043c00a9f9ac44e8169be1c5a784a6ce94`，与回执吻合。当前006为空目录、无该目录进程引用、无正式job或剩余权重。本次无需重复删除；实际preview再次核验编号门禁，不手工创建train目录。

身份与seed不再缺失。当前按v051节点door-preflight/door-train及实际GPU1完成同配方preview；资源足够且匹配预检通过后才start。新训练包含 initiator=agent、notes、run_id、最新 agent_plan。提交后核对真实job、输出、设备与备注。预检失败或分配卡不可用即报告阻塞，不换卡、不抢占、不改配方、不改公共训练框架。

## 当前磁盘阻塞

A100 `/nvme3` 实测剩余约62.24GB；同配方train007正式完整checkpoint为25,548,106,287字节，正在进行的train008预检step2与step4各约25.55GB。开门预检2/4与正式2000/4000/6000共五个完整断点预计需127.74GB，本任务单独至少缺约65.5GB，尚未计日志、安全余量和其他作业后续保存。最终预检权重还被正式阶段验收门禁引用，不可随意清理。006权重已经不存在，重复删除不会释放该容量。保持原保存/严格恢复配方；未提交GPU训练，不删除其他权重，不换输出根目录。需先补足存储，或由用户/总调度明确指定其他可清理且无依赖的产物，再走受保护接口。原始回执、GPU、目录、进程与容量证据见 `open-door-allocation-storage-audit.json`。

## 目标设备审计与预检

只读工作台 A100 阶段采样预览：训练180/180条、89,882有效窗口；验证20/20条、8,708有效窗口。示教覆盖率均100%；窗口占完整任务native anchor比例分别15.4837%和13.5935%，不把它们当阶段遗漏率。历史原标注开门帧数训练92,582、验证9,008，启动前按最终配方及目标机重新核对。数据 manifest SHA `2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786`。

上述是现有目标设备审计回执的只读投影，返回 execution_verified=false，不能作为本任务工程验收。正式前仍需与实际配方一致的4步预检：暂停2→严格恢复至4，真实前后向、预期模块进入optimizer、有限梯度/参数变化、完整状态保存重载及阶段固定验证。预检scheduler horizon保持6000。数据和源码变更即重新匹配门禁，不绕过。

## 记录、归档和评估交接

记录有效样本/窗口、覆盖率、分部件loss与梯度、实际速度、固定20条阶段验证集结果、完整配方和备注。专项loss单独呈现，不与完整任务loss直接比较。

终态核对工作台自动生成training_report.md，生成2000/4000/6000实际Checkpoint ID、路径、SHA和报告清单，交给统一评估Agent；优先6000，其余保留学习曲线分析。不自行启动闭环或清理计划内权重。最终操作能力等待统一评估的单卡双环境10有效回合结果；训练完成不代表开门成功。4–6小时仅为历史估算。

## 复核入口

- 当前计划：`plan-v051.json`；保留并发抓袋v050、已有v047及其他作业和冻结快照。
- 实际请求：`open-door-preflight.json`、`open-door-training.json`；身份/GPU/seed完整，因容量不足尚不提交。草案同步记录阻塞状态。
- 预览：`open-door-preview-evidence.json`；同配方预检HTTP200，正式HTTP400要求本预约的匹配预检。preview不是GPU工程验收，无job ID。
- 真实GET证据：`open-door-evidence-20261201.json`，2026-12-01 14:24:15 +08:00。
- 执行进度：实验根目录 `progress.md` 的v049及v051开门条目。
