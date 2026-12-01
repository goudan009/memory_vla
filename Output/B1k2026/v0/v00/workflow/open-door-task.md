# Task40 开门专项训练

> 验证目标：去除其他任务阶段的监督干扰后，独立通用 GR00T N1.7 基座能否学会精准开门。
> 状态：已授权训练，等待总调度冻结身份、设备和 seed；尚无本任务 GPU 作业。

## 已锁定研究配置

- B1K-2026 / V0.0 / Task40，仅原标注开门阶段，完整任务原始语言，不改标签或动作。
- 从 train007 实际配置绑定的 registry 核对全部 200 条 `skill_1`，原语义均为 `open door`，稳定 ID 为 `task040_8f4e844fcf43`。registry canonical SHA：`ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0`。
- 独立通用基座 `/nvme3/models/GR00T-N1.7-3B-b1k2026`，SHA `6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d`；不从 train005 或 train007 微调权重初始化。
- 原 180/20 划分；stride1，action offsets 0..15，全部 16 个有效动作必须位于开门 occurrence 内，不跨边界或间隙。
- 单张总调度分配的 A100-A；6000 optimizer steps，Effective Batch64，LR1e-4，cosine，warmup5%；保存2000/4000/6000，并保留必要严格恢复状态直到验收。
- 继承 train007 实际配置：冻结 LLM/视觉，训练 projector/diffusion；state dropout0.2，WD1e-5，fused AdamW，grad clip1，BF16/TF32，gradient checkpointing开启，torchcodec，workers0，shard_size1024，episode_sampling_rate0.1，num_shards_per_epoch100000。准确原请求及执行源码逐文件摘要见核对证据。
- train007实际为2×micro8×accum4=64。单卡草案为1×micro8×accum8=64，保留实际microbatch；单卡不启用DDP，必须通过最终同配方严格预检，不复用双卡凭证。
- seed 尚待总调度确认冻结；历史 train007 的42仅作参考，不自动采用。

原任务语言：

> In the kitchen, take the popcorn bag from the countertop, put it into the microwave, and heat it until the popcorn is cooked so the cooked popcorn ends up inside the bag.

## 身份与启动门禁

建议006，但当前未查到受保护迁移、依赖核对及正式编号释放的完整回执；工程 registry 显示原006为 eng007 历史映射，不等于已经释放。010也存在历史性能预检。工作台14:24仅建议下一个身份 `b1k2026__v0__v00__train021`，这不构成总调度预约；本任务不占用该号，不创建任何正式 trainNNN 目录。

由总调度给出正式 run_id、A100-A 的宿主机/index/UUID及统一 seed 后，先重新读取最新计划与工作台资源、预检和所有真实作业，按同配方 preview/start。新训练必须包含 initiator=agent、notes、run_id、最新 agent_plan。提交后核对真实job、输出、设备与备注。预检失败或分配卡不可用即报告阻塞，不换卡、不抢占、不改配方、不改公共训练框架。

## 目标设备审计与预检

只读工作台 A100 阶段采样预览：训练180/180条、89,882有效窗口；验证20/20条、8,708有效窗口。示教覆盖率均100%；窗口占完整任务native anchor比例分别15.4837%和13.5935%，不把它们当阶段遗漏率。历史原标注开门帧数训练92,582、验证9,008，启动前按最终配方及目标机重新核对。数据 manifest SHA `2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786`。

上述是现有目标设备审计回执的只读投影，返回 execution_verified=false，不能作为本任务工程验收。正式前仍需与实际配方一致的4步预检：暂停2→严格恢复至4，真实前后向、预期模块进入optimizer、有限梯度/参数变化、完整状态保存重载及阶段固定验证。预检scheduler horizon保持6000。数据和源码变更即重新匹配门禁，不绕过。

## 记录、归档和评估交接

记录有效样本/窗口、覆盖率、分部件loss与梯度、实际速度、固定20条阶段验证集结果、完整配方和备注。专项loss单独呈现，不与完整任务loss直接比较。

终态核对工作台自动生成training_report.md，生成2000/4000/6000实际Checkpoint ID、路径、SHA和报告清单，交给统一评估Agent；优先6000，其余保留学习曲线分析。不自行启动闭环或清理计划内权重。最终操作能力等待统一评估的单卡双环境10有效回合结果；训练完成不代表开门成功。4–6小时仅为历史估算。

## 复核入口

- 当前计划：`plan-v049.json`；并发抓袋v048、已有v047及其他作业和冻结快照保留。
- 配方草案：`open-door-recipe-draft.json`，标记blocked_not_submittable；run_id/gpus/seed均为空。
- 真实GET证据：`open-door-evidence-20261201.json`，2026-12-01 14:24:15 +08:00。
- 执行进度：实验根目录 `progress.md` 的v048条目。
