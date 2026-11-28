# B1K-2026 / V0_0 / Task40 6000步训练接手说明

## 用户当前要求与真实状态

用户要求沿用官方N1.7核心训练配置，仅训练B1K-2026 Task40，约6000 optimizer steps，每2000步保存完整checkpoint，从现有8765工作台启动。用户已委托选择合适Batch，并要求尝试执行；本次选定有效Batch128作为实测目标。优先根据实时容量使用A100联合训练，可安全共卡，不停止其他作业。版本仍属V0 / V0_0，不自动递增版本，不开发V2.2，不改其他Benchmark或另建前端。

**6000步训练尚未提交，没有可恢复的6000步作业。** 本地已完成的`v0_0__test04__exp01__run001`是单卡Batch1四步工程验收，磁盘`status.json`为`complete / step4`。新的训练从通用官方底座独立初始化训练谱系；不要把旧工程run改成6000步，或从其step4加载optimizer/scheduler。实际启动前仍从工作台jobs查重，防止另一个会话已启动。

本次重新尝试读取`/api/services`和`/api/training/jobs?device=local`均连接失败；Python socket连接`127.0.0.1:8765`与A100 SSH `172.28.62.17:22`均返回`PermissionError: [Errno 1] Operation not permitted`。这是当前会话执行环境的网络限制，不能据此认定工作台服务停止或A100离线。没有重启服务、提交训练、恢复旧作业或停止任何进程。

## 参数

完整机器可读方案：[task40-6000-proposal.json](task40-6000-proposal.json)。它是配置方案，**不是当前API可直接提交的payload**；`submission_ready=false`，run身份和A100实际路径尚未解析。

| 项目 | 目标值 |
| --- | --- |
| Benchmark / 版本 | b1k2026 / V0系列 / V0_0（API V_0_0） |
| 官方源码revision | ace36d935b376fbf25cd56371e23877b95407c40 |
| 底座 | 通用GR00T-N1.7-3B，非radio专用权重 |
| Task | 仅40，make_microwave_popcorn |
| 数据 | 沿用episodes8000–8179训练180条、8180–8199隔离验证20条；训练只读train统计 |
| 语言 / 标签 | 完整任务描述，无新增技能监督 |
| 冻结 | tune_llm=false，tune_visual=false |
| 训练模块 | tune_projector=true，tune_diffusion_model=true；无LoRA、无新增网络 |
| 优化器 | adamw_torch，LR1e-4，WD1e-5，cosine，warmup_ratio0.05（300步），clip1.0 |
| 精度 / 种子 | BF16、TF32，seed42，state_dropout_prob0.2 |
| 动作 | 官方R1Pro relative action，有效horizon16、padded40 |
| 预算 | 6000 optimizer steps；保存2000/4000/6000，save_only_model=false，save_total_limit5 |
| 解码 | torchcodec，decode_only_used_frames=true |
| 采样 | shard_size1024，episode_sampling_rate0.1，num_shards_per_epoch100000 |
| GPU候选 | 单作业4个A100 rank，官方DeepSpeed ZeRO-2，激活重算开启 |
| Batch候选 | 4卡 × 每卡8 × 累积4 = 有效128；上游global_batch_size=32 |
| 显存不足备选 | 4卡 × 每卡4 × 累积8 = 有效128；上游global_batch_size=16 |
| Loader | 官方示例每rank8 workers为候选；须验证CPU/RAM与各rank/worker采样游标恢复，不能假称现有实现已支持 |
| 备注 | V0_0 / N1.7：Task40基线，Batch128，A100联合训练6000步 |

这是官方核心配置加用户指定训练量、保存周期和较小Batch，并非原样复现官方8卡/Batch2048/150000步示例。每卡Batch、worker数和吞吐尚未在A100实测。LR不因Batch缩小擅自线性缩放。

## 资源与已有证据

- 官方本地源码：`/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9`；配方`getting_started/b1k.md:92–108`。
- 本地底座：`/nvme3/models/GR00T-N1.7-3B`，checkpoint摘要`6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d`，使用方案JSON中的完整值提交。
- 数据manifest：`/nvme3/datasets/b1k2026-v0_0-task40-test04-exp01-run001/data_manifest.json`，完整摘要见方案JSON。
- 上述是4090本地路径，不假定A100同路径存在。通过工作台resource查已有资源、环境、磁盘与目标路径，缺少传输/环境配方时遵循资源管理流程。
- 本机官方环境`torchcodec==0.4.0`已真实CPU解码Task40视频3帧，shape为`[3,3,480,480]`、uint8；A100解码和真实训练batch尚未验证。
- 原四步实验材料在`Output/test_04/experiment_01/`，模型、结果和作业均保留。

## 接手执行顺序

1. 先读仓库AGENTS.md、实验运行Skill及其训练/资源细则、`docs/workbench/agent.md`和`docs/workbench/b1k2026_adapter_task.md`。用户最新6000步要求取代旧任务书“正式训练预算0”的历史限制；旧run记录不改写。
2. 通过现有工作台GET services/options/jobs核对真实A100数量、UUID、占用及是否已有本次训练；依实际环境核验N1.7源码、通用底座、Task40数据、torchcodec/FFmpeg和磁盘。
3. 现有`train/v12_workbench.py`只允许本机单卡工程请求（最多100步），`scripts/train_v12_b1k2026.py`固定num_gpus1/OpenCV，`src/v1_2_groot_baseline/b1k2026_resume.py`仅支持单rank/零worker。**正式A100多卡入口尚未实现或实跑验收**，不是网络恢复后就能直接提交方案JSON。
4. 在B1K-2026现有工作台后端内完成所需正式多卡、显式解码器和各rank完整恢复适配；保留旧单卡工程行为、历史源码/作业/权重和其他Benchmark。不要借2025/V2.1入口、直接训练脚本或engineering_only伪装来绕过校验。
5. 查重分配独立run，保留V0_0方法身份；按Skill保存当前实验task、progress与版本化workflow计划。用户已授权6000步/2000保存/仅Task40和合理Batch选择，无需重新询问这些已定事项。
6. 经同工作台做匹配配置的真实前后向、参数更新、完整保存、各rank optimizer/scheduler/RNG/数据游标暂停恢复验收。按实测调整每卡batch和累积，保持有效Batch128；不得以fixture测试代替实跑。
7. 同请求preview → 实时资源核对 → start；传initiator=agent、简短notes、规范run_id与真实最新版agent_plan。核对实际job ID、4个真实rank、预算6000、scheduler总长6000和输出路径。超时先查jobs与绑定回执，不重复提交。
8. 工作台监管到6000步，保留三个正式完整断点和真实训练报告。当前要求不自动增加新的仿真评估回合预算。

## 本地文件注意事项

本会话仅维护方案和接手说明，未修改多卡训练实现，也未部署或提交Git。本仓库已有用户改动`evaluation/scripts/registry_storage.py`，不得覆盖或混入提交。分支保持main，不新建分支/worktree。
