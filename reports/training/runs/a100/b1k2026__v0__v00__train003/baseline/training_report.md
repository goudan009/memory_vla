# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train003 |
| device | a100 |
| arm | baseline |
| status | failed |
| step | 2000 |
| 目标步数 | 6000 |
| 归档事件 | 3b88e11c68869709bf28-40cbc4b8baa1 |
| 归档时间 | 2026-11-30T17:04:14.502743+00:00 |
| 训练备注 | V0_0 / N1.7：Task40学习率3e-5独立对照，四A100 Batch64，6000步 |
| 源码摘要 | 0feb65bba3c8fe20dab56adbf19ab29bb1c3b25681803c947868fc6a7be86a2d |
| 初始权重/续训 | {"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train003__preflight001 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | True |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| depends_on | ["b1k2026__v0__v00__train002"] |
| effective_batch | 64 |
| engineering_only | False |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 3e-05, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 3 |
| global_batch_size | 16 |
| gpus | [0, 1, 2, 3] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 3e-05 |
| max_steps | 6000 |
| microbatch | 4 |
| minimum_free_mib | 44000 |
| notes | V0_0 / N1.7：Task40学习率3e-5独立对照，四A100 Batch64，6000步 |
| num_shards_per_epoch | 100000 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train003 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
| training.bf16 | True |
| training.eval_strategy | no |
| training.fp16 | False |
| training.logging_steps | 10 |
| training.lr_scheduler_type | cosine |
| training.max_grad_norm | 1 |
| training.optim | adamw_torch_fused |
| training.save_only_model | False |
| training.save_total_limit | 5 |
| training.tf32 | True |
| training.use_ddp | True |
| tune_diffusion_model | True |
| tune_llm | False |
| tune_projector | True |
| tune_visual | False |
| version | V_0_0 |
| video_backend | torchcodec |
| warmup_ratio | 0.05 |
| weight_decay | 1e-05 |

## 3. 实际运行与数据

| 字段 | 值 |
| --- | --- |
| prepared.mode | 未记录 |
| prepared.train_frames | 未记录 |
| prepared.val_frames | 未记录 |
| prepared.train_valid_anchors | 未记录 |
| prepared.accepted_cells | 未记录 |
| prepared.hashes | 未记录 |
| split | 未记录 |
| 初始权重分片 SHA-256 | 未记录 |
| 统计量来源 | 未记录 |

## 4. 训练指标

训练 Loss 为记录点/日志区间值；验证 Loss 单独列出。不同动作归一化、mask、噪声采样及数据划分下的 Loss 不宜直接比较。
首尾统计为最多100条日志记录；日志间隔可能大于1步，步号间隔不等于丢失训练更新。

| 字段 | 值 |
| --- | --- |
| records | 2000 |
| first_step | 1 |
| last_step | 2000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 0 |
| loss_first100 | 未记录 |
| loss_last100 | 未记录 |
| loss_min | 未记录 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 未记录 | 1e-07 | 2.8897411e-05 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 1001–2000 | 1000 | 未记录 | 2.8894298e-05 | 2.3883529e-05 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 2000 | 未记录 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 100 | 0.334654 | True |
| 1001–2000 | 100 | 0.062967 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 2000 | 0.034211188 | 100 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 2000 | 0 | 4.2348497e+10 | 38527736320 | 42350408704 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.bias | 2000 | 0 | 0.0019970567 | 0.00046249593 | 0.0041632955 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 2000 | 0 | 0.018464969 | 0.0071212081 | 0.046854418 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_2.bias | 2000 | 0 | 0.0065815234 | 0.0014421562 | 0.011111205 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_2.weight | 2000 | 0 | 0.032053296 | 0.010176715 | 0.079247057 |
| lr | 2000 | 0 | 2.5970619e-05 | 1e-07 | 3e-05 |
| samples_per_second | 2000 | 0 | 48.289379 | 0.92227973 | 54.262487 |
| step_seconds | 2000 | 0 | 4.006755 | 1.1801023 | 69.693668 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 2000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train003/step002000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train003/baseline/events/3b88e11c68869709bf28-40cbc4b8baa1/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train003/baseline/events/3b88e11c68869709bf28-40cbc4b8baa1/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v00__train003/baseline/events/3b88e11c68869709bf28-40cbc4b8baa1/recorded/logs/train.log)
