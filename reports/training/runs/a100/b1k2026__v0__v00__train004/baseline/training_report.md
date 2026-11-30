# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train004 |
| device | a100 |
| arm | baseline |
| status | paused |
| step | 356 |
| 目标步数 | 6000 |
| 归档事件 | d17a31fba5741d9dcc6e-ae23fb42b6d3 |
| 归档时间 | 2026-11-30T03:46:49.999994+00:00 |
| 训练备注 | V0_0 / N1.7：Task40 LR1e-5固定学习率对照，仅改变Cosine调度 |
| 源码摘要 | 16de64c92dd813816f033a1654b5200c4b8d85e2f6091a3fcb4b42b80fa0cdab |
| 初始权重/续训 | {"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train004__preflight001 |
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
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 1e-05, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 4 |
| global_batch_size | 16 |
| gpus | [0, 1, 2, 3] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 6000 |
| microbatch | 4 |
| minimum_free_mib | 44000 |
| notes | V0_0 / N1.7：Task40 LR1e-5固定学习率对照，仅改变Cosine调度 |
| num_shards_per_epoch | 100000 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train004 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "constant_with_warmup", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
| training.bf16 | True |
| training.eval_strategy | no |
| training.fp16 | False |
| training.logging_steps | 10 |
| training.lr_scheduler_type | constant_with_warmup |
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
| records | 356 |
| first_step | 1 |
| last_step | 356 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 356 |
| loss_first100 | 1.0706615 |
| loss_last100 | 0.7058932 |
| loss_min | 0.5303488 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 356 | 0.94300687 | 0 | 1e-05 | 0.75445294 | 1.083297 | 0.94696872 | 0.88384398 | 0.89495893 | 0.91504475 | 1.284727 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 356 | 0.94300687 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 35 | 0.94962286 | False |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 356 | 0 | 4.2339671e+10 | 38527738368 | 42350410752 |
| flow_loss.base | 356 | 0 | 1.083297 | 0.80371652 | 1.3603634 |
| flow_loss.left_arm | 356 | 0 | 0.88384398 | 0.40668157 | 1.1217572 |
| flow_loss.left_gripper | 356 | 0 | 0.91504475 | 0.52491072 | 1.1851824 |
| flow_loss.right_arm | 356 | 0 | 0.89495893 | 0.45418102 | 1.0992135 |
| flow_loss.right_gripper | 356 | 0 | 1.284727 | 0.52508061 | 2.286532 |
| flow_loss.torso | 356 | 0 | 0.94696872 | 0.58655125 | 1.1695227 |
| flow_loss.total | 356 | 0 | 0.94300687 | 0.5303488 | 1.1422791 |
| global_gradient_norm | 356 | 0 | 0.75445294 | 0.15684293 | 2.4200504 |
| gradient_norms.action_head.action_decoder.layer1.W | 356 | 0 | 0.19992913 | 0.073539481 | 0.37274402 |
| gradient_norms.action_head.action_encoder.W1.W | 356 | 0 | 0.038479959 | 0.0016207262 | 0.11218001 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 356 | 0 | 0.013776516 | 0.0060706912 | 0.032430511 |
| gradient_norms.action_head.position_embedding.weight | 356 | 0 | 0.016702672 | 0.00056468969 | 0.05882578 |
| gradient_norms.action_head.state_encoder.layer1.W | 356 | 0 | 0.0033766367 | 6.2670704e-05 | 0.014677166 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 356 | 0 | 0.0014646249 | 6.1985193e-05 | 0.0063212747 |
| gradient_norms.action_head.vlln.weight | 356 | 0 | 0.0028030747 | 0.00022375101 | 0.0077270339 |
| lr | 356 | 0 | 5.8005618e-06 | 3.3333333e-08 | 1e-05 |
| lr_used | 356 | 0 | 5.7724719e-06 | 0 | 1e-05 |
| samples_per_second | 356 | 0 | 32.349545 | 0.89535789 | 37.102612 |
| step_seconds | 356 | 0 | 4.2313093 | 1.7344999 | 71.335692 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 356 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004/step000356/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](events/d17a31fba5741d9dcc6e-ae23fb42b6d3/MANIFEST.json)
- [工作台原始快照](events/d17a31fba5741d9dcc6e-ae23fb42b6d3/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](events/d17a31fba5741d9dcc6e-ae23fb42b6d3/recorded/logs/train.log)
