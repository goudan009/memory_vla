# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train005__preflight003 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 100 |
| 目标步数 | 6000 |
| 归档事件 | 7c03be0bda6a1dad162d-6d6d10a32a07 |
| 归档时间 | 2026-11-30T09:32:45.076326+00:00 |
| 训练备注 | V0.0 / N1.7：Stride8单A100吞吐预检，Micro64累积1，Batch64 |
| 源码摘要 | 62182b8b48e29661153f4ed747f788a28ee59cf557d693f51d04abeece8392e1 |
| 初始权重/续训 | {"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| auto_resume_preflight | True |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | True |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 64, "gradient_accumulation_steps": 1, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| global_batch_size | 64 |
| gpus | [2] |
| gradient_accumulation_steps | 1 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 64 |
| minimum_free_mib | 70000 |
| notes | V0.0 / N1.7：Stride8单A100吞吐预检，Micro64累积1，Batch64 |
| num_shards_per_epoch | 100000 |
| observation_stride | 8 |
| pause_after_steps | 50 |
| preflight_only | True |
| run_id | b1k2026__v0__v00__train005__preflight003 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| stop_after_steps | 100 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| records | 100 |
| first_step | 1 |
| last_step | 100 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 100 |
| loss_first100 | 1.0198959 |
| loss_last100 | 1.0198959 |
| loss_min | 0.79903578 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 100 | 1.0198959 | 0 | 3.3e-05 | 0.38845165 | 1.1366719 | 1.0108521 | 0.96547866 | 0.97416908 | 0.97418844 | 1.4524583 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 100 | 1.0198959 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 10 | 1.01989 | False |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 100 | 0 | 4.5772533e+10 | 32920820224 | 45919991296 |
| flow_loss.base | 100 | 0 | 1.1366719 | 1.011141 | 1.2171033 |
| flow_loss.left_arm | 100 | 0 | 0.96547866 | 0.70949895 | 1.0452128 |
| flow_loss.left_gripper | 100 | 0 | 0.97418844 | 0.79232675 | 1.1383245 |
| flow_loss.right_arm | 100 | 0 | 0.97416908 | 0.71970245 | 1.058138 |
| flow_loss.right_gripper | 100 | 0 | 1.4524583 | 0.74059069 | 2.1664906 |
| flow_loss.torso | 100 | 0 | 1.0108521 | 0.86799055 | 1.0915778 |
| flow_loss.total | 100 | 0 | 1.0198959 | 0.79903578 | 1.095161 |
| global_gradient_norm | 100 | 0 | 0.38845165 | 0.071410842 | 1.5831494 |
| gradient_norms.action_head.action_decoder.layer1.W | 100 | 0 | 0.13686274 | 0.039234523 | 0.30809772 |
| gradient_norms.action_head.action_encoder.W1.W | 100 | 0 | 0.019955773 | 0.0011560956 | 0.093047515 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 100 | 0 | 0.0091039795 | 0.0041194018 | 0.020105436 |
| gradient_norms.action_head.position_embedding.weight | 100 | 0 | 0.0085275067 | 0.00030917555 | 0.043620333 |
| gradient_norms.action_head.state_encoder.layer1.W | 100 | 0 | 0.0022158114 | 4.498626e-05 | 0.012361094 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 100 | 0 | 0.0011292905 | 5.7096007e-05 | 0.0069798385 |
| gradient_norms.action_head.vlln.weight | 100 | 0 | 0.0023403223 | 0.00019699629 | 0.01883884 |
| lr | 100 | 0 | 1.6833333e-05 | 3.3333333e-07 | 3.3333333e-05 |
| lr_used | 100 | 0 | 1.65e-05 | 0 | 3.3e-05 |
| samples_per_second | 100 | 0 | 34.322562 | 0.66688855 | 39.782372 |
| step_seconds | 100 | 0 | 5.3208438 | 1.6087527 | 95.968059 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 100 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight003/step000100/checkpoint |
| 50 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train005/preflight003/step000050/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight003/baseline/events/7c03be0bda6a1dad162d-6d6d10a32a07/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight003/baseline/events/7c03be0bda6a1dad162d-6d6d10a32a07/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v00__train005__preflight003/baseline/events/7c03be0bda6a1dad162d-6d6d10a32a07/recorded/logs/train.log)
