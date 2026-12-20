# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train007__append001 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 12000 |
| 目标步数 | 12000 |
| 归档事件 | c50bb915df0fbe3d7344-ccb00719b1aa |
| 归档时间 | 2026-12-01T16:20:07.401979+00:00 |
| 训练备注 | V0.0 / N1.7：追加训练 6000→12000，保留优化器与采样进度 |
| 源码摘要 | be8f1cc7a64b31747f6f30c9cabf04337fba7d26cf6786c38002d17256fc50dc |
| 初始权重/续训 | {"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 6000, "checkpoint_policy": {"mode": "steps", "steps": [9000, 12000]}, "dataset_cursor": "retain", "gpus": [0, 1], "learning_rate": 1e-05, "optimizer": "retain", "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step006000/checkpoint", "parent_checkpoint_sha256": "81c32471c0d8ac90148dddea01672c8e802ec44f51603ea063142240e38830aa", "parent_gpus": [0, 2], "parent_job_sha256": "32202028e02762c050159d0a160cfeca2fbed639e99ead7a68558576e1f59951", "parent_recipe_sha256": "6cebe91315e153dba548d3ecbc499985ec1a4308e53e14c25ab1e15cbd75fc6e", "parent_step": 6000, "rng": "retain", "scheduler": "constant", "scheduler_policy": "explicit-new-phase", "training_state_sha256": {"dataset_state_rank0.json": "7b42fbaa31e0654614faccfe6958743a1dac41aabd807d1f5ce8832025768c84", "dataset_state_rank1.json": "71a0dcfa5bee8d00670ae4587e6680da211339036dffba7a8b06290d26f67a79", "optimizer.pt": "5502d6be76fd1f6bf02f0eb7a0f0c902f9ad18d2d696b8df8474b38d60bafb1f", "rng_state_0.pth": "2b386d5a72c230e9beb38173e30f79f155499cc8a57a0e1c2e4bb613db44d96e", "rng_state_1.pth": "fb63b0f6d55e400c7a8eecf4106c3fb7a3b389e1cbed9bffa25aeb25c1758803", "scheduler.pt": "2c960d31406b345d9ea0d680e904d6145dbe0fc3b960fbf26ae378848e83ec25", "trainer_state.json": "476ab155a92ddc47b264d52cb814e123155faf61ede0d76b1f7c83cc54aabcc0"}, "warmup_ratio": 0}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step006000/checkpoint", "sha256": "81c32471c0d8ac90148dddea01672c8e802ec44f51603ea063142240e38830aa"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | False |
| enqueue | False |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 1e-05, "max_steps": 12000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 7 |
| global_batch_size | 16 |
| gpus | [0, 1] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 12000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.0 / N1.7：追加训练 6000→12000，保留优化器与采样进度 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train007 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| stage_selection | {"execution": "continuous", "language": "task", "registry_sha256": "ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0", "stage_ids": ["task040_b57d225aa65a"]} |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "constant", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 0, "tf32": true, "use_ddp": true} |
| training.bf16 | True |
| training.eval_strategy | no |
| training.fp16 | False |
| training.logging_steps | 10 |
| training.lr_scheduler_type | constant |
| training.max_grad_norm | 1 |
| training.optim | adamw_torch_fused |
| training.save_only_model | False |
| training.save_total_limit | 0 |
| training.tf32 | True |
| training.use_ddp | True |
| tune_diffusion_model | True |
| tune_llm | False |
| tune_projector | True |
| tune_visual | False |
| version | V_0_0 |
| video_backend | torchcodec |
| warmup_ratio | 0 |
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
| records | 6000 |
| first_step | 6001 |
| last_step | 12000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 6000 |
| loss_first100 | 0.018553473 |
| loss_last100 | 0.013230518 |
| loss_min | 0.0070349973 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6001–7000 | 1000 | 0.018243438 | 1e-05 | 1e-05 | 0.29081518 | 0.048756649 | 0.010189982 | 0.0075961498 | 0.01550843 | 0.0062401185 | 0.064597016 |
| 7001–8000 | 1000 | 0.016921007 | 1e-05 | 1e-05 | 0.29192024 | 0.04669681 | 0.0092525369 | 0.0066974888 | 0.01415018 | 0.0052706934 | 0.060878211 |
| 8001–9000 | 1000 | 0.015683276 | 1e-05 | 1e-05 | 0.28503649 | 0.044413906 | 0.0082473155 | 0.0057113615 | 0.013029869 | 0.0043384646 | 0.058957294 |
| 9001–10000 | 1000 | 0.015296909 | 1e-05 | 1e-05 | 0.29096054 | 0.043081648 | 0.00811802 | 0.0057015367 | 0.012943206 | 0.0044305674 | 0.05516811 |
| 10001–11000 | 1000 | 0.01420861 | 1e-05 | 1e-05 | 0.28026095 | 0.041084144 | 0.0072022835 | 0.0050206553 | 0.011754345 | 0.0037389213 | 0.053572533 |
| 11001–12000 | 1000 | 0.013912961 | 1e-05 | 1e-05 | 0.2779977 | 0.040225997 | 0.0071004912 | 0.0048970801 | 0.011691399 | 0.0036571606 | 0.051141646 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 6000 | 0.015711033 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 6001–7000 | 100 | 0.018239 | True |
| 7001–8000 | 100 | 0.016924 | True |
| 8001–9000 | 100 | 0.015688 | True |
| 9001–10000 | 100 | 0.015296 | True |
| 10001–11000 | 100 | 0.014208 | True |
| 11001–12000 | 100 | 0.013912 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 6000 | 0 | 4.3423256e+10 | 43423256064 | 43423256064 |
| flow_loss.base | 6000 | 0 | 0.044043192 | 0.019286477 | 0.10902766 |
| flow_loss.left_arm | 6000 | 0 | 0.0059373787 | 0.0018053485 | 0.036275489 |
| flow_loss.left_gripper | 6000 | 0 | 0.0046126543 | 0.0015116881 | 0.061005417 |
| flow_loss.right_arm | 6000 | 0 | 0.013179571 | 0.0044188803 | 0.054877558 |
| flow_loss.right_gripper | 6000 | 0 | 0.057385802 | 0.0049921281 | 0.24236584 |
| flow_loss.torso | 6000 | 0 | 0.0083517715 | 0.002662939 | 0.044636451 |
| flow_loss.total | 6000 | 0 | 0.015711033 | 0.0070349973 | 0.048845395 |
| global_gradient_norm | 6000 | 0 | 0.28616518 | 0.13855238 | 0.56599122 |
| gradient_norms.action_head.action_decoder.layer1.W | 6000 | 0 | 0.087538092 | 0.039177474 | 0.16556408 |
| gradient_norms.action_head.action_encoder.W1.W | 6000 | 0 | 0.02018147 | 0.009698811 | 0.074610457 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 6000 | 0 | 0.0074783907 | 0.0032120098 | 0.031456657 |
| gradient_norms.action_head.position_embedding.weight | 6000 | 0 | 0.0021532657 | 0.00032661358 | 0.031008687 |
| gradient_norms.action_head.state_encoder.layer1.W | 6000 | 0 | 0.013508779 | 0.0038962567 | 0.18156224 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 6000 | 0 | 0.00067595322 | 7.816952e-05 | 0.0043492322 |
| gradient_norms.action_head.vlln.weight | 6000 | 0 | 0.001301231 | 0.00045003751 | 0.0070824195 |
| lr | 6000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| lr_used | 6000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| samples_per_second | 6000 | 0 | 43.103487 | 0.68483582 | 48.926337 |
| step_seconds | 6000 | 0 | 1.7275265 | 1.3077521 | 93.46109 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/continuations/append001/step012000/checkpoint |
| 9000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/continuations/append001/step009000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train007__append001/baseline/events/c50bb915df0fbe3d7344-ccb00719b1aa/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train007__append001/baseline/events/c50bb915df0fbe3d7344-ccb00719b1aa/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v00__train007__append001/baseline/events/c50bb915df0fbe3d7344-ccb00719b1aa/recorded/logs/train.log)
