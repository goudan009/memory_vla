# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train004 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 6000 |
| 目标步数 | 6000 |
| 归档事件 | 0dfec4a1572f1412f7d5-4227dd04db8f |
| 归档时间 | 2026-11-30T17:04:27.128009+00:00 |
| 训练备注 | V0_0 / N1.7：Task40 LR1e-5固定学习率对照，仅改变Cosine调度 |
| 源码摘要 | 6650dee7c9ca0511610d960b3ecfb5e59bd2de5825258fdde5844e01322eb177 |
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
| records | 6000 |
| first_step | 1 |
| last_step | 6000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 6000 |
| loss_first100 | 1.0706615 |
| loss_last100 | 0.044766358 |
| loss_min | 0.026350058 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.48499052 | 0 | 1e-05 | 1.5201239 | 0.70027432 | 0.49111076 | 0.42406419 | 0.43160983 | 0.43707341 | 0.66272433 |
| 1001–2000 | 1000 | 0.08461538 | 1e-05 | 1e-05 | 1.7202646 | 0.18981298 | 0.080110021 | 0.058685281 | 0.064478006 | 0.05416888 | 0.13996282 |
| 2001–3000 | 1000 | 0.065470883 | 1e-05 | 1e-05 | 1.5255803 | 0.15696293 | 0.061648128 | 0.042509921 | 0.049075549 | 0.038584486 | 0.10866625 |
| 3001–4000 | 1000 | 0.055833508 | 1e-05 | 1e-05 | 1.3506976 | 0.13613273 | 0.052691779 | 0.035718879 | 0.041603559 | 0.031138694 | 0.092609605 |
| 4001–5000 | 1000 | 0.048117068 | 1e-05 | 1e-05 | 1.1937256 | 0.12173864 | 0.044341759 | 0.029979943 | 0.035150557 | 0.026096909 | 0.082099191 |
| 5001–6000 | 1000 | 0.045486784 | 1e-05 | 1e-05 | 1.1012415 | 0.11940062 | 0.041844765 | 0.027268904 | 0.032879484 | 0.023529427 | 0.076046964 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 6000 | 0.13075236 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 100 | 0.485068 | True |
| 1001–2000 | 100 | 0.084615 | True |
| 2001–3000 | 100 | 0.065467 | True |
| 3001–4000 | 100 | 0.055837 | True |
| 4001–5000 | 100 | 0.048125 | True |
| 5001–6000 | 100 | 0.045485 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 2000 | 0.053878591 | 100 |
| 4000 | 0.032913205 | 100 |
| 6000 | 0.026740598 | 100 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 6000 | 0 | 4.2348033e+10 | 38527738368 | 42350410752 |
| flow_loss.base | 6000 | 0 | 0.23738704 | 0.065585349 | 1.3603634 |
| flow_loss.left_arm | 6000 | 0 | 0.10303785 | 0.014731403 | 1.1217572 |
| flow_loss.left_gripper | 6000 | 0 | 0.1017653 | 0.011171514 | 1.1851824 |
| flow_loss.right_arm | 6000 | 0 | 0.10913283 | 0.0167371 | 1.0992135 |
| flow_loss.right_gripper | 6000 | 0 | 0.19368486 | 0.020924216 | 2.286532 |
| flow_loss.torso | 6000 | 0 | 0.12862454 | 0.018466678 | 1.1695227 |
| flow_loss.total | 6000 | 0 | 0.13075236 | 0.026350058 | 1.1422791 |
| global_gradient_norm | 6000 | 0 | 1.4019389 | 0.15684293 | 4.4650216 |
| gradient_norms.action_head.action_decoder.layer1.W | 6000 | 0 | 0.34136841 | 0.073539481 | 0.4794375 |
| gradient_norms.action_head.action_encoder.W1.W | 6000 | 0 | 0.050775367 | 0.0016207262 | 0.15484776 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 6000 | 0 | 0.02079704 | 0.0060706912 | 0.039901495 |
| gradient_norms.action_head.position_embedding.weight | 6000 | 0 | 0.0249897 | 0.00056468969 | 0.091104083 |
| gradient_norms.action_head.state_encoder.layer1.W | 6000 | 0 | 0.026541116 | 6.2670704e-05 | 0.081191972 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 6000 | 0 | 0.0012456939 | 6.1985193e-05 | 0.0071712853 |
| gradient_norms.action_head.vlln.weight | 6000 | 0 | 0.0025074254 | 0.00022375101 | 0.0077270339 |
| lr | 6000 | 0 | 9.7508333e-06 | 3.3333333e-08 | 1e-05 |
| lr_used | 6000 | 0 | 9.7491667e-06 | 0 | 1e-05 |
| samples_per_second | 6000 | 0 | 40.57409 | 0.77725157 | 53.374547 |
| step_seconds | 6000 | 0 | 1.8164065 | 1.1981838 | 82.62937 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004/step004000/checkpoint |
| 2000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train004/step002000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train004__step006000 | aa3048f2f69f | complete | 10 | 0 | 0 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train004/baseline/events/0dfec4a1572f1412f7d5-4227dd04db8f/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train004/baseline/events/0dfec4a1572f1412f7d5-4227dd04db8f/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v00__train004/baseline/events/0dfec4a1572f1412f7d5-4227dd04db8f/recorded/logs/train.log)
