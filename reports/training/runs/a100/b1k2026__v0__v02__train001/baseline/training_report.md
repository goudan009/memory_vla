# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v02__train001 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 2000 |
| 目标步数 | 2000 |
| 归档事件 | f56256997d40b829128d-df9ec93852db |
| 归档时间 | 2026-12-08T13:17:41.678124+00:00 |
| 训练备注 | V0.2 Train009原20k权重初始化FK短续训；fresh optimizer，额外2000步，无额外对照。 |
| 源码摘要 | c77517465c9831a699ee803ce34036a21304444803af59df7686e0fbfe027fc0 |
| 初始权重/续训 | {"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| base_checkpoint | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint |
| base_sha256 | 2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8 |
| benchmark | b1k2026 |
| checkpoint_steps | [500, 1000, 2000] |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | False |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 8, "gradient_accumulation_steps": 8, "learning_rate": 1e-05, "max_steps": 2000, "num_shards_per_epoch": 100000, "save_steps": 500, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 1 |
| global_batch_size | 8 |
| gpus | [3] |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 2000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.2 Train009原20k权重初始化FK短续训；fresh optimizer，额外2000步，无额外对照。 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| run_id | b1k2026__v0__v02__train001 |
| sampling_mode | global_random |
| sampling_phase | 0 |
| save_steps | 500 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "constant", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": false} |
| training.bf16 | True |
| training.eval_strategy | no |
| training.fp16 | False |
| training.logging_steps | 10 |
| training.lr_scheduler_type | constant |
| training.max_grad_norm | 1 |
| training.optim | adamw_torch_fused |
| training.save_only_model | False |
| training.save_total_limit | 5 |
| training.tf32 | True |
| training.use_ddp | False |
| tune_diffusion_model | True |
| tune_llm | False |
| tune_projector | True |
| tune_visual | False |
| version | V_0_2 |
| video_backend | torchcodec |
| warmup_ratio | 0 |
| weight_decay | 1e-05 |
| whole_body_fk | {"geometry_reference": {"path": "/nvme3/projects/memory_vla/outputs/artifact-93a57250ac2dff277e971e07/geometry-manifest.json", "sha256": "d5e06dfcf29bfb7c0adf7ef966710375354b3ac9c62ef320b13ca33610b72f5e"}, "target_ratio": 0.075} |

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
| finite_loss | 2000 |
| loss_first100 | 0.0153761 |
| loss_last100 | 0.015536697 |
| loss_min | 0.0087340299 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.015495949 | 1e-05 | 1e-05 | 0.16253228 | 0.065814915 | 0.0092959054 | 0.0044898802 | 0.0085000205 | 0.0013651067 | 0.029484038 |
| 1001–2000 | 1000 | 0.015138626 | 1e-05 | 1e-05 | 0.15782856 | 0.065302293 | 0.0092289614 | 0.0043130355 | 0.008039435 | 0.001236644 | 0.027661739 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 2000 | 0.015317287 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 100 | 0.015617 | True |
| 1001–2000 | 100 | 0.01525 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 2000 | 0 | 3.693468e+10 | 32050418688 | 36937123328 |
| flow_loss.base | 2000 | 0 | 0.065558604 | 0.037163101 | 0.12337842 |
| flow_loss.left_arm | 2000 | 0 | 0.0044014579 | 0.0010666173 | 0.022904292 |
| flow_loss.left_gripper | 2000 | 0 | 0.0013008753 | 0.00054353406 | 0.016266402 |
| flow_loss.right_arm | 2000 | 0 | 0.0082697278 | 0.0024589851 | 0.030132085 |
| flow_loss.right_gripper | 2000 | 0 | 0.028572888 | 0.001661203 | 0.17395842 |
| flow_loss.torso | 2000 | 0 | 0.0092624334 | 0.0024657268 | 0.063261203 |
| flow_loss.total | 2000 | 0 | 0.015317287 | 0.0087340299 | 0.035841898 |
| global_gradient_norm | 2000 | 0 | 0.16018042 | 0.08835467 | 0.29576138 |
| gradient_norms.action_head.action_decoder.layer1.W | 2000 | 0 | 0.035131134 | 0.019585542 | 0.063291907 |
| gradient_norms.action_head.action_encoder.W1.W | 2000 | 0 | 0.014313431 | 0.0064035538 | 0.045562223 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 2000 | 0 | 0.0053279532 | 0.0024296937 | 0.018405447 |
| gradient_norms.action_head.position_embedding.weight | 2000 | 0 | 0.00052363934 | 0.00010653633 | 0.0066570952 |
| gradient_norms.action_head.state_encoder.layer1.W | 2000 | 0 | 0.016352301 | 0.0052694073 | 0.16845924 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 2000 | 0 | 0.00053629588 | 2.8770459e-05 | 0.0035294204 |
| gradient_norms.action_head.vlln.weight | 2000 | 0 | 0.00082164226 | 0.0003394809 | 0.0034010957 |
| lr | 2000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| lr_used | 2000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| samples_per_second | 2000 | 0 | 23.378093 | 0.67544138 | 26.538134 |
| step_seconds | 2000 | 0 | 4.3333109 | 2.411624 | 94.752857 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 2000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001/step002000/checkpoint |
| 1000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001/step001000/checkpoint |
| 500 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001/step000500/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v02__train001/baseline/events/f56256997d40b829128d-df9ec93852db/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v02__train001/baseline/events/f56256997d40b829128d-df9ec93852db/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v02__train001/baseline/events/f56256997d40b829128d-df9ec93852db/recorded/logs/train.log)
