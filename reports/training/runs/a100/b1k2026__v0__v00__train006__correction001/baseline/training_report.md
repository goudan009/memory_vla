# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train006__correction001 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 12000 |
| 目标步数 | 12000 |
| 归档事件 | 880915108f94f239d426-eefd1feaddec |
| 归档时间 | 2026-12-03T07:41:11.939110+00:00 |
| 训练备注 | V0.0 / N1.7：仅训练开门阶段，验证精准操作能否独立学会 |
| 源码摘要 | c244129f5d530d4304ac7959110c7c91185790968c44c2f9f53570767f0cfba7 |
| 初始权重/续训 | {"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 6000, "batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "checkpoint_policy": {"mode": "steps", "steps": [9000, 12000]}, "correction_id": "correction001", "dataset_cursor": "retain", "gpus": [2], "learning_rate": 1e-05, "notes": "V0.0 开门专项从原6k纠正续训至12k，恒定低学习率Batch64", "optimizer": "retain", "parent_batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step006000/checkpoint", "parent_checkpoint_sha256": "5ca64f6b52a5a7a47d53ca19419beb893a9f470280c78e5f45a3a67d2aa6f4e6", "parent_gpus": [1], "parent_job_path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/job-before-step006000.json", "parent_job_sha256": "90036ed50659f445ad80ac5ef64cfda6d726fb9262c62c1d957a4c450d422525", "parent_recipe_sha256": "52f069646885d9f6f49cdc92351ed487fec716471429819b561c29324f70bb6d", "parent_step": 6000, "rng": "retain", "scheduler": "constant", "scheduler_policy": "explicit-new-phase", "storage": "correction-v1", "training_state_sha256": {"dataset_state.json": "67d801cae6299c082def4ff2f5cba87c466f3ed11a37ebbc75be065de93727c4", "optimizer.pt": "b2244e29c4d51a7103712e8e2fb065e486e128ef5a247d03653fbfdfd38dbb1b", "rng_state.pth": "1598ff24ce8feb78b126f1de447e6f07717253c68e1b069dfd7616cc9b39410b", "scheduler.pt": "2c960d31406b345d9ea0d680e904d6145dbe0fc3b960fbf26ae378848e83ec25", "trainer_state.json": "4d91ce9f95ee8465e6d0837b315ac69bb1ba787fee60e0457af319d461799463"}, "warmup_ratio": 0}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step006000/checkpoint", "sha256": "5ca64f6b52a5a7a47d53ca19419beb893a9f470280c78e5f45a3a67d2aa6f4e6"} |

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
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 8, "gradient_accumulation_steps": 8, "learning_rate": 1e-05, "max_steps": 12000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 6 |
| global_batch_size | 8 |
| gpus | [2] |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 12000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.0 / N1.7：仅训练开门阶段，验证精准操作能否独立学会 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train006 |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| stage_selection | {"execution": "continuous", "language": "task", "registry_sha256": "ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0", "stage_ids": ["task040_8f4e844fcf43"]} |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "constant", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 0, "tf32": true, "use_ddp": false} |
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
| training.use_ddp | False |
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
| loss_first100 | 0.022002038 |
| loss_last100 | 0.017031504 |
| loss_min | 0.0093352691 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6001–7000 | 1000 | 0.020689338 | 1e-05 | 1e-05 | 0.288622 | 0.066351321 | 0.012365234 | 0.0070222382 | 0.01505991 | 0.0064619684 | 0.066302859 |
| 7001–8000 | 1000 | 0.019022806 | 1e-05 | 1e-05 | 0.28913629 | 0.063142769 | 0.010883218 | 0.005844503 | 0.013612529 | 0.0052670335 | 0.0630971 |
| 8001–9000 | 1000 | 0.018115898 | 1e-05 | 1e-05 | 0.28351149 | 0.061447624 | 0.0097852652 | 0.0050422432 | 0.012935673 | 0.0044475287 | 0.062888776 |
| 9001–10000 | 1000 | 0.017296661 | 1e-05 | 1e-05 | 0.2811675 | 0.060498927 | 0.0091332617 | 0.0045626757 | 0.012069411 | 0.004044048 | 0.059324728 |
| 10001–11000 | 1000 | 0.016361239 | 1e-05 | 1e-05 | 0.26949363 | 0.057847264 | 0.0082534848 | 0.0040538167 | 0.011426609 | 0.0035669207 | 0.057822866 |
| 11001–12000 | 1000 | 0.016140024 | 1e-05 | 1e-05 | 0.28233801 | 0.058051999 | 0.0083086569 | 0.0039744904 | 0.01110812 | 0.003383986 | 0.054867667 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 6000 | 0.017937661 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 6001–7000 | 100 | 0.020692 | True |
| 7001–8000 | 100 | 0.019023 | True |
| 8001–9000 | 100 | 0.018115 | True |
| 9001–10000 | 100 | 0.017297 | True |
| 10001–11000 | 100 | 0.016357 | True |
| 11001–12000 | 100 | 0.016139 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 6000 | 0 | 3.692153e+10 | 36921530368 | 36921530368 |
| flow_loss.base | 6000 | 0 | 0.061223317 | 0.026814985 | 0.13557673 |
| flow_loss.left_arm | 6000 | 0 | 0.0050833279 | 0.001774246 | 0.034745663 |
| flow_loss.left_gripper | 6000 | 0 | 0.0045285809 | 0.0014801474 | 0.0343934 |
| flow_loss.right_arm | 6000 | 0 | 0.012702042 | 0.0044050525 | 0.044982386 |
| flow_loss.right_gripper | 6000 | 0 | 0.060717333 | 0.0049243714 | 0.27705303 |
| flow_loss.torso | 6000 | 0 | 0.0097881867 | 0.0031322362 | 0.056243371 |
| flow_loss.total | 6000 | 0 | 0.017937661 | 0.0093352691 | 0.053555955 |
| global_gradient_norm | 6000 | 0 | 0.28237815 | 0.14458884 | 0.48899719 |
| gradient_norms.action_head.action_decoder.layer1.W | 6000 | 0 | 0.090127763 | 0.045613717 | 0.15980664 |
| gradient_norms.action_head.action_encoder.W1.W | 6000 | 0 | 0.021435531 | 0.0097833527 | 0.054392975 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 6000 | 0 | 0.0072810901 | 0.0032321517 | 0.028800678 |
| gradient_norms.action_head.position_embedding.weight | 6000 | 0 | 0.002288361 | 0.00039001871 | 0.026104357 |
| gradient_norms.action_head.state_encoder.layer1.W | 6000 | 0 | 0.018197084 | 0.0037838784 | 0.11234532 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 6000 | 0 | 0.00064661446 | 6.5115892e-05 | 0.0056143706 |
| gradient_norms.action_head.vlln.weight | 6000 | 0 | 0.0011282866 | 0.00043812825 | 0.0069429236 |
| lr | 6000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| lr_used | 6000 | 0 | 1e-05 | 1e-05 | 1e-05 |
| samples_per_second | 6000 | 0 | 26.375362 | 0.46267837 | 30.837569 |
| step_seconds | 6000 | 0 | 3.2558364 | 2.0753906 | 138.32503 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/continuations/correction001/step012000/checkpoint |
| 9000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/continuations/correction001/step009000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train006__correction001/baseline/events/880915108f94f239d426-eefd1feaddec/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train006__correction001/baseline/events/880915108f94f239d426-eefd1feaddec/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v00__train006__correction001/baseline/events/880915108f94f239d426-eefd1feaddec/recorded/logs/train.log)
