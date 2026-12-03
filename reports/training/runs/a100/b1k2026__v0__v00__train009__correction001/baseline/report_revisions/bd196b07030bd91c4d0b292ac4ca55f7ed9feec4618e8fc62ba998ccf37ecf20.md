# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train009__correction001 |
| device | a100 |
| arm | baseline |
| status | failed |
| step | 0 |
| 目标步数 | 40000 |
| 归档事件 | e6c5884071ca4440de23-a379abe58a78 |
| 归档时间 | 2026-12-03T04:38:57.597350+00:00 |
| 训练备注 | V0.0 / N1.7：通用GR00T N1.7独立重训，Task40全量随机采样，20000步 |
| 源码摘要 | c244129f5d530d4304ac7959110c7c91185790968c44c2f9f53570767f0cfba7 |
| 初始权重/续训 | {"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 20000, "batch": {"accumulation": 8, "effective": 64, "microbatch": 8, "world_size": 1}, "checkpoint_policy": {"mode": "steps", "steps": [25000, 30000, 40000]}, "correction_id": "correction001", "cursor_parent_world": 2, "dataset_cursor": "merge-or-partition-original-streams", "gpus": [3], "learning_rate": 1e-05, "notes": "V0.0 / N1.7：009原20k低学习率纠正，保留Adam与采样游标；plan-v061/train009-low-lr", "optimizer": "retain", "parent_batch": {"accumulation": 4, "effective": 64, "microbatch": 8, "world_size": 2}, "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "parent_checkpoint_sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8", "parent_gpus": [0, 1], "parent_job_path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/job.json", "parent_job_sha256": "de1175fbef53c582bf20053f11f9265d7b7900aff288be30a88cae621ed60d1d", "parent_recipe_sha256": "e575fd7b28e88676224b3a91fd697fea0e14eefdb449b7d2be8c802038d6ce7b", "parent_step": 20000, "rng": "parent-rank-modulo", "scheduler": "constant", "scheduler_policy": "explicit-new-phase", "storage": "correction-v1", "topology_policy": "elastic-cursor-v1", "training_state_sha256": {"dataset_state_rank0.json": "869933b4d70250ea37849c343c7765f95fc7f2ebe7cdeb0e318d837a3660fec5", "dataset_state_rank1.json": "376b658e579b77a8f8990c1487a4a6141093d2958444e9509990a7fe68062664", "optimizer.pt": "58a5e90de764a249939849c1b22d3d1b627e8ef5e8d441c72cf47091eacdfa91", "rng_state_0.pth": "3d4243dd2375af3135ceba63154b0a5eb2389ef0b50a32b3aa4d4607797937af", "rng_state_1.pth": "2eddac62fb389280b2f968fb389b2f020ab611a61dfccd6ee5e86c05eb9e3a59", "scheduler.pt": "7fa802a80def971b73ec74284a6aa44d0b2ea101bd38ed41a3b1c1a0b4001f00", "trainer_state.json": "02b89cb8b1ac298fcdd29881b3a0cf39c65c3eab629deb0aaa69efa7f051e5a1"}, "warmup_ratio": 0}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8"} |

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
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 8, "gradient_accumulation_steps": 8, "learning_rate": 1e-05, "max_steps": 40000, "num_shards_per_epoch": 100000, "save_steps": 5000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 9 |
| global_batch_size | 8 |
| gpus | [3] |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 1e-05 |
| max_steps | 40000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.0 / N1.7：通用GR00T N1.7独立重训，Task40全量随机采样，20000步 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train009 |
| sampling_mode | global_random |
| sampling_phase | 0 |
| save_steps | 5000 |
| seed | 42 |
| shard_size | 1024 |
| state_dropout_prob | 0.2 |
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "constant", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 0, "tf32": true, "use_ddp": false} |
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
| records | 0 |
| first_step | 未记录 |
| last_step | 未记录 |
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

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](events/e6c5884071ca4440de23-a379abe58a78/MANIFEST.json)
- [工作台原始快照](events/e6c5884071ca4440de23-a379abe58a78/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](events/e6c5884071ca4440de23-a379abe58a78/recorded/logs/train.log)
