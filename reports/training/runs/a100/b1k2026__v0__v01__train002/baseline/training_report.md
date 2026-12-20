# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v01__train002 |
| device | a100 |
| arm | baseline |
| status | paused |
| step | 1770 |
| 目标步数 | 20000 |
| 归档事件 | 51f673f9c9bddc8b34b5-d3dd94a41944 |
| 归档时间 | 2026-12-08T02:33:26.297157+00:00 |
| 训练备注 | V0.1 / 原通用N1.7：仅阶段global_random采样对照，独立同base初始化20k |
| 源码摘要 | f90ba55579cfcb585d99c3a4b3e509eb0df55429533942128ddaa3bcdb02f3be |
| 初始权重/续训 | {"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v01__train002__preflight001 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| calibration_decision | {"path": "/nvme3/projects/memory_vla/outputs/artifact-ce29796dbd99dba7e688c2fe/calibration-decision-v098.json", "sha256": "c205eb09ea0c4006b62524687e2bddfae19fed66d1efa377f7de929caa914c4f"} |
| checkpoint_steps | [4000, 6000, 12000, 20000] |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | False |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 1e-05, "max_steps": 20000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0, "weight_decay": 1e-05} |
| formal_training_number | 2 |
| geometry_acceptance | {"inputs": {"path": "/nvme3/projects/memory_vla/outputs/geometry-v088-inputs-a02/receipt.json", "sha256": "bffa9d44d2fb7e13f1ebf7e597483d3870a584ba8d1acc1ba69f547721f83749"}, "model": {"path": "/nvme3/projects/memory_vla/outputs/geometry-v088-model-a04/receipt.json", "sha256": "f1c1095904b319b5a1d3e56336830e1718fadc66e559eff993f7ece8cae47e38"}, "runtime_source": "/nvme3/projects/memory_vla/deployments/b1k2026_snapshots/b2d309eb243ba147f41a71eaa3f6e27bea569024d1acc4921e664b336f74ae84", "train_job": {"path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train008/job.json", "sha256": "a354dfd9a3a02ceef314c2e5fcd83301ceafc5326848de9cad2ad07118a6cf77"}} |
| global_batch_size | 16 |
| gpus | [2, 3] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| kinematic_geometry | {"overlay": "/nvme3/projects/memory_vla/outputs/geometry-v087-native-c3d2300", "reference": {"path": "/nvme3/projects/memory_vla/outputs/artifact-93a57250ac2dff277e971e07/geometry-manifest.json", "sha256": "d5e06dfcf29bfb7c0adf7ef966710375354b3ac9c62ef320b13ca33610b72f5e"}} |
| learning_rate | 1e-05 |
| max_steps | 20000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | V0.1 / 原通用N1.7：仅阶段global_random采样对照，独立同base初始化20k |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v01__train002 |
| sampling_mode | global_random |
| sampling_phase | 0 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| stage_selection | {"execution": "continuous", "language": "task", "registry_sha256": "ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0", "stage_ids": ["task040_1967bff4ce71"]} |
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
| version | V_0_1 |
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
| records | 1770 |
| first_step | 1 |
| last_step | 1770 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 1770 |
| loss_first100 | 1.0186309 |
| loss_last100 | 0.052893719 |
| loss_min | 0.028909532 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.32245207 | 1e-05 | 1e-05 | 1.5574882 | 0.47302195 | 0.33604023 | 0.26172906 | 0.29876659 | 0.28431936 | 0.44538184 |
| 1001–2000 | 770 | 0.059689536 | 1e-05 | 1e-05 | 1.3610558 | 0.11389644 | 0.066283678 | 0.036293539 | 0.050256474 | 0.036774502 | 0.1234107 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 1770 | 0.20814294 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 100 | 0.322451 | True |
| 1001–2000 | 77 | 0.059692208 | False |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 1770 | 0 | 4.3503219e+10 | 38562391552 | 43506012160 |
| flow_loss.base | 1770 | 0 | 0.31679221 | 0.058774648 | 1.1420863 |
| flow_loss.left_arm | 1770 | 0 | 0.16365824 | 0.013593732 | 1.0659632 |
| flow_loss.left_gripper | 1770 | 0 | 0.17663035 | 0.012446937 | 1.1599353 |
| flow_loss.right_arm | 1770 | 0 | 0.19065767 | 0.021050978 | 1.1064455 |
| flow_loss.right_gripper | 1770 | 0 | 0.3053153 | 0.035311993 | 2.1679392 |
| flow_loss.torso | 1770 | 0 | 0.21868851 | 0.030141222 | 1.0911583 |
| flow_loss.total | 1770 | 0 | 0.20814294 | 0.028909532 | 1.0912896 |
| global_gradient_norm | 1770 | 0 | 1.4720346 | 0.15427198 | 2.6365895 |
| gradient_norms.action_head.action_decoder.layer1.W | 1770 | 0 | 0.3000762 | 0.066201933 | 0.45927584 |
| gradient_norms.action_head.action_encoder.W1.W | 1770 | 0 | 0.045089079 | 0.0014756438 | 0.10395438 |
| gradient_norms.action_head.kinematic_spatial.node_in.weight | 1769 | 1 | 0.0010664525 | 3.745258e-06 | 0.0038510214 |
| gradient_norms.action_head.kinematic_spatial.out.weight | 1 | 1769 | 0.12428387 | 0.12428387 | 0.12428387 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 1770 | 0 | 0.01728742 | 0.005384794 | 0.037848368 |
| gradient_norms.action_head.position_embedding.weight | 1770 | 0 | 0.030835434 | 0.00046064597 | 0.061067544 |
| gradient_norms.action_head.state_encoder.layer1.W | 1770 | 0 | 0.021768817 | 0.0001804429 | 0.085366569 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 1770 | 0 | 0.0017210777 | 7.7160839e-05 | 0.0070103873 |
| gradient_norms.action_head.vlln.weight | 1770 | 0 | 0.0034153945 | 0.00028756959 | 0.0084011536 |
| lr | 1770 | 0 | 1e-05 | 1e-05 | 1e-05 |
| lr_used | 1770 | 0 | 1e-05 | 1e-05 | 1e-05 |
| samples_per_second | 1770 | 0 | 42.677157 | 0.66134658 | 47.736159 |
| step_seconds | 1770 | 0 | 2.3331999 | 1.3395693 | 96.113833 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 1770 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train002/step001770/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v01__train002/baseline/events/51f673f9c9bddc8b34b5-d3dd94a41944/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v01__train002/baseline/events/51f673f9c9bddc8b34b5-d3dd94a41944/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v01__train002/baseline/events/51f673f9c9bddc8b34b5-d3dd94a41944/recorded/logs/train.log)
