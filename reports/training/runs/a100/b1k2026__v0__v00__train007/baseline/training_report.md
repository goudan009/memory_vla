# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train007 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 12000 |
| 目标步数 | 12000 |
| 归档事件 | 9a06203ce42ac4470ec4-c16a90938f4d |
| 归档时间 | 2026-12-02T10:05:44.793042+00:00 |
| 训练备注 | Task40末技能专项操作能力对照 |
| 源码摘要 | c7dab3a2bfe2281eb9de5615c0a32ce226d99cc8fa7ef9e04d60e7f301d11f79 |
| 初始权重/续训 | {"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train007__preflight002 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| depends_on | ["b1k2026__v0__v00__train004"] |
| effective_batch | 64 |
| engineering_only | False |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 7 |
| global_batch_size | 16 |
| gpus | [0, 2] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | Task40末技能专项操作能力对照 |
| num_shards_per_epoch | 100000 |
| observation_stride | 1 |
| preflight_only | False |
| run_id | b1k2026__v0__v00__train007 |
| save_steps | 2000 |
| seed | 42 |
| shard_size | 1024 |
| stage_selection | {"execution": "continuous", "language": "task", "registry_sha256": "ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0", "stage_ids": ["task040_b57d225aa65a"]} |
| state_dropout_prob | 0.2 |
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
| records | 12000 |
| first_step | 1 |
| last_step | 12000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 12000 |
| loss_first100 | 1.0268212 |
| loss_last100 | 0.013230518 |
| loss_min | 0.0070349973 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.22111031 | 0 | 9.6335067e-05 | 0.72789392 | 0.29784252 | 0.2106278 | 0.18646621 | 0.2051192 | 0.18529451 | 0.42310598 |
| 1001–2000 | 1000 | 0.046447967 | 9.6324703e-05 | 7.9633963e-05 | 0.46299984 | 0.0973573 | 0.033503365 | 0.026302067 | 0.039309457 | 0.024052903 | 0.1588843 |
| 2001–3000 | 1000 | 0.035797487 | 7.9611763e-05 | 5.415643e-05 | 0.38188666 | 0.079568315 | 0.024657917 | 0.019163636 | 0.030084161 | 0.016981946 | 0.12428906 |
| 3001–4000 | 1000 | 0.029160879 | 5.4128967e-05 | 2.7447924e-05 | 0.3285077 | 0.06803671 | 0.019167513 | 0.014797077 | 0.024635173 | 0.013005656 | 0.10088863 |
| 4001–5000 | 1000 | 0.022631198 | 2.7423332e-05 | 7.4184673e-06 | 0.28012605 | 0.05621144 | 0.013853911 | 0.010766814 | 0.019374242 | 0.0092420256 | 0.076238166 |
| 5001–6000 | 1000 | 0.018236877 | 7.4040296e-06 | 7.5943399e-12 | 0.19783488 | 0.048833227 | 0.010388914 | 0.0078843941 | 0.015643219 | 0.0066050354 | 0.060094502 |
| 6001–7000 | 1000 | 0.018243438 | 1e-05 | 1e-05 | 0.29081518 | 0.048756649 | 0.010189982 | 0.0075961498 | 0.01550843 | 0.0062401185 | 0.064597016 |
| 7001–8000 | 1000 | 0.016921007 | 1e-05 | 1e-05 | 0.29192024 | 0.04669681 | 0.0092525369 | 0.0066974888 | 0.01415018 | 0.0052706934 | 0.060878211 |
| 8001–9000 | 1000 | 0.015683276 | 1e-05 | 1e-05 | 0.28503649 | 0.044413906 | 0.0082473155 | 0.0057113615 | 0.013029869 | 0.0043384646 | 0.058957294 |
| 9001–10000 | 1000 | 0.015296909 | 1e-05 | 1e-05 | 0.29096054 | 0.043081648 | 0.00811802 | 0.0057015367 | 0.012943206 | 0.0044305674 | 0.05516811 |
| 10001–11000 | 1000 | 0.01420861 | 1e-05 | 1e-05 | 0.28026095 | 0.041084144 | 0.0072022835 | 0.0050206553 | 0.011754345 | 0.0037389213 | 0.053572533 |
| 11001–12000 | 1000 | 0.013912961 | 1e-05 | 1e-05 | 0.2779977 | 0.040225997 | 0.0071004912 | 0.0048970801 | 0.011691399 | 0.0036571606 | 0.051141646 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 12000 | 0.03897091 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 100 | 0.221109 | True |
| 1001–2000 | 100 | 0.046448 | True |
| 2001–3000 | 100 | 0.035801 | True |
| 3001–4000 | 100 | 0.029163 | True |
| 4001–5000 | 100 | 0.022629 | True |
| 5001–6000 | 100 | 0.01824 | True |
| 6001–7000 | 100 | 0.018239 | True |
| 7001–8000 | 100 | 0.016924 | True |
| 8001–9000 | 100 | 0.015688 | True |
| 9001–10000 | 100 | 0.015296 | True |
| 10001–11000 | 100 | 0.014208 | True |
| 11001–12000 | 100 | 0.013912 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 2000 | 0.02808677 | 100 |
| 4000 | 0.018961151 | 100 |
| 6000 | 0.01668799 | 100 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 12000 | 0 | 4.3420233e+10 | 38529999360 | 43423256064 |
| flow_loss.base | 12000 | 0 | 0.076009055 | 0.019286477 | 1.1740276 |
| flow_loss.left_arm | 12000 | 0 | 0.025083706 | 0.0018053485 | 1.069205 |
| flow_loss.left_gripper | 12000 | 0 | 0.0235715 | 0.0015116881 | 1.1647577 |
| flow_loss.right_arm | 12000 | 0 | 0.034436906 | 0.0044188803 | 1.1201059 |
| flow_loss.right_gripper | 12000 | 0 | 0.10731795 | 0.0049921281 | 2.165647 |
| flow_loss.torso | 12000 | 0 | 0.030192504 | 0.002662939 | 1.0727479 |
| flow_loss.total | 12000 | 0 | 0.03897091 | 0.0070349973 | 1.1178756 |
| global_gradient_norm | 12000 | 0 | 0.34135334 | 0.086624034 | 2.3564906 |
| gradient_norms.action_head.action_decoder.layer1.W | 12000 | 0 | 0.10400456 | 0.026378326 | 0.44794613 |
| gradient_norms.action_head.action_encoder.W1.W | 12000 | 0 | 0.025991795 | 0.0014118713 | 0.11957184 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 12000 | 0 | 0.0086525251 | 0.0031603866 | 0.038798138 |
| gradient_norms.action_head.position_embedding.weight | 12000 | 0 | 0.0042432257 | 0.00032661358 | 0.054109726 |
| gradient_norms.action_head.state_encoder.layer1.W | 12000 | 0 | 0.012771187 | 7.4450065e-05 | 0.18156224 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 12000 | 0 | 0.00071168782 | 5.2754396e-05 | 0.0087091895 |
| gradient_norms.action_head.vlln.weight | 12000 | 0 | 0.0013066417 | 0.00019522419 | 0.0085482355 |
| lr | 12000 | 0 | 3e-05 | 0 | 0.0001 |
| lr_used | 12000 | 0 | 3e-05 | 0 | 0.0001 |
| samples_per_second | 12000 | 0 | 33.66148 | 0.68483582 | 48.926337 |
| step_seconds | 12000 | 0 | 2.2237484 | 1.3077521 | 93.46109 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 12000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step012000/checkpoint |
| 9000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step009000/checkpoint |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train007/step004000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train007__step006000 | 571fe58ece30 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train007__step012000 | 3b7369b388c5 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train007__step012000 | 3b7369b388c5 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train007__step004000 | c6dc097b96ff | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |

作业 571fe58ece30，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 3b7369b388c5，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 3b7369b388c5，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 c6dc097b96ff，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train007/baseline/events/9a06203ce42ac4470ec4-c16a90938f4d/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train007/baseline/events/9a06203ce42ac4470ec4-c16a90938f4d/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v00__train007/baseline/events/9a06203ce42ac4470ec4-c16a90938f4d/recorded/logs/train.log)
