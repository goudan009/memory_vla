# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train006 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 6000 |
| 目标步数 | 6000 |
| 归档事件 | 1b743d3f97a727d4a52f-eb50c5f8c506 |
| 归档时间 | 2026-12-01T12:52:04.592038+00:00 |
| 训练备注 | V0.0 / N1.7：仅训练开门阶段，验证精准操作能否独立学会 |
| 源码摘要 | d3cde638b33fdd4e3c3e5d36f05f062ef3b16963116aaac4c4b3a1b808d528f9 |
| 初始权重/续训 | {"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train006__preflight002 |
| base_checkpoint | /nvme3/models/GR00T-N1.7-3B-b1k2026 |
| base_sha256 | 6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d |
| benchmark | b1k2026 |
| cleanup_preflight | False |
| data_manifest | /nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json |
| dataloader_num_workers | 0 |
| decode_only_used_frames | True |
| effective_batch | 64 |
| engineering_only | False |
| enqueue | True |
| episode_sampling_rate | 0.1 |
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 8, "gradient_accumulation_steps": 8, "learning_rate": 0.0001, "max_steps": 6000, "num_shards_per_epoch": 100000, "save_steps": 2000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 6 |
| global_batch_size | 8 |
| gpus | [1] |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 6000 |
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
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": false} |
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
| training.use_ddp | False |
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
| loss_first100 | 1.0025057 |
| loss_last100 | 0.020036998 |
| loss_min | 0.013590348 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.20036658 | 0 | 9.6335067e-05 | 0.78881575 | 0.30609674 | 0.19206378 | 0.16305023 | 0.17818006 | 0.16674124 | 0.36653274 |
| 1001–2000 | 1000 | 0.042650205 | 9.6324703e-05 | 7.9633963e-05 | 0.48336695 | 0.10553937 | 0.03346131 | 0.021339699 | 0.033032958 | 0.020492418 | 0.12939034 |
| 2001–3000 | 1000 | 0.035362383 | 7.9611763e-05 | 5.415643e-05 | 0.38900345 | 0.09344137 | 0.026175036 | 0.01644118 | 0.026702057 | 0.016121634 | 0.11018627 |
| 3001–4000 | 1000 | 0.029529712 | 5.4128967e-05 | 2.7447924e-05 | 0.32762306 | 0.083085456 | 0.020644904 | 0.012719436 | 0.022169715 | 0.012219619 | 0.090903709 |
| 4001–5000 | 1000 | 0.02412471 | 2.7423332e-05 | 7.4184673e-06 | 0.27108755 | 0.071641974 | 0.015492279 | 0.0094648867 | 0.018179427 | 0.0088851513 | 0.075577941 |
| 5001–6000 | 1000 | 0.020588725 | 7.4040296e-06 | 7.5943399e-12 | 0.19471576 | 0.066498259 | 0.012222841 | 0.0072872783 | 0.014924546 | 0.0067630134 | 0.062908749 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 6000 | 0.058770386 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 100 | 0.200372 | True |
| 1001–2000 | 100 | 0.042652 | True |
| 2001–3000 | 100 | 0.035359 | True |
| 3001–4000 | 100 | 0.029527 | True |
| 4001–5000 | 100 | 0.024127 | True |
| 5001–6000 | 100 | 0.020586 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 2000 | 0.020138661 | 100 |
| 4000 | 0.014474399 | 100 |
| 6000 | 0.011554306 | 100 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 6000 | 0 | 3.6936281e+10 | 32050391040 | 36937095680 |
| flow_loss.base | 6000 | 0 | 0.12105053 | 0.03625379 | 1.1328223 |
| flow_loss.left_arm | 6000 | 0 | 0.038383784 | 0.0047932783 | 1.0459154 |
| flow_loss.left_gripper | 6000 | 0 | 0.038537179 | 0.0043592127 | 1.0870788 |
| flow_loss.right_arm | 6000 | 0 | 0.048864794 | 0.007078869 | 1.0668844 |
| flow_loss.right_gripper | 6000 | 0 | 0.13924996 | 0.007592605 | 2.2154093 |
| flow_loss.torso | 6000 | 0 | 0.050010026 | 0.0064611128 | 1.0941697 |
| flow_loss.total | 6000 | 0 | 0.058770386 | 0.013590348 | 1.0968852 |
| global_gradient_norm | 6000 | 0 | 0.40910209 | 0.093799084 | 2.1557543 |
| gradient_norms.action_head.action_decoder.layer1.W | 6000 | 0 | 0.13275327 | 0.026671063 | 0.46098015 |
| gradient_norms.action_head.action_encoder.W1.W | 6000 | 0 | 0.029710374 | 0.001264515 | 0.095043503 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 6000 | 0 | 0.0091672018 | 0.0029646168 | 0.038271375 |
| gradient_norms.action_head.position_embedding.weight | 6000 | 0 | 0.0061640102 | 0.00041393566 | 0.052803803 |
| gradient_norms.action_head.state_encoder.layer1.W | 6000 | 0 | 0.016895929 | 4.3506243e-05 | 0.08095517 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 6000 | 0 | 0.00073139775 | 5.0911967e-05 | 0.0084369406 |
| gradient_norms.action_head.vlln.weight | 6000 | 0 | 0.001238363 | 0.00020521865 | 0.0093655353 |
| lr | 6000 | 0 | 5e-05 | 0 | 0.0001 |
| lr_used | 6000 | 0 | 5e-05 | 0 | 0.0001 |
| samples_per_second | 6000 | 0 | 24.286801 | 0.80700031 | 28.10607 |
| step_seconds | 6000 | 0 | 3.2459851 | 2.2770882 | 79.306041 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 6000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step006000/checkpoint |
| 4000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step004000/checkpoint |
| 2000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train006/step002000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train006__step006000 | 52439c7ad5af | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |

作业 52439c7ad5af，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](events/1b743d3f97a727d4a52f-eb50c5f8c506/MANIFEST.json)
- [工作台原始快照](events/1b743d3f97a727d4a52f-eb50c5f8c506/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](events/1b743d3f97a727d4a52f-eb50c5f8c506/recorded/logs/train.log)
