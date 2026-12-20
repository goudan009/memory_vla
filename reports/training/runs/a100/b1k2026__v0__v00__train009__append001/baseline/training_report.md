# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train009__append001 |
| device | a100 |
| arm | baseline |
| status | paused |
| step | 33766 |
| 目标步数 | 40000 |
| 归档事件 | 0968e8ec4c98eab8c6fc-f6a4e271a395 |
| 归档时间 | 2026-12-02T18:05:29.339238+00:00 |
| 训练备注 | Train009 append001：沿用原配方，从20000追加到40000步，保留Adam/RNG/采样游标 |
| 源码摘要 | 472d8dec2245cfb4580de1137555b9821522dafc999a4321bcf6b64e9b4a1b16 |
| 初始权重/续训 | {"initialization": "additive phase; optimizer/RNG/cursor retained; explicit new scheduler", "lineage": {"additional_steps": 20000, "batch": {"accumulation": 4, "effective": 64, "microbatch": 8, "world_size": 2}, "checkpoint_policy": {"interval": 5000, "mode": "interval"}, "dataset_cursor": "retain", "gpus": [0, 1], "learning_rate": 0.0001, "optimizer": "retain", "parent_batch": {"accumulation": 4, "effective": 64, "microbatch": 8, "world_size": 2}, "parent_checkpoint": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "parent_checkpoint_sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8", "parent_gpus": [0, 1], "parent_recipe_sha256": "e575fd7b28e88676224b3a91fd697fea0e14eefdb449b7d2be8c802038d6ce7b", "parent_step": 20000, "rng": "retain", "scheduler": "cosine", "scheduler_policy": "explicit-new-phase", "training_state_sha256": {"dataset_state_rank0.json": "869933b4d70250ea37849c343c7765f95fc7f2ebe7cdeb0e318d837a3660fec5", "dataset_state_rank1.json": "376b658e579b77a8f8990c1487a4a6141093d2958444e9509990a7fe68062664", "optimizer.pt": "58a5e90de764a249939849c1b22d3d1b627e8ef5e8d441c72cf47091eacdfa91", "rng_state_0.pth": "3d4243dd2375af3135ceba63154b0a5eb2389ef0b50a32b3aa4d4607797937af", "rng_state_1.pth": "2eddac62fb389280b2f968fb389b2f020ab611a61dfccd6ee5e86c05eb9e3a59", "scheduler.pt": "7fa802a80def971b73ec74284a6aa44d0b2ea101bd38ed41a3b1c1a0b4001f00", "trainer_state.json": "02b89cb8b1ac298fcdd29881b3a0cf39c65c3eab629deb0aaa69efa7f051e5a1"}, "warmup_ratio": 0.05}, "path": "/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint", "sha256": "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8"} |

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
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 0.0001, "max_steps": 40000, "num_shards_per_epoch": 100000, "save_steps": 5000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 9 |
| global_batch_size | 16 |
| gpus | [0, 1] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 40000 |
| microbatch | 8 |
| minimum_free_mib | 44000 |
| notes | Train009 append001：沿用原配方，从20000追加到40000步，保留Adam/RNG/采样游标 |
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
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 0, "tf32": true, "use_ddp": true} |
| training.bf16 | True |
| training.eval_strategy | no |
| training.fp16 | False |
| training.logging_steps | 10 |
| training.lr_scheduler_type | cosine |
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
| records | 13766 |
| first_step | 20001 |
| last_step | 33766 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 13766 |
| loss_first100 | 0.014564642 |
| loss_last100 | 0.015583086 |
| loss_min | 0.0081032634 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20001–21000 | 1000 | 0.020426822 | 0 | 9.99e-05 | 0.2404935 | 0.077678561 | 0.014604513 | 0.0074669481 | 0.011268612 | 0.0037102648 | 0.043503977 |
| 21001–22000 | 1000 | 0.025902831 | 0.0001 | 9.9319425e-05 | 0.25659036 | 0.092143083 | 0.020050376 | 0.0099884595 | 0.014788415 | 0.00542404 | 0.0602722 |
| 22001–23000 | 1000 | 0.024875937 | 9.9318065e-05 | 9.7293546e-05 | 0.23242006 | 0.090161647 | 0.019052892 | 0.0093725904 | 0.014053531 | 0.0052157814 | 0.056251402 |
| 23001–24000 | 1000 | 0.024578536 | 9.7290862e-05 | 9.3977622e-05 | 0.22225063 | 0.089603981 | 0.019035302 | 0.0093545325 | 0.013760963 | 0.0049269291 | 0.05361778 |
| 24001–25000 | 1000 | 0.023034834 | 9.3973688e-05 | 8.9462103e-05 | 0.20553432 | 0.086038925 | 0.017444588 | 0.0082450572 | 0.012814577 | 0.0041453283 | 0.050343295 |
| 25001–26000 | 1000 | 0.022470603 | 8.9457025e-05 | 8.3870161e-05 | 0.20097705 | 0.084921696 | 0.017013679 | 0.007845538 | 0.012453841 | 0.0038627873 | 0.048045626 |
| 26001–27000 | 1000 | 0.021766228 | 8.3864079e-05 | 7.7354329e-05 | 0.19100834 | 0.082760403 | 0.01630916 | 0.0075652464 | 0.012091358 | 0.0036238998 | 0.045885275 |
| 27001–28000 | 1000 | 0.020942418 | 7.7347408e-05 | 7.0092342e-05 | 0.18131081 | 0.081143705 | 0.015133597 | 0.007074012 | 0.011468386 | 0.0032967834 | 0.044616541 |
| 28001–29000 | 1000 | 0.019479427 | 7.0084771e-05 | 6.2282289e-05 | 0.1701472 | 0.07759448 | 0.013846011 | 0.0062905496 | 0.010481169 | 0.002913542 | 0.039543758 |
| 29001–30000 | 1000 | 0.018845397 | 6.2274274e-05 | 5.4137206e-05 | 0.16236345 | 0.074859778 | 0.013185163 | 0.0060895319 | 0.010121065 | 0.0025870761 | 0.04006289 |
| 30001–31000 | 1000 | 0.018419507 | 5.4128967e-05 | 4.5879272e-05 | 0.15940819 | 0.073747862 | 0.012612594 | 0.0060430311 | 0.010045378 | 0.0027854763 | 0.036550365 |
| 31001–32000 | 1000 | 0.017204986 | 4.5871033e-05 | 3.773374e-05 | 0.1502212 | 0.071287019 | 0.01129931 | 0.0053077163 | 0.0092817291 | 0.0020708593 | 0.032459398 |
| 32001–33000 | 1000 | 0.016631227 | 3.7725726e-05 | 2.99228e-05 | 0.14449862 | 0.069622013 | 0.010456595 | 0.0050298695 | 0.0087475141 | 0.0017297917 | 0.033654318 |
| 33001–34000 | 766 | 0.015905018 | 2.9915229e-05 | 2.4299295e-05 | 0.13669039 | 0.066662306 | 0.0099599844 | 0.0047976848 | 0.0084325721 | 0.0016662909 | 0.03171047 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 13766 | 0.020831178 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 20001–21000 | 100 | 0.020425 | True |
| 21001–22000 | 100 | 0.025902 | True |
| 22001–23000 | 100 | 0.024872 | True |
| 23001–24000 | 100 | 0.024581 | True |
| 24001–25000 | 100 | 0.023037 | True |
| 25001–26000 | 100 | 0.02247 | True |
| 26001–27000 | 100 | 0.021772 | True |
| 27001–28000 | 100 | 0.020941 | True |
| 28001–29000 | 100 | 0.019479 | True |
| 29001–30000 | 100 | 0.018842 | True |
| 30001–31000 | 100 | 0.018417 | True |
| 31001–32000 | 100 | 0.017205 | True |
| 32001–33000 | 100 | 0.01663 | True |
| 33001–34000 | 76 | 0.015915789 | False |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 13766 | 0 | 4.3427844e+10 | 43427843584 | 43427843584 |
| flow_loss.base | 13766 | 0 | 0.080097812 | 0.033820228 | 0.18643433 |
| flow_loss.left_arm | 13766 | 0 | 0.0072169192 | 0.00093139871 | 0.046543017 |
| flow_loss.left_gripper | 13766 | 0 | 0.0034555382 | 0.00056334276 | 0.049873421 |
| flow_loss.right_arm | 13766 | 0 | 0.011465632 | 0.00235041 | 0.050988883 |
| flow_loss.right_gripper | 13766 | 0 | 0.04424648 | 0.0019974704 | 0.33911213 |
| flow_loss.torso | 13766 | 0 | 0.015085946 | 0.0019703653 | 0.076654064 |
| flow_loss.total | 13766 | 0 | 0.020831178 | 0.0081032634 | 0.070130348 |
| global_gradient_norm | 13766 | 0 | 0.19046408 | 0.070928916 | 0.49908882 |
| gradient_norms.action_head.action_decoder.layer1.W | 13766 | 0 | 0.03495411 | 0.01465081 | 0.089897878 |
| gradient_norms.action_head.action_encoder.W1.W | 13766 | 0 | 0.015331271 | 0.0058137444 | 0.067924403 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 13766 | 0 | 0.0088914833 | 0.0019410438 | 0.073070638 |
| gradient_norms.action_head.position_embedding.weight | 13766 | 0 | 0.00051017046 | 7.3105781e-05 | 0.0083250999 |
| gradient_norms.action_head.state_encoder.layer1.W | 13766 | 0 | 0.015254735 | 0.004404021 | 0.3046385 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 13766 | 0 | 0.00072614722 | 3.8993792e-05 | 0.0075910962 |
| gradient_norms.action_head.vlln.weight | 13766 | 0 | 0.00078602348 | 0.00027216217 | 0.0087404931 |
| lr | 13766 | 0 | 6.8841699e-05 | 1e-07 | 0.0001 |
| lr_used | 13766 | 0 | 6.8839934e-05 | 0 | 0.0001 |
| samples_per_second | 13766 | 0 | 42.109312 | 0.57393812 | 49.219021 |
| step_seconds | 13766 | 0 | 2.1580513 | 1.3006966 | 111.87429 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 33766 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/append001/step033766/checkpoint |
| 30000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/append001/step030000/checkpoint |
| 25000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/append001/step025000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |

固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009__append001/baseline/events/0968e8ec4c98eab8c6fc-f6a4e271a395/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009__append001/baseline/events/0968e8ec4c98eab8c6fc-f6a4e271a395/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v00__train009__append001/baseline/events/0968e8ec4c98eab8c6fc-f6a4e271a395/recorded/logs/train.log)
