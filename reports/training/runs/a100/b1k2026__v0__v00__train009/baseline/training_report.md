# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | b1k2026__v0__v00__train009 |
| device | a100 |
| arm | baseline |
| status | complete |
| step | 20000 |
| 目标步数 | 20000 |
| 归档事件 | ce0f8e1951ff49ea9933-ec32eea96e92 |
| 归档时间 | 2026-12-02T07:48:47.980357+00:00 |
| 训练备注 | V0.0 / N1.7：通用GR00T N1.7独立重训，Task40全量随机采样，20000步 |
| 源码摘要 | 1833eeaf8d8a9a4630c87779eede4f32381a38c1776d92897b5d4be16d434585 |
| 初始权重/续训 | {"initialization": "independent generic base; optimizer/scheduler reset", "path": "/nvme3/models/GR00T-N1.7-3B-b1k2026", "sha256": "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d"} |

## 2. 实际训练配置

配置来源：["job.json", "effective_config.yaml"]

| 参数 | 值 |
| --- | --- |
| accept_preflight | b1k2026__v0__v00__train009__preflight001 |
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
| finetune | {"dataloader_num_workers": 0, "episode_sampling_rate": 0.1, "global_batch_size": 16, "gradient_accumulation_steps": 4, "learning_rate": 0.0001, "max_steps": 20000, "num_shards_per_epoch": 100000, "save_steps": 5000, "shard_size": 1024, "state_dropout_prob": 0.2, "tune_diffusion_model": true, "tune_llm": false, "tune_projector": true, "tune_visual": false, "warmup_ratio": 0.05, "weight_decay": 1e-05} |
| formal_training_number | 9 |
| global_batch_size | 16 |
| gpus | [0, 1] |
| gradient_accumulation_steps | 4 |
| gradient_checkpointing | True |
| initiator | agent |
| learning_rate | 0.0001 |
| max_steps | 20000 |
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
| training | {"bf16": true, "eval_strategy": "no", "fp16": false, "logging_steps": 10, "lr_scheduler_type": "cosine", "max_grad_norm": 1.0, "optim": "adamw_torch_fused", "save_only_model": false, "save_total_limit": 5, "tf32": true, "use_ddp": true} |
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
| records | 20000 |
| first_step | 1 |
| last_step | 20000 |
| duplicate_steps | 0 |
| nonincreasing_transitions | 0 |
| interior_missing_steps | 0 |
| incomplete_tail_records | 0 |
| finite_loss | 20000 |
| loss_first100 | 1.058925 |
| loss_last100 | 0.01416362 |
| loss_min | 0.0075709966 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.29995397 | 0 | 9.99e-05 | 1.1043061 | 0.44227078 | 0.30442644 | 0.2568454 | 0.26434619 | 0.26456279 | 0.44151922 |
| 1001–2000 | 1000 | 0.059463906 | 0.0001 | 9.9319425e-05 | 0.57060021 | 0.14993608 | 0.055844184 | 0.036327208 | 0.042653309 | 0.031296561 | 0.1103247 |
| 2001–3000 | 1000 | 0.046854973 | 9.9318065e-05 | 9.7293546e-05 | 0.43339579 | 0.12865303 | 0.043132224 | 0.026096201 | 0.031792402 | 0.020722224 | 0.093233949 |
| 3001–4000 | 1000 | 0.042742739 | 9.7290862e-05 | 9.3977622e-05 | 0.38071568 | 0.12240464 | 0.038220533 | 0.023058426 | 0.028609667 | 0.01813595 | 0.083174336 |
| 4001–5000 | 1000 | 0.038517259 | 9.3973688e-05 | 8.9462103e-05 | 0.34237942 | 0.11534209 | 0.033491885 | 0.019615071 | 0.024980501 | 0.015032409 | 0.078701744 |
| 5001–6000 | 1000 | 0.032944601 | 8.9457025e-05 | 8.3870161e-05 | 0.30583425 | 0.10607271 | 0.028365543 | 0.015139885 | 0.020247374 | 0.010551567 | 0.067783142 |
| 6001–7000 | 1000 | 0.028976022 | 8.3864079e-05 | 7.7354329e-05 | 0.27546787 | 0.099749967 | 0.024013184 | 0.011932375 | 0.017157415 | 0.0074684047 | 0.060048937 |
| 7001–8000 | 1000 | 0.027053035 | 7.7347408e-05 | 7.0092342e-05 | 0.25825821 | 0.095720218 | 0.021492673 | 0.01066529 | 0.015580944 | 0.0063892575 | 0.058975568 |
| 8001–9000 | 1000 | 0.024808215 | 7.0084771e-05 | 6.2282289e-05 | 0.24291371 | 0.08989242 | 0.019888147 | 0.0093143358 | 0.014246351 | 0.00519357 | 0.051240726 |
| 9001–10000 | 1000 | 0.023856432 | 6.2274274e-05 | 5.4137206e-05 | 0.23090204 | 0.087547705 | 0.018581358 | 0.0088625644 | 0.013500946 | 0.0047452246 | 0.0504396 |
| 10001–11000 | 1000 | 0.02182679 | 5.4128967e-05 | 4.5879272e-05 | 0.21823451 | 0.083187293 | 0.016848086 | 0.0075585213 | 0.011959316 | 0.0037567326 | 0.044680356 |
| 11001–12000 | 1000 | 0.020928496 | 4.5871033e-05 | 3.773374e-05 | 0.20665849 | 0.080544093 | 0.015196781 | 0.0072577877 | 0.01151326 | 0.0034516192 | 0.04408706 |
| 12001–13000 | 1000 | 0.019518546 | 3.7725726e-05 | 2.99228e-05 | 0.20048553 | 0.076807982 | 0.013626774 | 0.0064076077 | 0.010698092 | 0.0027980123 | 0.041457608 |
| 13001–14000 | 1000 | 0.018667503 | 2.9915229e-05 | 2.2659514e-05 | 0.18920589 | 0.075238721 | 0.013119018 | 0.0060811609 | 0.010208269 | 0.0025106701 | 0.034623658 |
| 14001–15000 | 1000 | 0.017365544 | 2.2652592e-05 | 1.6142004e-05 | 0.17654783 | 0.070693611 | 0.011648986 | 0.0053597542 | 0.0094167953 | 0.0020396305 | 0.035255267 |
| 15001–16000 | 1000 | 0.016569276 | 1.6135921e-05 | 1.0548053e-05 | 0.1681447 | 0.069409886 | 0.010812556 | 0.0049592431 | 0.0088372919 | 0.0018225502 | 0.031215169 |
| 16001–17000 | 1000 | 0.015723302 | 1.0542975e-05 | 6.0302479e-06 | 0.15666297 | 0.066911243 | 0.0097060499 | 0.0046088768 | 0.0084559626 | 0.0014444368 | 0.029179702 |
| 17001–18000 | 1000 | 0.015440875 | 6.0263124e-06 | 2.711823e-06 | 0.1457307 | 0.065569186 | 0.0093916691 | 0.0045687355 | 0.0084038537 | 0.0012881832 | 0.02876959 |
| 18001–19000 | 1000 | 0.014806704 | 2.7091379e-06 | 6.8329626e-07 | 0.13432604 | 0.063761325 | 0.00886842 | 0.0042275281 | 0.0079671858 | 0.0012226657 | 0.027210865 |
| 19001–20000 | 1000 | 0.014643951 | 6.8193483e-07 | 6.8349061e-13 | 0.12730195 | 0.063586817 | 0.008796421 | 0.0040358292 | 0.0078039798 | 0.0011333802 | 0.026852692 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| unrecorded | 20000 | 0.040033107 |

### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）

来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。

| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |
| --- | ---: | ---: | --- |
| 1–1000 | 100 | 0.299951 | True |
| 1001–2000 | 100 | 0.059464 | True |
| 2001–3000 | 100 | 0.046852 | True |
| 3001–4000 | 100 | 0.042742 | True |
| 4001–5000 | 100 | 0.03852 | True |
| 5001–6000 | 100 | 0.032944 | True |
| 6001–7000 | 100 | 0.028979 | True |
| 7001–8000 | 100 | 0.027054 | True |
| 8001–9000 | 100 | 0.024808 | True |
| 9001–10000 | 100 | 0.023861 | True |
| 10001–11000 | 100 | 0.021829 | True |
| 11001–12000 | 100 | 0.02093 | True |
| 12001–13000 | 100 | 0.019517 | True |
| 13001–14000 | 100 | 0.018663 | True |
| 14001–15000 | 100 | 0.017363 | True |
| 15001–16000 | 100 | 0.016565 | True |
| 16001–17000 | 100 | 0.015718 | True |
| 17001–18000 | 100 | 0.01544 | True |
| 18001–19000 | 100 | 0.014806 | True |
| 19001–20000 | 100 | 0.014644 | True |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 20000 | 0.012217149 | 100 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cuda_peak_bytes | 20000 | 0 | 4.3417882e+10 | 38527934976 | 43418126336 |
| flow_loss.base | 20000 | 0 | 0.10766499 | 0.031683015 | 1.2662491 |
| flow_loss.left_arm | 20000 | 0 | 0.02364609 | 0.00078962567 | 1.0691536 |
| flow_loss.left_gripper | 20000 | 0 | 0.020278292 | 0.00047271764 | 1.1681879 |
| flow_loss.right_arm | 20000 | 0 | 0.028418955 | 0.0016504094 | 1.1146778 |
| flow_loss.right_gripper | 20000 | 0 | 0.071938695 | 0.0013165519 | 2.1905361 |
| flow_loss.torso | 20000 | 0 | 0.035273547 | 0.0016558588 | 1.1023354 |
| flow_loss.total | 20000 | 0 | 0.040033107 | 0.0075709966 | 1.131197 |
| global_gradient_norm | 20000 | 0 | 0.2934036 | 0.060934469 | 2.6141658 |
| gradient_norms.action_head.action_decoder.layer1.W | 20000 | 0 | 0.078672916 | 0.015147407 | 0.47460023 |
| gradient_norms.action_head.action_encoder.W1.W | 20000 | 0 | 0.02193534 | 0.0014293802 | 0.11014216 |
| gradient_norms.action_head.model.timestep_encoder.timestep_embedder.linear_1.weight | 20000 | 0 | 0.0084553968 | 0.002029425 | 0.038506407 |
| gradient_norms.action_head.position_embedding.weight | 20000 | 0 | 0.0028090397 | 7.6614437e-05 | 0.052976675 |
| gradient_norms.action_head.state_encoder.layer1.W | 20000 | 0 | 0.017072221 | 6.3354259e-05 | 0.12029602 |
| gradient_norms.action_head.vl_self_attention.transformer_blocks.0.norm1.weight | 20000 | 0 | 0.00072004659 | 2.6644981e-05 | 0.0096485699 |
| gradient_norms.action_head.vlln.weight | 20000 | 0 | 0.00096676946 | 0.00021026532 | 0.0082831113 |
| lr | 20000 | 0 | 5e-05 | 0 | 0.0001 |
| lr_used | 20000 | 0 | 5e-05 | 0 | 0.0001 |
| samples_per_second | 20000 | 0 | 42.668475 | 0.67411504 | 52.654327 |
| step_seconds | 20000 | 0 | 2.1770615 | 1.219779 | 95.042457 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 20000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step020000/checkpoint |
| 15000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step015000/checkpoint |
| 10000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step010000/checkpoint |
| 5000 | /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/step005000/checkpoint |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）


### N1.7 原生闭环（按确切 checkpoint 归档）

| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |
| --- | --- | --- | ---: | ---: | ---: |
| b1k2026__v0__v00__train009__step020000 | 719827d55006 | complete | 7 | 0 | 0 |
| b1k2026__v0__v00__train009__step015000 | 0ddde8cb47b9 | paused | 2 | 0 | 0 |
| b1k2026__v0__v00__train009__step025000 | 9fa746a2d250 | failed | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step020000 | ce825e6e0099 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train009__step030000 | f16ea76cebe4 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step010000 | 292e45aef146 | paused | 0 | 0 | 未记录 |
| b1k2026__v0__v00__train009__step020000 | 92da5a9da8d5 | complete | 5 | 0 | 0 |
| b1k2026__v0__v00__train009__step005000 | 8598f100e5ef | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step015000 | cc8ffcfea040 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step020000 | 7e25517e0311 | complete | 10 | 3 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train009__step020000 | b0ded3c75cd8 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |
| b1k2026__v0__v00__train009__step025000 | 909d51312231 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step030000 | c24833597ad6 | complete | 10 | 0 | 0 |
| b1k2026__v0__v00__train009__step020000 | 4f069ed91379 | complete | 10 | 0 | 不适用（阶段诊断（非完整任务成绩）） |

作业 ce825e6e0099，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 7e25517e0311，阶段诊断（非完整任务成绩）：成功 3/10 有效；无效 0；未到达 0。


作业 b0ded3c75cd8，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


作业 4f069ed91379，阶段诊断（非完整任务成绩）：成功 0/10 有效；无效 0；未到达 0。


固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。

## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009/baseline/events/ce0f8e1951ff49ea9933-ec32eea96e92/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/b1k2026__v0__v00__train009/baseline/events/ce0f8e1951ff49ea9933-ec32eea96e92/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/train.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/b1k2026__v0__v00__train009/baseline/events/ce0f8e1951ff49ea9933-ec32eea96e92/recorded/logs/train.log)
