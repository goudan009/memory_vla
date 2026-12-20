# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | v1__test01__exp12__run005 |
| device | a100 |
| arm | memory_v1 |
| status | completed |
| step | 6000 |
| 目标步数 | 6000 |
| 归档事件 | 64f8be004f1ff4d87546-4697e9ecf571 |
| 归档时间 | 2026-11-30T04:55:43.750043+00:00 |
| 训练备注 | Agent Experiment 12 \| formal FSDP Task40 full fine-tuning \| Output/test_01/experiment_12 |
| 源码摘要 | 2c6303abbb99f97da09cce1b3b0ffabf6a7b83bd1ce91bbb7add76ff02f865fc |
| 初始权重/续训 | {"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k", "label": "官方 GR00T N1.6-BEHAVIOR1k · B1K 微调", "mode": "resume", "optimizer_restored": true, "resume_checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step002000", "resume_record": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/config/web_resume_latest.json", "resume_step": 2000, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/config/ddp.json"} |

## 2. 实际训练配置

配置来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/config/ddp.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-BEHAVIOR1k |
| checkpoint_interval | 2000 |
| dataloader_workers | 2 |
| dataset | /nvme3/data_wyh/datasets/b1k2025_groot_task40_v1_200 |
| disable_early_stopping | False |
| fine_tuning_mode | full |
| freeze_action_dit | False |
| freeze_action_projector | False |
| freeze_action_vlln | False |
| freeze_llm | False |
| freeze_memory | False |
| freeze_vision | False |
| freeze_vision_projector | False |
| frozen_eagle | False |
| global_decisions_max | 128 |
| global_windows_per_step | 8 |
| gpus | 0,1,2,3 |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | True |
| image_augmentation | True |
| learning_rate | 2e-05 |
| llm_last_n_layers | 0 |
| lora_alpha | 32 |
| lora_dropout | 0 |
| lora_rank | 16 |
| lora_targets | llm,action_dit |
| max_grad_norm | 1 |
| memory_cognitive_qk_norm | none |
| memory_cognitive_residual_projection | False |
| memory_cognitive_residual_scope | eos |
| memory_conditioning | openvla |
| memory_length | 16 |
| memory_residual_readout | delta |
| microbatch | 4 |
| optimizer_eps | 1e-08 |
| original_steps | 6000 |
| scheduler | constant |
| seed | 42 |
| sharding | FULL_SHARD |
| steps | 6000 |
| stop_after_step | 未记录 |
| tasks | [40] |
| train_episodes | 200 |
| training_protocol | memoryvla_openvla_b1k_v1 |
| validation_enabled | False |
| validation_episodes | 0 |
| validation_gpu | 未记录 |
| validation_interval | 500 |
| warmup_steps | 0 |
| weight_decay | 0 |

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
| loss_first100 | 0.015162981 |
| loss_last100 | 0.0069884647 |
| loss_min | 0.0034420813 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.010179263 | 2e-05 | 2e-05 | 0.16422096 | 0.045367527 | 0.0042545088 | 0.0015001344 | 0.0048352607 | 0.00058898141 | 0.036065683 |
| 1001–2000 | 1000 | 0.0085100879 | 2e-05 | 2e-05 | 0.1099417 | 0.038586969 | 0.0032014745 | 0.0011725632 | 0.003913194 | 0.00043480243 | 0.031130115 |
| 2001–3000 | 1000 | 0.0079280824 | 2e-05 | 2e-05 | 0.097062369 | 0.036237877 | 0.0028816051 | 0.0010892448 | 0.0036752603 | 0.000380151 | 0.028374157 |
| 3001–4000 | 1000 | 0.0076476904 | 2e-05 | 2e-05 | 0.093125486 | 0.034993172 | 0.0026338337 | 0.0010351373 | 0.0034821547 | 0.00038868658 | 0.028372296 |
| 4001–5000 | 1000 | 0.0073421927 | 2e-05 | 2e-05 | 0.092078125 | 0.033747314 | 0.0024900297 | 0.0010441899 | 0.0033201359 | 0.00037956078 | 0.02673853 |
| 5001–6000 | 1000 | 0.0069949115 | 2e-05 | 2e-05 | 0.087260509 | 0.032129633 | 0.002286581 | 0.00095385609 | 0.0032452559 | 0.00037538617 | 0.025578572 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| 0 | 622 | 0.010980408 |
| 1 | 622 | 0.0088102685 |
| 2 | 622 | 0.0085462601 |
| 3 | 622 | 0.0080394692 |
| 4 | 622 | 0.0078169758 |
| 5 | 622 | 0.0076974581 |
| 6 | 622 | 0.0074959379 |
| 7 | 622 | 0.0072505666 |
| 8 | 622 | 0.0070603463 |
| 9 | 402 | 0.0068713038 |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| body_flow_mse.base | 6000 | 0 | 0.036843749 | 0.012179079 | 0.16101629 |
| body_flow_mse.left_arm | 6000 | 0 | 0.001132521 | 8.6842523e-05 | 0.010708035 |
| body_flow_mse.left_gripper | 6000 | 0 | 0.00042459473 | 0.00014281751 | 0.008886295 |
| body_flow_mse.right_arm | 6000 | 0 | 0.0037452103 | 0.00031985305 | 0.022594676 |
| body_flow_mse.right_gripper | 6000 | 0 | 0.029376559 | 0.00023485205 | 0.27321993 |
| body_flow_mse.torso | 6000 | 0 | 0.0029580055 | 0.00012809227 | 0.039788438 |
| component_grad_norms.action_head.memory_ | 601 | 5399 | 0.022357067 | 0.0076251281 | 0.33489263 |
| component_grad_norms.action_head.model | 601 | 5399 | 0.016518747 | 0.0081034321 | 0.12317587 |
| component_grad_norms.backbone | 601 | 5399 | 0.044459501 | 0.011459067 | 0.48423582 |
| component_grad_norms.memory.cognitive | 601 | 5399 | 0.0012831066 | 6.3636544e-05 | 0.23729967 |
| component_grad_norms.memory.perceptual | 601 | 5399 | 0.024959161 | 0.0070001362 | 0.46679637 |
| decisions_per_second_end_to_end | 6000 | 0 | 10.944567 | 3.4345062 | 13.95051 |
| gradient_norm | 6000 | 0 | 0.10728152 | 0.037903257 | 1.6362712 |
| gradient_norm_after_clip | 6000 | 0 | 0.10709747 | 0.037903257 | 1 |
| learning_rate | 601 | 5399 | 2e-05 | 2e-05 | 2e-05 |
| loss | 6000 | 0 | 0.0081003713 | 0.0034420813 | 0.036264699 |
| memory_gradients.cognitive.gate_fusion_blocks.proj.bias | 601 | 5399 | 5.5225503e-06 | 2.4222899e-07 | 0.00097949745 |
| memory_gradients.cognitive.gate_fusion_blocks.proj.weight | 601 | 5399 | 0.0012494622 | 6.0544487e-05 | 0.22684863 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.k_proj.bias | 601 | 5399 | 1.0280091e-10 | 1.3634094e-12 | 4.0112848e-08 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.k_proj.weight | 601 | 5399 | 2.0533997e-06 | 6.7118289e-09 | 0.0010882391 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.q_proj.bias | 601 | 5399 | 9.4718544e-09 | 2.6245266e-11 | 4.9700861e-06 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.q_proj.weight | 601 | 5399 | 2.0980584e-06 | 6.7373458e-09 | 0.0011113608 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.v_proj.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.0._fsdp_wrapped_module.v_proj.weight | 601 | 5399 | 3.6538624e-05 | 1.7922222e-06 | 0.0096815806 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.k_proj.bias | 601 | 5399 | 7.7957124e-11 | 1.542219e-12 | 1.4478404e-08 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.k_proj.weight | 601 | 5399 | 1.0784498e-06 | 1.4696663e-08 | 0.00026398886 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.q_proj.bias | 601 | 5399 | 2.4177474e-08 | 3.140995e-10 | 6.0164507e-06 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.q_proj.weight | 601 | 5399 | 1.0949529e-06 | 1.4223713e-08 | 0.00027275161 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.v_proj.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.cognitive.retrieval_blocks.1._fsdp_wrapped_module.v_proj.weight | 601 | 5399 | 0.00020926289 | 1.1375341e-05 | 0.053263552 |
| memory_gradients.cognitive.timestep_encoder.mlp.0.bias | 601 | 5399 | 2.0896041e-09 | 5.2809646e-11 | 6.6707412e-07 |
| memory_gradients.cognitive.timestep_encoder.mlp.0.weight | 601 | 5399 | 9.6774604e-08 | 2.439384e-09 | 3.0311368e-05 |
| memory_gradients.cognitive.timestep_encoder.mlp.2.bias | 601 | 5399 | 1.0752066e-10 | 1.9027078e-12 | 3.1184971e-08 |
| memory_gradients.cognitive.timestep_encoder.mlp.2.weight | 601 | 5399 | 1.8624953e-07 | 4.5984256e-09 | 5.9949314e-05 |
| memory_gradients.perceptual.gate_fusion_blocks.proj.bias | 601 | 5399 | 0.00013286326 | 3.8213057e-05 | 0.0016742432 |
| memory_gradients.perceptual.gate_fusion_blocks.proj.weight | 601 | 5399 | 0.0019907269 | 0.00061018788 | 0.025374239 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.attn_norm.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.0.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn.2.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.ffn_norm.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.k_proj.bias | 601 | 5399 | 6.2650087e-10 | 2.7529029e-10 | 2.1607087e-09 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.k_proj.weight | 601 | 5399 | 6.9038139e-06 | 3.0213321e-06 | 1.6876815e-05 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.q_proj.bias | 601 | 5399 | 1.9193538e-06 | 6.7229797e-07 | 6.3181183e-06 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.q_proj.weight | 601 | 5399 | 6.5982825e-06 | 2.9669347e-06 | 1.5332265e-05 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.v_proj.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.0._fsdp_wrapped_module.v_proj.weight | 601 | 5399 | 0.0031667531 | 0.00085801829 | 0.049557935 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.attn_norm.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.0.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn.2.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.ffn_norm.weight | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.k_proj.bias | 601 | 5399 | 7.1197926e-10 | 3.28335e-10 | 2.0411302e-09 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.k_proj.weight | 601 | 5399 | 8.1593801e-06 | 2.9315017e-06 | 2.1724754e-05 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.q_proj.bias | 601 | 5399 | 5.36141e-07 | 1.8202132e-07 | 1.6117048e-06 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.q_proj.weight | 601 | 5399 | 8.0851367e-06 | 3.0173348e-06 | 2.1026661e-05 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.v_proj.bias | 0 | 6000 | 未记录 | 未记录 | 未记录 |
| memory_gradients.perceptual.retrieval_blocks.1._fsdp_wrapped_module.v_proj.weight | 601 | 5399 | 0.00078330125 | 0.00025832176 | 0.0095914174 |
| memory_gradients.perceptual.timestep_encoder.mlp.0.bias | 601 | 5399 | 1.9984096e-08 | 6.6786643e-09 | 5.7228544e-08 |
| memory_gradients.perceptual.timestep_encoder.mlp.0.weight | 601 | 5399 | 3.3009019e-07 | 1.0899895e-07 | 9.5562496e-07 |
| memory_gradients.perceptual.timestep_encoder.mlp.2.bias | 601 | 5399 | 1.0574842e-09 | 5.1696442e-10 | 3.3339986e-09 |
| memory_gradients.perceptual.timestep_encoder.mlp.2.weight | 601 | 5399 | 6.3236e-07 | 2.1198844e-07 | 1.8948099e-06 |
| memory_gradients.perceptual_encoder.excite.1.bias | 601 | 5399 | 5.4437326e-05 | 1.0488548e-05 | 0.00070832274 |
| memory_gradients.perceptual_encoder.excite.1.weight | 601 | 5399 | 0.00056561923 | 0.00013174371 | 0.0083202375 |
| memory_gradients.perceptual_encoder.excite.3.bias | 601 | 5399 | 0.00014128166 | 4.4563116e-05 | 0.0018856875 |
| memory_gradients.perceptual_encoder.excite.3.weight | 601 | 5399 | 0.00016376844 | 5.5343109e-05 | 0.0027789865 |
| memory_gradients.perceptual_encoder.expand.weight | 601 | 5399 | 0.011398911 | 0.0034982625 | 0.15952681 |
| memory_gradients.perceptual_encoder.reduce.weight | 601 | 5399 | 0.021076028 | 0.0057230592 | 0.42791912 |
| peak_allocated_gib | 6000 | 0 | 20.625454 | 14.269424 | 20.628454 |
| seconds | 6000 | 0 | 15.843907 | 9.175292 | 37.268822 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 6000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step006000 |
| 4000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step004000 |
| 2000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step002000 |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）

### evaluation/V_1/memory_office/task40_eval01/results.json

| 字段 | 值 |
| --- | --- |
| checkpoint | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step006000 |
| 状态 | complete |
| 完成/计划 | [10, 10] |
| 成功/有效 | [0, 10] |
| Q Score | 0 |
| Task Progress | 32.5 |
| 实际评估配置 | {"mode": "single2", "preset": "official-eval", "model_name": "groot", "device": "local", "naming_schema": "groot-runs-v2", "evaluation_id": "task40_eval01", "policy_identity": {"version": "V_1", "method": "memory", "training_id": "v1__test01__exp12__run005", "train_number": 5, "checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step006000", "checkpoint_step": "v1__test01__exp12__run005__step006000", "source_dir": "/nvme3/projects/memory_vla/deployments/v1__test01__exp12__run005", "source_digest": "2c6303abbb99f97da09cce1b3b0ffabf6a7b83bd1ce91bbb7add76ff02f865fc", "training_seed": 42, "policy_seed": "42", "history_mode": "normal", "task_id": 40, "pid": 617681, "start_ticks": 1384946240, "host": "172.28.62.17", "port": 5557, "naming_schema": "groot-runs-v2", "task40_diagnostics": false, "task40_trace": false, "gpu_index": "3", "binding": "observed_process"}, "method": "memory", "version": "V_1", "group": "memory_office", "protocol": {"id": "b1k-groot-v1", "sha256": "620ecd00b89129120d3a8c9ffdaa4c7c44aa560991a9da3190e29b0bee940508"}, "run_tag": null, "task_id": 40, "n_envs_per_gpu": 2, "instances": {"1": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}, "base_seed": 0, "seed_source": "0", "seed_mode": "sequence", "episodes_per_gpu": 10, "synchronized_start": false, "policy_server": "172.28.62.17:5557", "action_chunk": 8, "record_video": true, "video_steps_per_render": 24, "video_fps": 20, "video_speedup": 16.0, "viewer_enabled": true, "task40_stage_trace": true, "runner_max_episode_steps": 999999999, "diagnostics": false, "wait_for_gpu": false, "gpu_wait_interval": 30.0, "appdata": {"1": "/nvme3/tmp/memory_vla/groot_runtime_gpu1/appdata"}, "invocation": ["evaluation/scripts/run_groot_eval.sh", "--gpu-index", "1", "--group", "memory_office", "--mode", "single2", "--model-name", "groot", "--policy-host", "172.28.62.17", "--policy-port", "5557", "--preset", "official-eval", "--seed", "0", "--seed-mode", "sequence", "--task", "40", "--version", "V_1", "--video-steps-per-render", "24", "--record-video", "--policy-identity", "{\"version\": \"V_1\", \"method\": \"memory\", \"training_id\": \"v1__test01__exp12__run005\", \"train_number\": 5, \"checkpoint\": \"/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/v1__test01__exp12__run005/memory_v1/checkpoints/v1__test01__exp12__run005__step006000\", \"checkpoint_step\": \"v1__test01__exp12__run005__step006000\", \"source_dir\": \"/nvme3/projects/memory_vla/deployments/v1__test01__exp12__run005\", \"source_digest\": \"2c6303abbb99f97da09cce1b3b0ffabf6a7b83bd1ce91bbb7add76ff02f865fc\", \"training_seed\": 42, \"policy_seed\": \"42\", \"history_mode\": \"normal\", \"task_id\": 40, \"pid\": 617681, \"start_ticks\": 1384946240, \"host\": \"172.28.62.17\", \"port\": 5557, \"naming_schema\": \"groot-runs-v2\", \"task40_diagnostics\": false, \"task40_trace\": false, \"gpu_index\": \"3\", \"binding\": \"observed_process\"}"]} |

| 回合 | instance | seed | 成功 | Q Score | Task Progress | 终止 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 5 | 1 | False | 0 | 37.5 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0, 1]}} |
| 2 | 0 | 0 | False | 0 | 37.5 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0, 1]}} |
| 3 | 6 | 2 | False | 0 | 25 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0, 1]}} |
| 4 | 1 | 1 | False | 0 | 50 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0, 1]}} |
| 5 | 7 | 3 | False | 0 | 37.5 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0, 1]}} |
| 6 | 2 | 2 | False | 0 | 37.5 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0, 1]}} |
| 7 | 3 | 3 | False | 0 | 12.5 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0, 1]}} |
| 8 | 8 | 4 | False | 0 | 12.5 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0, 1]}} |
| 9 | 9 | 5 | False | 0 | 37.5 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0, 1]}} |
| 10 | 4 | 4 | False | 0 | 37.5 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0, 1]}} |


## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v1__test01__exp12__run005/memory_v1/events/64f8be004f1ff4d87546-4697e9ecf571/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/v1__test01__exp12__run005/memory_v1/events/64f8be004f1ff4d87546-4697e9ecf571/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/controller.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/v1__test01__exp12__run005/memory_v1/events/64f8be004f1ff4d87546-4697e9ecf571/recorded/logs/controller.log)
- [recorded/logs/memory_v1_torchrun.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/v1__test01__exp12__run005/memory_v1/events/64f8be004f1ff4d87546-4697e9ecf571/recorded/logs/memory_v1_torchrun.log)
- [recorded/logs/policy_v1__test01__exp12__run005_v1__test01__exp12__run005__step006000_port5557.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/v1__test01__exp12__run005/memory_v1/events/64f8be004f1ff4d87546-4697e9ecf571/recorded/logs/policy_v1__test01__exp12__run005_v1__test01__exp12__run005__step006000_port5557.log)
