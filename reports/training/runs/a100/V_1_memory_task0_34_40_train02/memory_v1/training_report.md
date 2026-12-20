# 训练分析报告

由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。

## 1. 实验身份与权重

| 字段 | 值 |
| --- | --- |
| run | V_1_memory_task0_34_40_train02 |
| device | a100 |
| arm | memory_v1 |
| status | completed |
| step | 20000 |
| 目标步数 | 20000 |
| 归档事件 | 917924d34a62e98164f3-76b02af69d80 |
| 归档时间 | 2026-11-30T04:56:05.248431+00:00 |
| 训练备注 |  |
| 源码摘要 | eb6e96a62f69ede53ad04bcad07b2e17e5a346985464024257a60ff79f9443f5 |
| 初始权重/续训 | {"checkpoint": "/nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B", "label": "官方 GR00T N1.6-3B · 通用预训练", "mode": "fresh", "optimizer_restored": false, "resume_checkpoint": null, "resume_record": null, "resume_step": 0, "source_file": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/config/ddp.json"} |

## 2. 实际训练配置

配置来源：["/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/config/web_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/config/ddp_launch.json", "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/config/ddp.json"]

| 参数 | 值 |
| --- | --- |
| checkpoint | /nvme3/huggingface/train_model/GR00T/GR00T-N1.6-3B |
| checkpoint_interval | 1000 |
| dataset | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/dataset |
| disable_early_stopping | True |
| fine_tuning_mode | action_full |
| frozen_eagle | True |
| global_decisions_max | 128 |
| global_windows_per_step | 4 |
| gpus | 0,1,2,3 |
| image_augmentation | True |
| learning_rate | 1e-05 |
| memory_conditioning | direct |
| memory_length | 64 |
| microbatch | 4 |
| original_steps | 20000 |
| seed | 42 |
| steps | 20000 |
| stop_after_step | 未记录 |
| tasks | [0, 34, 40] |
| train_episodes | 600 |
| training_protocol | memoryvla_direct_tail_v2 |
| validation_enabled | False |
| validation_episodes | 0 |
| validation_gpu | 未记录 |
| validation_interval | 500 |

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
| loss_first100 | 0.044960313 |
| loss_last100 | 0.0091097713 |
| loss_min | 0.00053398067 |

### 每1000 optimizer steps 的训练记录均值

| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1000 | 1000 | 0.020781049 | 未记录 | 未记录 | 0.28168949 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 1001–2000 | 1000 | 0.015507438 | 未记录 | 未记录 | 0.20361948 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 2001–3000 | 1000 | 0.013895321 | 未记录 | 未记录 | 0.18500274 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 3001–4000 | 1000 | 0.013128699 | 未记录 | 未记录 | 0.17615342 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 4001–5000 | 1000 | 0.012863691 | 未记录 | 未记录 | 0.16784131 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 5001–6000 | 1000 | 0.011720767 | 未记录 | 未记录 | 0.15181799 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 6001–7000 | 1000 | 0.01148603 | 未记录 | 未记录 | 0.14551355 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 7001–8000 | 1000 | 0.01113405 | 未记录 | 未记录 | 0.13556795 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 8001–9000 | 1000 | 0.010731183 | 未记录 | 未记录 | 0.12754796 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 9001–10000 | 1000 | 0.010559571 | 未记录 | 未记录 | 0.1261478 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 10001–11000 | 1000 | 0.010240961 | 未记录 | 未记录 | 0.11465268 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 11001–12000 | 1000 | 0.010125446 | 未记录 | 未记录 | 0.10988934 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 12001–13000 | 1000 | 0.0099802541 | 未记录 | 未记录 | 0.10967593 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 13001–14000 | 1000 | 0.0098458215 | 未记录 | 未记录 | 0.10737734 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 14001–15000 | 1000 | 0.009558759 | 未记录 | 未记录 | 0.10421029 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 15001–16000 | 1000 | 0.0097346185 | 未记录 | 未记录 | 0.10112806 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 16001–17000 | 1000 | 0.0096482022 | 未记录 | 未记录 | 0.10405224 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 17001–18000 | 1000 | 0.0092241564 | 未记录 | 未记录 | 0.099496895 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 18001–19000 | 1000 | 0.0091869123 | 未记录 | 未记录 | 0.096982703 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |
| 19001–20000 | 1000 | 0.0092004683 | 未记录 | 未记录 | 0.0969716 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 | 未记录 |

### 按实际 epoch 字段汇总

| epoch | 记录数 | Loss |
| --- | ---: | ---: |
| 0 | 20000 | 0.01142767 |

### 验证指标（独立于训练记录）

| step | FM Loss | 样本数 |
| ---: | ---: | ---: |
| 未记录 | 未记录 | 未记录 |

### 指标覆盖

| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| decisions_per_second_end_to_end | 20000 | 0 | 32.876026 | 2.4735809 | 45.725387 |
| gradient_norm | 20000 | 0 | 0.13726694 | 0.034705389 | 4.9437265 |
| loss | 20000 | 0 | 0.01142767 | 0.00053398067 | 0.20418841 |
| memory_gradients.cognitive.gate_fusion_blocks.proj.bias | 20000 | 0 | 0.00028997533 | 1.6266418e-05 | 0.015822032 |
| memory_gradients.cognitive.gate_fusion_blocks.proj.weight | 20000 | 0 | 0.057348908 | 0.0031898092 | 3.1240361 |
| memory_gradients.cognitive.retrieval_blocks.0.attn_norm.bias | 20000 | 0 | 8.474096e-05 | 3.9304009e-06 | 0.006780724 |
| memory_gradients.cognitive.retrieval_blocks.0.attn_norm.weight | 20000 | 0 | 7.2158686e-05 | 2.8805011e-06 | 0.0042446363 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn.0.bias | 20000 | 0 | 2.4930801e-05 | 9.501685e-07 | 0.0023526831 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn.0.weight | 20000 | 0 | 0.00112849 | 4.3225155e-05 | 0.1062875 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn.2.bias | 20000 | 0 | 8.3188664e-05 | 3.9631468e-06 | 0.0066492702 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn.2.weight | 20000 | 0 | 0.0017635355 | 5.5943583e-05 | 0.20103414 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn_norm.bias | 20000 | 0 | 0.00010812578 | 6.3275061e-06 | 0.0067999144 |
| memory_gradients.cognitive.retrieval_blocks.0.ffn_norm.weight | 20000 | 0 | 8.2477066e-05 | 3.3682356e-06 | 0.0068739788 |
| memory_gradients.cognitive.retrieval_blocks.0.k_proj.bias | 20000 | 0 | 1.5973864e-11 | 4.7246668e-15 | 1.4471249e-07 |
| memory_gradients.cognitive.retrieval_blocks.0.k_proj.weight | 20000 | 0 | 4.0926528e-06 | 7.9738375e-13 | 0.040370103 |
| memory_gradients.cognitive.retrieval_blocks.0.q_proj.bias | 20000 | 0 | 2.0055137e-08 | 1.5328323e-15 | 0.00019853868 |
| memory_gradients.cognitive.retrieval_blocks.0.q_proj.weight | 20000 | 0 | 3.9144557e-06 | 7.7903396e-13 | 0.038650144 |
| memory_gradients.cognitive.retrieval_blocks.0.v_proj.bias | 20000 | 0 | 1.6749021e-05 | 7.1744211e-07 | 0.0014637455 |
| memory_gradients.cognitive.retrieval_blocks.0.v_proj.weight | 20000 | 0 | 0.0032792305 | 0.00014040602 | 0.18915154 |
| memory_gradients.cognitive.retrieval_blocks.1.attn_norm.bias | 20000 | 0 | 0.00028270288 | 1.9301084e-05 | 0.012097776 |
| memory_gradients.cognitive.retrieval_blocks.1.attn_norm.weight | 20000 | 0 | 0.00023312359 | 1.2459335e-05 | 0.012771117 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn.0.bias | 20000 | 0 | 7.0036011e-05 | 3.7033872e-06 | 0.0042643799 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn.0.weight | 20000 | 0 | 0.0031698145 | 0.00016795639 | 0.19254583 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn.2.bias | 20000 | 0 | 0.00027979859 | 1.9358336e-05 | 0.012001419 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn.2.weight | 20000 | 0 | 0.0082589182 | 0.00069713121 | 0.36638823 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn_norm.bias | 20000 | 0 | 0.00065237359 | 6.7093497e-05 | 0.012178425 |
| memory_gradients.cognitive.retrieval_blocks.1.ffn_norm.weight | 20000 | 0 | 0.00034671544 | 2.4547708e-05 | 0.011887486 |
| memory_gradients.cognitive.retrieval_blocks.1.k_proj.bias | 20000 | 0 | 2.7473711e-08 | 5.7779015e-10 | 1.7218451e-06 |
| memory_gradients.cognitive.retrieval_blocks.1.k_proj.weight | 20000 | 0 | 0.00093937404 | 4.3042278e-06 | 0.052765906 |
| memory_gradients.cognitive.retrieval_blocks.1.q_proj.bias | 20000 | 0 | 1.4421707e-05 | 1.1190568e-07 | 0.00089232891 |
| memory_gradients.cognitive.retrieval_blocks.1.q_proj.weight | 20000 | 0 | 0.00065364322 | 5.0706039e-06 | 0.040323809 |
| memory_gradients.cognitive.retrieval_blocks.1.v_proj.bias | 20000 | 0 | 0.00010762377 | 6.3186658e-06 | 0.0067868498 |
| memory_gradients.cognitive.retrieval_blocks.1.v_proj.weight | 20000 | 0 | 0.01778176 | 0.0010678038 | 0.8074047 |
| memory_gradients.cognitive.timestep_encoder.mlp.0.bias | 20000 | 0 | 4.4944394e-06 | 6.5062288e-08 | 0.00017008121 |
| memory_gradients.cognitive.timestep_encoder.mlp.0.weight | 20000 | 0 | 0.00022254905 | 3.2311925e-06 | 0.0084853424 |
| memory_gradients.cognitive.timestep_encoder.mlp.2.bias | 20000 | 0 | 3.1162256e-08 | 7.1121464e-10 | 1.8398209e-06 |
| memory_gradients.cognitive.timestep_encoder.mlp.2.weight | 20000 | 0 | 0.00021304948 | 2.7603276e-06 | 0.010689369 |
| memory_gradients.perceptual.gate_fusion_blocks.proj.bias | 20000 | 0 | 0.00034889911 | 4.1668092e-05 | 0.025154589 |
| memory_gradients.perceptual.gate_fusion_blocks.proj.weight | 20000 | 0 | 0.0056102547 | 0.00063913706 | 0.38266727 |
| memory_gradients.perceptual.retrieval_blocks.0.attn_norm.bias | 20000 | 0 | 0.00069613612 | 7.4821146e-05 | 0.057265159 |
| memory_gradients.perceptual.retrieval_blocks.0.attn_norm.weight | 20000 | 0 | 0.00071330951 | 7.5359501e-05 | 0.05277697 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn.0.bias | 20000 | 0 | 0.00024182402 | 2.7146405e-05 | 0.019152313 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn.0.weight | 20000 | 0 | 0.0039187428 | 0.00041763941 | 0.28780136 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn.2.bias | 20000 | 0 | 0.00068119764 | 7.4141462e-05 | 0.055656537 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn.2.weight | 20000 | 0 | 0.0074000318 | 0.00073052431 | 0.55956203 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn_norm.bias | 20000 | 0 | 0.00068697439 | 7.5125507e-05 | 0.055978965 |
| memory_gradients.perceptual.retrieval_blocks.0.ffn_norm.weight | 20000 | 0 | 0.00070844778 | 7.6169221e-05 | 0.051059838 |
| memory_gradients.perceptual.retrieval_blocks.0.k_proj.bias | 20000 | 0 | 8.9352228e-10 | 7.7998698e-11 | 1.6939593e-08 |
| memory_gradients.perceptual.retrieval_blocks.0.k_proj.weight | 20000 | 0 | 0.00010929529 | 9.9553863e-06 | 0.0018733543 |
| memory_gradients.perceptual.retrieval_blocks.0.q_proj.bias | 20000 | 0 | 4.0589212e-05 | 3.1787984e-06 | 0.00098464696 |
| memory_gradients.perceptual.retrieval_blocks.0.q_proj.weight | 20000 | 0 | 9.7376145e-05 | 8.4269814e-06 | 0.0015215888 |
| memory_gradients.perceptual.retrieval_blocks.0.v_proj.bias | 20000 | 0 | 0.0026449309 | 0.00034446389 | 0.22003663 |
| memory_gradients.perceptual.retrieval_blocks.0.v_proj.weight | 20000 | 0 | 0.017966019 | 0.0021075457 | 1.424347 |
| memory_gradients.perceptual.retrieval_blocks.1.attn_norm.bias | 20000 | 0 | 0.00069887781 | 7.6315526e-05 | 0.057673413 |
| memory_gradients.perceptual.retrieval_blocks.1.attn_norm.weight | 20000 | 0 | 0.00072129455 | 7.7599696e-05 | 0.051991869 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn.0.bias | 20000 | 0 | 0.00024645782 | 2.6330556e-05 | 0.019956077 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn.0.weight | 20000 | 0 | 0.0039883106 | 0.00040969541 | 0.30012032 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn.2.bias | 20000 | 0 | 0.00068701572 | 7.5107113e-05 | 0.056382127 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn.2.weight | 20000 | 0 | 0.0077343229 | 0.00076207635 | 0.60136288 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn_norm.bias | 20000 | 0 | 0.00071063443 | 7.9948586e-05 | 0.05753703 |
| memory_gradients.perceptual.retrieval_blocks.1.ffn_norm.weight | 20000 | 0 | 0.00073147829 | 8.6580367e-05 | 0.05227527 |
| memory_gradients.perceptual.retrieval_blocks.1.k_proj.bias | 20000 | 0 | 9.1910573e-10 | 1.1958641e-10 | 1.8089555e-08 |
| memory_gradients.perceptual.retrieval_blocks.1.k_proj.weight | 20000 | 0 | 0.00010596455 | 1.2397473e-05 | 0.0029736045 |
| memory_gradients.perceptual.retrieval_blocks.1.q_proj.bias | 20000 | 0 | 6.0010211e-06 | 7.3863714e-07 | 0.00018259816 |
| memory_gradients.perceptual.retrieval_blocks.1.q_proj.weight | 20000 | 0 | 0.00010433571 | 1.3078736e-05 | 0.0028014148 |
| memory_gradients.perceptual.retrieval_blocks.1.v_proj.bias | 20000 | 0 | 0.00068691027 | 7.5100048e-05 | 0.055967696 |
| memory_gradients.perceptual.retrieval_blocks.1.v_proj.weight | 20000 | 0 | 0.0046325367 | 0.00041527342 | 0.37851214 |
| memory_gradients.perceptual.timestep_encoder.mlp.0.bias | 20000 | 0 | 1.3544633e-06 | 8.7174485e-08 | 2.2011925e-05 |
| memory_gradients.perceptual.timestep_encoder.mlp.0.weight | 20000 | 0 | 2.2553865e-05 | 1.4386121e-06 | 0.00034416071 |
| memory_gradients.perceptual.timestep_encoder.mlp.2.bias | 20000 | 0 | 8.2034178e-09 | 1.0293412e-09 | 9.130774e-08 |
| memory_gradients.perceptual.timestep_encoder.mlp.2.weight | 20000 | 0 | 3.3355422e-05 | 2.7473425e-06 | 0.00063811173 |
| memory_gradients.perceptual_encoder.excite.1.bias | 20000 | 0 | 0.00010965841 | 1.1224521e-05 | 0.0065613384 |
| memory_gradients.perceptual_encoder.excite.1.weight | 20000 | 0 | 0.00097248853 | 0.00010251412 | 0.051306114 |
| memory_gradients.perceptual_encoder.excite.3.bias | 20000 | 0 | 0.00024176744 | 2.9374325e-05 | 0.013964268 |
| memory_gradients.perceptual_encoder.excite.3.weight | 20000 | 0 | 0.00028588696 | 4.0884319e-05 | 0.013017683 |
| memory_gradients.perceptual_encoder.expand.weight | 20000 | 0 | 0.01817718 | 0.0022349784 | 1.0846506 |
| memory_gradients.perceptual_encoder.reduce.weight | 20000 | 0 | 0.03273129 | 0.0040190015 | 1.893818 |
| memory_gradients.perceptual_projection.weight | 20000 | 0 | 0.02323478 | 0.0026439403 | 1.5176181 |
| peak_allocated_gib | 20000 | 0 | 35.89009 | 27.53414 | 35.89312 |
| seconds | 20000 | 0 | 4.0731075 | 0.8085444 | 8.0383968 |

## 5. Checkpoint

| step | 路径 |
| ---: | --- |
| 20000 | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000 |

## 6. 闭环评估（仅明确绑定本 run 的终态记录）

### evaluation/V_1/memory_ex1/task34_eval01/results.json

| 字段 | 值 |
| --- | --- |
| checkpoint | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000 |
| 状态 | complete |
| 完成/计划 | [10, 10] |
| 成功/有效 | [0, 10] |
| Q Score | 0 |
| Task Progress | 7.5 |
| 实际评估配置 | {"mode": "single2", "preset": "official-eval", "model_name": "groot", "device": "local", "naming_schema": "groot-runs-v2", "evaluation_id": "task34_eval01", "policy_identity": {"version": "V_1", "method": "memory", "training_id": "V_1_memory_task0_34_40_train02", "train_number": 2, "checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000", "checkpoint_step": "step-020000", "source_dir": "/nvme3/projects/memory_vla/deployments/V_1_memory_task0_34_40_train02", "source_digest": "eb6e96a62f69ede53ad04bcad07b2e17e5a346985464024257a60ff79f9443f5", "training_seed": 42, "policy_seed": "42", "task_id": "0_34_40", "pid": 2714333, "start_ticks": 1282437657, "host": "172.28.62.17", "port": 5556, "naming_schema": "groot-runs-v2", "binding": "observed_process"}, "method": "memory", "version": "V_1", "group": "memory_ex1", "protocol": {"id": "b1k-groot-v1", "sha256": "620ecd00b89129120d3a8c9ffdaa4c7c44aa560991a9da3190e29b0bee940508"}, "run_tag": null, "task_id": 34, "n_envs_per_gpu": 2, "instances": {"1": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}, "base_seed": 0, "seed_source": "0", "seed_mode": "sequence", "episodes_per_gpu": 10, "synchronized_start": false, "policy_server": "172.28.62.17:5556", "action_chunk": 8, "record_video": true, "video_steps_per_render": 24, "video_fps": 20, "video_speedup": 16.0, "viewer_enabled": true, "runner_max_episode_steps": 999999999, "diagnostics": false, "wait_for_gpu": false, "gpu_wait_interval": 30.0, "appdata": {"1": "/nvme3/tmp/memory_vla/groot_runtime_gpu1/appdata"}, "invocation": ["evaluation/scripts/run_groot_eval.sh", "--gpu-index", "1", "--group", "memory_ex1", "--mode", "single2", "--model-name", "groot", "--policy-host", "172.28.62.17", "--policy-port", "5556", "--preset", "official-eval", "--seed", "0", "--seed-mode", "sequence", "--task", "34", "--version", "V_1", "--video-steps-per-render", "24", "--record-video", "--policy-identity", "{\"version\": \"V_1\", \"method\": \"memory\", \"training_id\": \"V_1_memory_task0_34_40_train02\", \"train_number\": 2, \"checkpoint\": \"/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000\", \"checkpoint_step\": \"step-020000\", \"source_dir\": \"/nvme3/projects/memory_vla/deployments/V_1_memory_task0_34_40_train02\", \"source_digest\": \"eb6e96a62f69ede53ad04bcad07b2e17e5a346985464024257a60ff79f9443f5\", \"training_seed\": 42, \"policy_seed\": \"42\", \"task_id\": \"0_34_40\", \"pid\": 2714333, \"start_ticks\": 1282437657, \"host\": \"172.28.62.17\", \"port\": 5556, \"naming_schema\": \"groot-runs-v2\", \"binding\": \"observed_process\"}"]} |

| 回合 | instance | seed | 成功 | Q Score | Task Progress | 终止 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 5 | 1 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 2 | 0 | 0 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 3 | 1 | 1 | False | 0 | 25 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 4 | 6 | 2 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 5 | 2 | 2 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 6 | 7 | 3 | False | 0 | 25 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 7 | 3 | 3 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 8 | 8 | 4 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 9 | 9 | 5 | False | 0 | 25 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 10 | 4 | 4 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |

### evaluation/V_1/memory_ex1/task0_eval01/results.json

| 字段 | 值 |
| --- | --- |
| checkpoint | /nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000 |
| 状态 | complete |
| 完成/计划 | [10, 10] |
| 成功/有效 | [0, 10] |
| Q Score | 0 |
| Task Progress | 30 |
| 实际评估配置 | {"mode": "single2", "preset": "official-eval", "model_name": "groot", "device": "local", "naming_schema": "groot-runs-v2", "evaluation_id": "task0_eval01", "policy_identity": {"version": "V_1", "method": "memory", "training_id": "V_1_memory_task0_34_40_train02", "train_number": 2, "checkpoint": "/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000", "checkpoint_step": "step-020000", "source_dir": "/nvme3/projects/memory_vla/deployments/V_1_memory_task0_34_40_train02", "source_digest": "eb6e96a62f69ede53ad04bcad07b2e17e5a346985464024257a60ff79f9443f5", "training_seed": 42, "policy_seed": "42", "task_id": "0_34_40", "pid": 2714333, "start_ticks": 1282437657, "host": "172.28.62.17", "port": 5556, "naming_schema": "groot-runs-v2", "binding": "observed_process"}, "method": "memory", "version": "V_1", "group": "memory_ex1", "protocol": {"id": "b1k-groot-v1", "sha256": "620ecd00b89129120d3a8c9ffdaa4c7c44aa560991a9da3190e29b0bee940508"}, "run_tag": null, "task_id": 0, "n_envs_per_gpu": 2, "instances": {"0": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}, "base_seed": 0, "seed_source": "0", "seed_mode": "sequence", "episodes_per_gpu": 10, "synchronized_start": false, "policy_server": "172.28.62.17:5556", "action_chunk": 8, "record_video": true, "video_steps_per_render": 24, "video_fps": 20, "video_speedup": 16.0, "viewer_enabled": true, "runner_max_episode_steps": 999999999, "diagnostics": false, "wait_for_gpu": false, "gpu_wait_interval": 30.0, "appdata": {"0": "/nvme3/tmp/memory_vla/groot_runtime_gpu0/appdata"}, "invocation": ["evaluation/scripts/run_groot_eval.sh", "--gpu-index", "0", "--group", "memory_ex1", "--mode", "single2", "--model-name", "groot", "--policy-host", "172.28.62.17", "--policy-port", "5556", "--preset", "official-eval", "--seed", "0", "--seed-mode", "sequence", "--task", "0", "--version", "V_1", "--video-steps-per-render", "24", "--record-video", "--policy-identity", "{\"version\": \"V_1\", \"method\": \"memory\", \"training_id\": \"V_1_memory_task0_34_40_train02\", \"train_number\": 2, \"checkpoint\": \"/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training/V_1_memory_task0_34_40_train02/memory_v1/checkpoints/step-020000\", \"checkpoint_step\": \"step-020000\", \"source_dir\": \"/nvme3/projects/memory_vla/deployments/V_1_memory_task0_34_40_train02\", \"source_digest\": \"eb6e96a62f69ede53ad04bcad07b2e17e5a346985464024257a60ff79f9443f5\", \"training_seed\": 42, \"policy_seed\": \"42\", \"task_id\": \"0_34_40\", \"pid\": 2714333, \"start_ticks\": 1282437657, \"host\": \"172.28.62.17\", \"port\": 5556, \"naming_schema\": \"groot-runs-v2\", \"binding\": \"observed_process\"}"]} |

| 回合 | instance | seed | 成功 | Q Score | Task Progress | 终止 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 5 | 1 | False | 0 | 66.666667 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 2 | 0 | 0 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 3 | 6 | 2 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 4 | 1 | 1 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 5 | 2 | 2 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 6 | 7 | 3 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 7 | 3 | 3 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 8 | 8 | 4 | False | 0 | 33.333333 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 9 | 4 | 4 | False | 0 | 66.666667 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |
| 10 | 9 | 5 | False | 0 | 0 | {"termination_conditions": {"timeout": {"done": true, "success": false}, "predicate": {"done": false, "success": false}}, "success": false, "goal_status": {"satisfied": [], "unsatisfied": [0]}} |


## 7. 证据与局限

- [归档清单](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_memory_task0_34_40_train02/memory_v1/events/917924d34a62e98164f3-76b02af69d80/MANIFEST.json)
- [工作台原始快照](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/reports/training/runs/a100/V_1_memory_task0_34_40_train02/memory_v1/events/917924d34a62e98164f3-76b02af69d80/workbench.json)
- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。
- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。
- [recorded/logs/controller.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_memory_task0_34_40_train02/memory_v1/events/917924d34a62e98164f3-76b02af69d80/recorded/logs/controller.log)
- [recorded/logs/memory_v1_torchrun.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_memory_task0_34_40_train02/memory_v1/events/917924d34a62e98164f3-76b02af69d80/recorded/logs/memory_v1_torchrun.log)
- [recorded/logs/policy_V_1_memory_task0_34_40_train02_step-016000_port5557.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_memory_task0_34_40_train02/memory_v1/events/917924d34a62e98164f3-76b02af69d80/recorded/logs/policy_V_1_memory_task0_34_40_train02_step-016000_port5557.log)
- [recorded/logs/policy_V_1_memory_task0_34_40_train02_step-020000_port5556.log](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/training/runs/a100/V_1_memory_task0_34_40_train02/memory_v1/events/917924d34a62e98164f3-76b02af69d80/recorded/logs/policy_V_1_memory_task0_34_40_train02_step-020000_port5556.log)
