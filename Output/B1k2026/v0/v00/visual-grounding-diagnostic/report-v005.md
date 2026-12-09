# v005 / v006 视觉条件路径：初步科研结论（2026-12-09）

同原主题 rg-v00-target-visual-dependence / 方案 rg-v00-visual-grounding-v001；v006 只变更 A100 执行位置。Train009 step020000，固定真实 v004 TRAIN8000 frame2012，seed42，12/12 成功，原生结果 valid=true，重复输入差异为0，完整 backbone 替换复现 B_plus 输出。实际作业 2837088:1513869247，A100 GPU0 port5590 已停止。源结果 A100 `Output/B1k2026/v0/v00/visual-grounding-diagnostic/visual-pathway-v005/ac50d116df3a4a6199beb214c1797c7a/visual-pathway.json` 与 `spatial-attention.json`。本报告基于远端只读提取的数值，尚非完整原始文件校验归档。

## 表征变化

相对 L2（%），以 A 为参照：

| 模块 | A_render | B_minus | B_plus |
|---|---:|---:|---:|
| vision.00 | 8.48 | 19.99 | 23.09 |
| vision.merger | 51.75 | 70.93 | 76.67 |
| language.00 | 51.42 | 70.64 | 73.90 |
| language.15/backbone | 5.64 | 7.30 | 7.37 |
| vlln | 46.39 | 59.82 | 60.16 |
| vl_self_attention | 66.66 | 86.53 | 91.86 |
| state_encoder | 0 | 0 | 0 |
| dit_input 第一次去噪 | 0 | 0 | 0 |
| dit.00 第一次去噪 | 0.502 | 0.792 | 0.569 |
| dit.10 | 1.413 | 2.238 | 2.952 |
| dit.21 | 3.252 | 4.934 | 7.645 |
| dit.31 | 3.559 | 7.943 | 7.551 |
| action_decoder 第一次 | 1.434 | 7.708 | 4.557 |
| action_decoder 第四次 | 1.270 | 26.165 | 2.688 |

视觉变化进入动作专家且影响动作；不是完全不依赖视觉。层间相对L2的分母不同，不能解释成空间信息保留率。原位重渲染也产生明显变化，故不能以特征差异证明空间位置编码。左右响应不对称。

## 完整 backbone 替换阳性

B_plus 相对 A 右臂 RMS 0.003265358 rad（原位重渲染 0.001895761 rad），约1.72倍。左臂1.09倍，torso1.38倍，base3.17倍。完整替换结果与B_plus相同，projection=1（有非零有效分组）。这只证明视觉通路因果有效，不证明动作正确。原 v004 双侧移位100mm，两个seed的前8步右TCP平均横向响应约0.053mm和2.409mm。

## 注意力

spatial_attention_status available，四条件各64组，实际仅 DiT。没有有效 Qwen 语言层注意力输出，不将 DiT 注意力冒充 VLM 注意力。B_minus 第一次去噪 head camera 8个视觉 cross-attention 层实际目标 / 原目标区域富集（按层02,06,10,14,18,22,26,30）：
0.284/0.293, 0.230/0.244, 0.507/0.630, 0.748/0.909, 1.316/1.617, 1.051/1.237, 1.401/1.552, 0.601/0.705。
右腕 B_minus 的8层均相反，B_plus第四次去噪多数偏旧区域。说明目标跟随并不一致；注意力不是充分的因果解释。

## 结论与追加分析

已排除视觉完全不参与动作生成；不能断言 VLM 具备准确空间定位、DiT某层失效或本体捷径已经证实。最大缺口是目标方向与输出动作空间方向的定量匹配。追加 CPU-only 读取现有12组动作、用已验收 v004 FK/真实初始EEF校验转换7组因果干预为TCP，代码 `benchmarks/b1k2026/diagnostics/analyze_visual_pathway_v005.py`，不增加前向次数。结果尚未确认。若仍不能分辨空间编码和空间利用，才增加独立位置/场景的冻结特征空间解码对照；不做遮挡、不做重复无改动训练。单一训练快照不足以证实泛化。
