# 历史文档

这里保留早期任务书、诊断证据和命令快照。设备地址、默认参数、运行状态和待办对应文档记录时点；开始新工作时以 [工作台执行手册](../workbench/agent.md) 和 [评估说明](../../evaluation/README.md) 为准。

## 早期任务书与诊断

- 任务书：[B1K 50 任务能力分析](agent-notes/50任务分析.md)、[Task 40 分阶段诊断](agent-notes/task40_check.md)。
- 诊断：[GR00T/B1K 推理专项](agent-notes/groot_b1k_inference_diagnosis.md)、[任务一操作诊断](agent-notes/task1_diagnosis.md)。
- [Stage 1 协作记录](agent-notes/stage1-agent-notes.md)；现行规则在根目录 [AGENTS.md](../../AGENTS.md)。

## 评估与命令速查

- [早期 GR00T 优先任务评估](evaluation/GROOT_EVAL.md)、[旧评估模式](evaluation/GROOT_EVAL_MODES.md)。
- [4090 命令快照](quick-commands/bash_4090.md)、[A100 命令快照](quick-commands/bash_A100.md)。

诊断报告中的运行产物链接指向实验存储，部分早期报告或本机附件未纳入 Git。

## 固定版本代码与计划

以下是已完成的历史迁移材料，不是现行工作台/训练/评估入口。原始字节保存在 [固定提交 `5dfaca6`](https://github.com/goudan009/memory_vla/tree/5dfaca6a43aa010063849771cb2a74b7a41ec3a1/)；当前运行通过现有工作台入口。历史补丁只适用于各自记录的旧基线，不在当前工作树运行。

- [V1.2 已归档的迁移计划 v002–v029](https://github.com/goudan009/memory_vla/tree/5dfaca6a43aa010063849771cb2a74b7a41ec3a1/docs/v1_2/workflow)；当前保留 [v030](../v1_2/workflow/plan-v030.json) 和 [v031](../v1_2/workflow/plan-v031.json)。
- [V1 架构图 PNG 原件](https://github.com/goudan009/memory_vla/tree/5dfaca6a43aa010063849771cb2a74b7a41ec3a1/docs/v1)；[当前结构文档](../v1/README.md)继续提供 SVG 和 DOT。
- 固定版本的工具源码：
  - [install_results_diagnostics_v2.py](https://github.com/goudan009/memory_vla/blob/5dfaca6a43aa010063849771cb2a74b7a41ec3a1/scripts/install_results_diagnostics_v2.py)
  - [install_results_focus_ui.py](https://github.com/goudan009/memory_vla/blob/5dfaca6a43aa010063849771cb2a74b7a41ec3a1/scripts/install_results_focus_ui.py)
  - [install_shared_pose.py](https://github.com/goudan009/memory_vla/blob/5dfaca6a43aa010063849771cb2a74b7a41ec3a1/scripts/install_shared_pose.py)
  - [install_target_attention_ui.py](https://github.com/goudan009/memory_vla/blob/5dfaca6a43aa010063849771cb2a74b7a41ec3a1/scripts/install_target_attention_ui.py)
  - [install_target_mask_pilot.py](https://github.com/goudan009/memory_vla/blob/5dfaca6a43aa010063849771cb2a74b7a41ec3a1/scripts/install_target_mask_pilot.py)
  - [install_target_shift_v004.py](https://github.com/goudan009/memory_vla/blob/5dfaca6a43aa010063849771cb2a74b7a41ec3a1/scripts/install_target_shift_v004.py)
  - [install_visual_grounding_service.py](https://github.com/goudan009/memory_vla/blob/5dfaca6a43aa010063849771cb2a74b7a41ec3a1/scripts/install_visual_grounding_service.py)
  - [workbench_diagnostics_release_v111.py](https://github.com/goudan009/memory_vla/blob/5dfaca6a43aa010063849771cb2a74b7a41ec3a1/scripts/workbench_diagnostics_release_v111.py)
