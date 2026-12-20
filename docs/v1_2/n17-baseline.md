# B1K-2026 / GR00T N1.7 方法版本

方法身份以[版本注册](../../benchmarks/b1k2026/version_registry.py)和具体训练的冻结配方为准。版本号、训练号、权重步数、评估号各自独立。目录存在不代表已训练、已评估或可提交。

| 版本 | 代码位置 |
| --- | --- |
| V0.0 | [原生训练](../../benchmarks/b1k2026/training/worker.py)、[原生推理](../../benchmarks/b1k2026/inference/server.py) |
| V0.1 | [几何提交](../../benchmarks/b1k2026/training/geometry_submission.py)、[空间残差](../../benchmarks/b1k2026/kinematic_spatial_residual.py) |
| V0.2 | [FK 提交](../../benchmarks/b1k2026/training/v02_fk_submission.py)、[全身 FK](../../benchmarks/b1k2026/whole_body_fk_loss.py) |
| V0.3 | [视觉提交](../../benchmarks/b1k2026/training/v03_visual_submission.py)、[视觉编码](../../benchmarks/b1k2026/kinematic_visual_encoding.py) |
| V0.4 | [动作块提交](../../benchmarks/b1k2026/training/v04_lookahead_submission.py)、[速度裕度](../../benchmarks/b1k2026/v04_velocity_margin.py)、[前瞻窗口](../../benchmarks/b1k2026/v04_lookahead.py) |

[工作台入口](../workbench/agent.md)展示当前支持，训练与评估走同一套登记。资源下载使用固定的[清单](downloads/manifest.json)和[脚本](../../scripts/download_v12_resources.py)，不拿 B1K-2025 的资源或观测/动作契约替换。旧迁移、验证详情及裕度文档见[历史证据](../archive/README.md)。
