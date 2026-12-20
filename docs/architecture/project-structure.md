# 项目结构

| 目录 | 职责 |
| --- | --- |
| `workbench/` | 唯一的页面、HTTP、MCP、调度和产物查询 |
| `benchmarks/b1k2026/` | 当前主线；数据、训练、推理、评估、Isaac 仿真 |
| `benchmarks/libero/` | LIBERO 适配 |
| `src/` | 旧 N1.6、V2.1 模型与 N1.7 兼容包，仍有调用 |
| `train/`、`evaluation/` | 共用入口、仍在使用的混合适配和旧协议 |
| `configs/`、`env/`、`tests/` | 配置模板、运行环境、回归 |
| `Output/` | 正式实验登记及 checkpoint/评估索引 |
| `reports/` | 只读历史证据与恢复索引 |
| `outputs/` | 本机状态及部分旧收据，与 `Output/` 分开 |
| `paper/` | 稿件、计划、证据追溯 |

工作台管理作业、设备与结果查询，不复制算法。V0.0–V0.4 共用同一 N1.7 benchmark，不为每版复制训练、推理或评估。详见[方法索引](../v1_2/n17-baseline.md)。

## 源码和产物各有身份

正式源码从固定 Git 提交打包，以清单及文件校验值冻结；工作台升级不会自动改变已有作业的源码。正式结果按版本、训练号、权重步数、任务、评估号登记：

```text
Output/B1k2026/v0/v02/train001/
  run.json
  data_manifest.json
  step020000/checkpoint/checkpoint_manifest.json
  step020000/eval/task040/eval001/evaluation.json
```

训练记录绑定配方和源码；数据清单绑定切分与来源；权重清单绑定步数与校验值；评估记录绑定权重、场景/种子和作业。实际权重、视频、轨迹在设备存储，通过索引访问。不改历史产物路径，不混合索引和历史证据。详见[数据和资源](../workbench/resource_management.md)与[历史证据](../archive/README.md)。
