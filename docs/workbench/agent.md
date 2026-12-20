# 工作台操作：页面、CLI 与 MCP

页面、CLI、MCP 共用登记、作业及结果。先查 benchmark、设备和 checkpoint，再用已登记能力的预览、确认、提交和查询。

| 操作 | 对应入口 |
| --- | --- |
| 查可用设备和作业 | 页面设备区；CLI `memory-workbench status`；MCP 查询 |
| 训练 | 页面训练列表；CLI `train`；HTTP `/api/training` |
| 推理 | 页面推理列表；CLI `infer`；HTTP `/api/inference` |
| 正式/阶段评估 | 页面评估列表；CLI `eval`；HTTP `/api/launch` |
| 预检、数据与仿真诊断 | 已登记能力；HTTP `/api/benchmarks` |

CLI 配置及命令见[CLI 手册](../../workbench-cli/README.md)，MCP 配置见[MCP 手册](../../workbench/mcp/README.md)。使用对应入口的 `options/jobs` 查实时能力，用 `preview/start` 提交该入口认可的配置。回执不确定时先读登记，避免重复提交；按钮和预览不是运行证据。当前科研用 A100 训练和推理、4090 仿真，实际设备与能力见[设备说明](../../train/DEVICES.md)以及实时状态，不中断已有作业。

- [训练和续跑](n17-training-lifecycle.md) · [评估与结果](evaluation_workflow.md) · [数据和资源](resource_management.md) · [部署](install-app.md)
- [实验登记模板](agent_experiments.md) · [前端适配](frontend-adapters.md) · [夜间协作](night-operations.md)

工程预检不计论文样本。旧 benchmark 按旧协议，不套用 2026 原生参数。需要查完整的旧 API 样例或部署回执，可用[旧执行手册](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/docs/workbench/agent.md)；历史配方不是新提交授权。
