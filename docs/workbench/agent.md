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
- [实验登记](#experiment-records) · [前端适配](#benchmark-adapters) · [夜间协作](#night-operations)

工程预检不计论文样本。旧 benchmark 按旧协议，不套用 2026 原生参数。需要查完整的旧 API 样例或部署回执，可用[旧执行手册](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/docs/workbench/agent.md)；历史配方不是新提交授权。

<a id="benchmark-adapters"></a>

## 共用界面与 Benchmark 适配

2025、2026 和 LIBERO 共用工作台和作业管理；各 benchmark 的任务、模型角色、设备、协议及结果字段由对应适配器声明。表单读 API 实际能力，切换时不沿用不兼容的模型、场景、种子、推理协议或设备；不支持的字段不发送，未验收不写可用。LIBERO 自行加载策略，原生链路分别登记推理和评估。修改时核任务模型选择、运行和失败记录、历史入口以及桌面与手机交互。[原字段约定及验收](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/docs/workbench/frontend-adapters.md)。

<a id="experiment-records"></a>

## 实验登记与简短交接

现行执行状态以工作台登记和真实作业回执为准。旧 `Output/test_NN/experiment_NN/` 仍按原命名读取 `task.md`、`progress.md`、`workflow/plan-vNNN.json` 和 `report.md`。计划列研究问题、对照、预算、验收、主线 `mainline`、直接依赖 `nodes[].after` 与节点验收 `acceptance`；更改时增版本并写原因，不覆盖旧计划。

交接只记实际完成量及口径、下一步、机器、作业 ID、来源、权重和配置身份。查询结果区分未记录、正在跑、已完和受阻。旧报告可用 `result.md` 放短结论、用 `report.md` 放实际对照与证据索引。模板的确切字段、示例和旧看板规则见[原实验记录模板](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/docs/workbench/agent_experiments.md)。

<a id="night-operations"></a>

## 夜间协作与 Git 同步

云端整理已批准的计划和证据，执行端读工作台实时状态并调用同一预览、提交和查作业路径。计划只在授权范围与有效期内执行，不自行改配方、实验预算或评价口径；GitHub 新提交和设备空闲都不等于新授权。资源不足走已有等待机理；提交结果未知先查已登记作业，不能重发或把预览当运行。

同步沿用共同 Git 锁及 `scripts/workbench_git_sync.py`；保持已有作业冻结源码、无关改动与原始产物。同步不触发部署或重启，不自动覆盖重叠冲突。原使用说明、检查命令及权限边界见[原夜间协作规范](https://github.com/goudan009/memory_vla/blob/5fcea2fcdfc2aaf45ee436766b477e9bb01305a6/docs/workbench/night-operations.md)，本地证据见[训练归档](n17-training-lifecycle.md#training-archive)。
