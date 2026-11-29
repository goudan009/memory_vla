# 项目迁移执行计划

用户于2026-11-29要求：完成全部当前可执行的迁移，保留正在运行的训练、实验和产物，最后逐项说明不能完成的工作及其真实前提。本文是跨会话接续清单，实验记录关联 `Output/B1k2026/v0/v00/workflow/plan-v018.json`。

## 主线与验收

| 节点 | 依赖 | 工作 | 验收 |
| --- | --- | --- | --- |
| preserve-active-run | 无 | 保全 train001 的冻结源码与原作业 | 仅通过工作台 GET 查询；不重启服务、不同步替换源码、不暂停或重启训练 |
| shared-ui | preserve-active-run | 原有页面、JS、CSS、图标归入 workbench/ui，旧位置兼容 | HTTP URL和页面内容不变；旧路径读取及发布清单包含真实目标；不新增前端 |
| shared-resources | shared-ui | 资源浏览、下载、跨机传输及设备状态归入 workbench | SSH传送的源码仍可在无仓库、无安装的隔离进程执行；不启动真实下载/传输 |
| shared-jobs | shared-resources | 公共训练/Benchmark作业管理与远程RPC明确归属 | 旧导入/CLI、源码快照清单、队列和现有作业协议兼容 |
| benchmark-boundaries | shared-jobs | 清理剩余B1K专属启动逻辑与公共契约混放 | 不改变任务/权重白名单或其他Benchmark协议；新产物任务分层读取一致 |
| docs-and-validation | benchmark-boundaries | 更新架构、当前配方与限制，回归及独立审查 | 按测试环境执行HTTP/UI/CLI/包构建/远程源码测试；记录跳过/缺失项，提交main |
| deployment-and-runtime | docs-and-validation | 部署及真实GPU链路验收 | 不干扰活动作业；未部署、未实跑部分单独列出，不以单元测试代替 |

训练自然结束后的checkpoint/report核对与上述本地迁移并行。原训练保持Task40、180/20、两A100、Batch64、6000步、每2000步保存；不修改研究方案。

## 完成记录

- B1K-2026数据、训练、推理、评估、Isaac仿真和N1.7/B1K协议契约归入 `benchmarks/b1k2026/`；LIBERO数据、训练、评估和Workbench入口归入 `benchmarks/libero/`。旧Python入口仍指向唯一实现。
- Workbench现有UI静态文件在 `workbench/ui/`；旧URL路径保持相对symlink。HTTP server、设备状态、资源存储/下载/传输、训练与Benchmark通用作业控制、checkpoint备注/标注存储、实验目录读取分别有 `workbench/` 下的canonical实现。
- 远程资源传输回归在无仓库checkout/无PYTHONPATH的隔离子进程执行序列化源码，成功通过；共享作业控制旧入口仍兼容。
- 公共A100训练远程RPC现归 `workbench/jobs/training_remote.py`，旧 `train/dashboard_remote.py` symlink仍供现有序列化和部署入口读取。B1K-2026评估配置、评估数据身份、native artifacts与LaunchManager mixin已抽到 `benchmarks/b1k2026/evaluation/workbench.py`，共享旧启动器仅组合该adapter。
- 新B1K-2026任务级 `eval/taskNNN/evalNNN` 已同时用于产物恢复、HTTP artifact读取和受保护清理发现；旧扁平eval路径仍只读兼容。对应HTTP读取回归覆盖两种路径。
- 最新本地回归：256 passed、7 skipped、2 deselected（两项历史V2证据测试依赖本checkout缺失的 ignored `Output/test_02/experiment_01/evidence/evaluation_protocol-v003.json`）；Workbench适配Node 12/12通过，下载UI测试通过；Python compileall、wheel构建和 `git diff --check` 通过。wheel含canonical Workbench/B1K包与UI资产。
- docs、Skill和CPU CI sparse-checkout/编译范围已更新至新canonical目录。检查时间 `2026-11-29`，原正式训练仍运行中，最新只读GET为3125/6000、PID3695809、A100 GPU0/1、不可删除。

## 明确未完成项及前置条件

- **不能现在部署到8765或同步新的A100源码快照**：活动正式训练依赖其原冻结源码；必须等该作业自然终态，确认不再读取服务/快照后，才可按工作台手册发布并验收。
- **不能宣称训练/权重/闭环验收完成**：train001最新3125/6000。最终检查点完整性、训练报告和真实推理/仿真闭环都须等原训练完成并有可用检查点；本次没有启动新训练或评估。
- **本机不能运行Playwright浏览器测试**：Playwright依赖未安装。资源规则要求复用登记环境或工作台配方；当前没有已登记浏览器环境，因此未自行安装。CPU CI已有浏览器job可在GitHub运行。
- **不能完成远端部署状态验收**：更改尚未发布到8765/A100；远端部署和GPU运行验收受上述活动作业保护条件约束，不以本地测试代替。

其余本地源码组织、兼容入口、文档、测试与打包工作已完成本轮可执行部分。代码仍有刻意保留的混合dispatch文件（例如 `evaluation/scripts/groot_web_launch.py`）；继续拆分需要把同一共享服务器中的旧Benchmark分支与接口一起迁移并验证，不是单纯文件搬移，留作后续独立slice，不阻挡当前改动的本地验收。

## 保留的边界

- 用户要求重构代码归属，不移动模型权重、数据、仿真安装、历史训练或评估产物。
- 模型实现可保留明确命名的 `src/<model-family>` Python包；不能为凑目录树而破坏公开包名、checkpoint自动加载类或冻结源码。
- 保留旧入口并不代表两份实现。兼容入口只加载唯一源码或指向同一静态资源。
