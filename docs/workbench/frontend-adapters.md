# 共用工作台前端与 Benchmark 适配

训练、推理评估、结果查看沿用 B1K-2025 的页面与交互。B1K-2026 与 LIBERO 不维护独立的训练页或结果渲染器。

| 层 | 入口 | 职责 |
| --- | --- | --- |
| 训练组件 | `workbench/ui/training/dashboard.html`、`dashboard.js`（旧 `train/` 路径为symlink） | 运行总览、历史、配置、Loss、Checkpoint、参数、日志 |
| 推理评估组件 | `workbench/ui/result_viewer.html` | 独立启动推理、服务列表与选择、运行总览、预检与提交、结果列表、回合、视频、参数、日志 |
| Benchmark 边界 | `workbench/ui/workbench_adapters.js` | API 路由、设备范围、原始数据到共用字段的转换、能力声明 |
| 导航与标注 | `workbench/ui/benchmark_workbench.js` | Benchmark 切换、结果读取、按 benchmark/run/episode 保存备注 |
| LIBERO 配置 | `workbench/ui/libero_workflow.js` | 套件、任务、权重、回合与时长字段，挂载到共用评估表单 |

## 数据约定

`window.workbenchBenchmarks.get(id)` 返回一个适配器：

- `training.devices` 是该后端支持的设备；`api(action, device)` 生成请求地址。
- `training.jobs(rows)` 隔离记录；`job(raw, detail)`、`detail(raw)`、`options(raw, context)` 转为共用字段。
- `training.summaryDetails(raw)` 声明运行总览是否需要读取详情来补齐真实指标；只有运行中的记录触发，不要求后端列表重复返回完整日志。
- `results.normalize(raw)` 输出 `_folder`、`_raw`、`_benchmark`、`_episodes`、`_videos`、`_video_urls`、`_logs`、`_facts` 和统计值。
- `results` 的记录通过 `_capabilities` 限定实时预览、旧版人工评价和删除接口。后端未支持的操作不启用。
- `launch.api` 指定作业查询接口；`selfManaged` 表示后端自行加载推理策略；可用 `normalize(detail)` 转换作业与日志。
- `launch.form` 声明共用评估表单支持的设备、运行方式、协议、轮数和字段编辑能力；`launch.request(values, context)` 将公共表单值转换为后端请求，并核对所选服务与 checkpoint 身份。界面仍使用同一个 `launch-new` 表单和预检/提交入口。

原始记录保留在 `_raw`。缺少 Loss、Epoch、Q 或成功率时显示未记录，不合成指标。N1.7 结构化权重身份转换为页面使用的 checkpoint 路径，同时保留 run、累计 step 与 SHA256。只有 checkpoint 索引完整且归属一致时，才提供权重跳转。

2025/2026 的缓存以 benchmark 与 device 分开，异步回复必须匹配当前范围。两者数据、输出路径与协议保持独立，复用的是组件与交互。

2026 同样使用「启动推理 → 选择就绪服务 → 配置评估 → 检查配置 → 启动评估」。训练沿用同一套四步配置、Loss、Checkpoint、参数和日志；推理沿用同一套设备、权重、服务选择；评估直接复用 2025 的任务、运行方式、GPU、种子、备注、录像和预检控件，不再保留独立的 `launch-n17` 表单。不同 Benchmark 各自保留表单草稿，切回 2025 恢复多轮、双卡和阶段恢复等原有选项。

`/api/inference` 携带 `benchmark=b1k2026&device=local|a100` 接入 N1.7 原生推理；2025 仍按原设备路由。评估显式传 `use_existing_policy=true`，验证服务的精确权重、任务、指令和进程身份；仿真 GPU 与推理 GPU 分开选择。2026 支持多轮，每轮每环境一回合；单卡双环境要求两个同权重、同任务和指令的独立就绪服务，实例分别指定，逐回合种子互不重复。共用录像速度控件提供 2/16/32/64 倍速，对应每 3/24/48/96 个控制步保存一帧、20 fps；模型观测、动作和仿真步数保持不变。关闭录像时不向原生评估器传 `--write-video`。复用 UI 不会将原生 WebSocket 协议转换为 2025 的 ZMQ 协议。评估结束保留独立推理服务，有活动评估依赖时拒绝关闭该服务。

2026 的结果详情和运行总览复用「暂停评估」「继续评估…」「追加回合」「删除评估」按钮。后端 `management` 声明单条规范记录的可用操作；`launch.resumeRequest` 固定原权重、任务、指令、源码与数据身份，允许更换同身份就绪服务。追加使用原 job ID/评估目录，在新的 `envNN` 子目录保存回合，保留原成绩、视频和备注；支持追加任意正整数回合，包括双环境只追加一回合。新预算和种子游标写入 `job.json` 的 `resume_history`。删除通过原 `/api/launch/delete` 先预览，再提交目录摘要与确认；拒绝活动或仍在清理的记录，只永久删除所选单次评估目录，不触及 checkpoint。历史非规范目录只读。

实验目录按「版本系列 → 具体版本 → 训练01 → Step → 评估01」组织，例如 `V0 → V0.0 → 训练01 → Step 2000 → 评估01`。训练优先使用登记的正式训练序号；长 run ID、原目录和说明在节点详情中保留，导航仍传原始身份，不重命名磁盘产物。

训练与结果页也使用共用显示规则：版本显示为 `V0.0`，登记过的训练显示为 `训练01`，评估在同一权重范围内按创建顺序显示为 `评估01`。搜索和跳转仍使用完整身份，筛选不会重排评估序号。原生结果适配保留服务连接、推理 GPU、仿真 GPU 与实际协议，不能因字段未映射而显示成历史记录。

2026 当前新建训练入口使用后端固定配方。任务、组件冻结、种子和训练参数按模板显示并锁定；不支持的排队、共卡控件不展示。工程检测摘要显示实际的 2 步暂停 / 4 步停止，正式预算另存于完整配方。训练内验证按真实 `eval_strategy` 显示；没有验收记录时显示待验收，不提前标成已通过。切回 2025 时恢复相应编辑能力。LIBERO 自行加载策略，不显示其他 benchmark 的模型服务连接区。

## 扩展其他 Benchmark

1. 提供或确认后端 options/jobs/detail/preview/start 与产物接口。
2. 在 `workbench_adapters.js` 注册数据适配器，明确设备与支持的操作。
3. 把特有配置字段挂到共用训练步骤或评估表单；继续使用同一套预检、编辑失效、提交和导航流程。
4. 接入 selector 和读取路由；补充真实字段形状的适配测试与共用页面浏览器测试，不复制整页 UI。

适配层不会自动实现后端缺少的暂停、续跑、删除或跨设备能力。B1K-2026 的上述管理操作已通过原生后端接通；LIBERO 未声明的管理操作仍关闭。2025 保留已有功能。

## 2026 正式记录与检测记录

2026 从 V0.0 开始，不再接受 V1.2 新请求。实验管理隐藏科研实验文档和显式标为 `engineering_test` 的短程检测；训练列表也只显示正式记录。不按训练步数推测用途，正式训练刚完成四步仍会显示。

检测通过后，经受保护的训练删除入口预览、确认并传 `permanent=true`，可永久清理已退出的工程作业及其精确关联的终态评估。先保留不含权重的小型证据归档；四卡预检还先完整核验 checkpoint，再写入 `training/b1k2026/preflight_evidence/`。后续正式请求仍校验原配方、源码和数据摘要，不依赖已删除的临时权重。训练页展示这项检测状态，不能据此声称模型任务成功。现有入口不在 GET 查询时自动删除记录。

退役 V1.2 的清理同样通过 `/api/launch/delete` 的 `version=V_1_2` 专用预览和摘要确认，只删除其专属评估目录。共享官方底座和实现源码保留。已验收的原生运行只留少量元数据及结果摘要，继续校验当前运行环境，不保留旧录像。

2025 的 Task40 仿真阶段恢复入口与上述记录清理独立，继续保留。2026 已支持暂停后补完剩余独立回合或追加回合；从某个仿真阶段恢复同一回合仍未验收，能力接口保持 `evaluation_resume.available=false`。不能把 2025 恢复文件用于 2026。

## 验证

`node --test tests/workbench_adapters.cjs` 检查数据隔离、checkpoint 身份、缺失指标、在线 Loss、备注回显，以及公共表单到原生单/双环境请求的转换和服务绑定。

`node tests/workbench_layout_browser.cjs` 用拦截接口检查 1440、1024、768、390、320 宽度，以及三种 benchmark 切换、共用训练详情、精确权重跳转、预检失效、结果与备注；还核对原生多轮/录像倍速、双环境独立端点、追加跳转与数量编辑失效、删除预览与摘要确认，以及切回 2025 后预算和表单草稿的恢复。`tests/test_b1k2026_evaluation_controls.py` 使用临时产物核对追加不覆盖、种子、录像采样、删除边界、暂停信号转发及 HTTP 重载恢复。测试不启动真实训练或评估。

旧版 UI 测试中仍有依赖已移除的独立页面、旧文案及不完整 DOM 替身的断言，尚未全部迁移。后端回归中的两项检查因缺少历史文件 `Output/test_02/experiment_01/evidence/evaluation_protocol-v003.json` 未通过；不补造历史实验凭据。
