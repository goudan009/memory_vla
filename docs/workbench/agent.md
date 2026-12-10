# 训练、推理与评估的工作台执行手册
官方 GR00T N1.7 150000 步评估产物使用 train_official/step150000 谱系；运行时仍传 model_role=official，评估结果由统一 resolver 写入该谱系下的 task-scoped eval 目录。

在 4090 仓库所在主机使用 `http://127.0.0.1:8765`。设备的训练、推理与仿真能力见 [设备说明](../../train/DEVICES.md)。实际在线状态、支持任务、GPU 和路径以当前 API 响应为准。

Agent先完整读取 [robot-vla-experiment-ops](../../.agents/skills/robot-vla-experiment-ops/robot-vla-experiment-ops/SKILL.md)，其规定执行、设备用途和验收；本手册只说明工作台接口。具体配方及授权以当前实验任务为准。2025 推理接口支持 A100 和 RTX 6000 Ada；2026 独立推理支持 A100 和本机 4090（`benchmark=b1k2026&device=a100|local`），推理与仿真分别选择设备和 GPU。所有 Benchmark 共用前端组件和后端公共服务；差异通过能力声明、字段扩展和原生协议适配接入，不另建页面或工作台后端。同功能交互保持一致，能力差异不等于允许维护多套流程；切换与验收边界详见 [前端适配](frontend-adapters.md)。

新部署时，将 [设备模板](../../configs/workbench_devices.example.json) 和 [外部源码模板](../../configs/workbench_sources.example.json) 分别复制为 `configs/workbench_devices.json` 和 `configs/workbench_sources.json`，填写实际 SSH 地址和绝对路径。这两个本机配置受 Git 忽略规则保护。HTTP 服务可用 `systemctl --user enable --now /实际仓库/scripts/systemd/memory-vla-web-8765.service` 持久启用；其 `KillMode=process` 保留独立作业进程，服务重载后从持久身份记录恢复查询。

Task 40 的采集和检查点恢复还需要实验存储中的仿真检查点、历史决策前缀和策略权重。仿真入口随源码提供。采集默认从 `Output/test_01/experiment_01/checkpoints` 读取锚点，从 `Output/task40_memory_overnight/replay/original_step4000` 读取权重元数据，并使用 `Output/test_01/experiment_09` 作为实验目录。

## 查看资源并分配任务

**用户资源分工（2026-12-09）：训练和推理服务使用 A100；4090 专用于仿真评估，不在4090加载推理或训练权重。A100 训练卡可共驻推理服务，依据实际显存余量、已验收加载峰值和训练波动预留空间，不因已有训练进程机械拒绝共卡，也不抢占或暂停正式训练。** 若余量不够则复用其他A100卡或既有队列；专项纯前向诊断属于推理而非仿真评估，遵循同样分工。

1. 读取 `GET /api/services`。当前顶层 `local` 对应 4090，`remote` 对应 A100，`a6000` 对应 RTX 6000 Ada。结合 `ok`、`checked_at`、GPU 显存、利用率和进程判断状态。离线、监控失败或数据过期时按未知处理。
2. 查询相关设备的 `options` 和 `jobs`。核对目标任务的数据、权重、源码和仿真是否就绪，同时检查已提交、排队和加载中的作业。将 GPU 编号和设备一起记录，核对已占用及即将使用的显存。
3. 优先复用相同任务和配置的已有结果、作业和就绪服务。推理服务按设备、权重、源码、历史模式和服务状态核对，评估端点还应从仿真设备可达。训练的权重等保存完成后再用于推理，推理就绪后再提交依赖它的评估。
4. 优先让无依赖的训练、推理或评估在合适的空闲设备上并行。在支持的设备上，按同类配置的显存峰值、模型加载峰值和实际吞吐选择多卡、单卡双环境或共卡。给波动和后续阶段留出显存。容量未知时先使用已验证的并发；确需提高时，从小规模验证起。保留任务范围、训练预算、验证划分和评估回合、实例、种子与协议。现有作业优先保留，避免争抢 GPU 或抢占端口。
5. 有余量时提交已明确要求、相互独立且能放下的下一项。当前无合适设备时使用已有排队功能，例如训练的 `enqueue` 和评估的 `wait_for_gpu`。在资源释放、作业完成或故障后重新查资源，再调度后续任务。
6. 每批评估或诊断结束后，核对本次启动的推理服务。按设备和端口确认没有运行中、排队中或已安排续跑的作业依赖后，及时通过工作台停止该服务，并复查端口和显存是否释放。仍有依赖、用户要求保留或归属不明的服务不停止；不要仅凭 GPU 利用率判定服务空闲。

旧Benchmark入口`v2_train`/`v2_evaluate`的仅started标签、固定1000步及离线评分/机制诊断均为历史实验细节，不是当前执行步骤，也不授权重启旧配方。V2.1划分和预算见当前task；正式训练按已批准用途和预算分类，不设通用最少步数。

## 调用工作台接口

Agent 新建训练填写 `notes`（简短版本与关键改动），新建2025评估填写 `run_tag`（英文数字及 `._-`，如 `v2_1-n16-baseline-task40`）；通过已有 checkpoint 备注及回合备注接口补充精炼中文说明。续跑保留原备注。备注规则见 Skill「简短作业备注」，不改原身份和输出路径。

历史2025训练身份分为方法版本、测试号、实验号和独立训练号。规范 run ID 为 `v2_1__test02__exp01__run001`，checkpoint 再追加累计 optimizer step，如 `__step003000`；对应目录为 `Output/test_02/experiment_01/`。`V_1` / `V_2_1` 是展示名，`v1` / `v2_1` 是 ID 前缀。2026使用后文专属的 `b1k2026__v0__v00__trainNNN`，不发送旧测试号、实验号或run序号。源码模块名 `v2_1_groot_memoryvla` 和 CLI 的 `--source-version v2_1` 只是代码入口，不是模型版本登记。

工作台 `options.model_versions` 是唯一可启动版本目录；新训练必须显式传已登记的 `version` 与 `run_id`。preview/start 校验版本登记、版本与 ID 一致、目录唯一；身份缺失或校验失败即停止，不得猜编号或换旧入口绕过。通用训练表单分别填写模型版本、测试编号、实验编号和独立训练次数；V2.1 仍走专用入口。方法小版本（如未来的 `V_2_2` 或 `V_2_1_1`）只有在用户确认其方法含义并登记后才可用，实验编号、seed、重训次数、恢复作业和工程修复都不能自动增加版本。历史已核实的 `V_12_memory_task40_train01/02` 仅显示映射到 V1/Exp12，原作业 ID、配置和目录不改。

自动配对队列和独立分支续训同样必须携带 `test_id` / `experiment_id`；旧记录缺失这两个字段时不得推测并创建新 run。所有入口均以 `train/run_identity.py` 校验身份。

普通闭环评估支持 `repetitions`（正整数，默认1）和 `episodes_per_gpu`（每轮每卡回合数，默认单卡10、双卡各5），CLI 对应 `--repetitions`、`--episodes-per-gpu`。默认设置下5轮共50回合，仍归入一个评估目录。实例ID仍为0–9；多回合按环境的原生实例分区循环，保存每槽配额、偏移和逐回合seed。sequence/random模式为同一实例后续回合产生新seed，fixed模式的重复不能作为独立随机样本。单卡、双卡继续评估保留原实例池、环境身份与各槽偏移；剩余或追加回合数小于原环境数时只启用有配额的环境，支持仅再跑1个回合。旧版单轮续跑规则保持兼容。

评估暂停后保留已有成绩、日志、录像和备注，不会自动续跑。点击「继续评估…」可选择补完原计划，或填写本次再跑的回合数；完成的记录可点击「追加回合」。继续评估先调用 `POST /api/launch/preview`，确认后调用 `/api/launch/start`，请求为 `{"resume_from":"评估相对目录"}`，追加指定数量时增加 `additional_episodes`（正整数，CLI 为 `--additional-episodes`）。例如已有12个回合、本次再跑5个，累计目标变为17个；预算调整记入 `configuration.resume_history`。沿用确切checkpoint、协议和seed顺序，继续写入原评估目录。历史 `cancelled` / `resume_allowed:false` 记录仍可主动继续。旧 `/api/launch/finish` 兼容入口仅将无活跃进程的中断记录留在 `paused` 状态，不再永久禁止续跑。本地和远端设备均适用。

评估结果的回合表及录像详情均可编辑独立「回合备注」，无需先选择失败分类。同一回合的备注在两个入口同步，切换回合和页面自动刷新保留未保存草稿；保存后刷新页面仍可读取。接口为 `GET /api/episode-notes?run=评估相对目录&episode_index=回合编号` 和同路径 POST（`run`、`episode_index`、`notes`，最多2000字符，空文本清除备注）。备注保存在原评估目录的 `episode_notes/`，不修改成绩、回合日志或人工失败分类。

「新建训练」按实验与模型、数据任务、GPU 与验证、参数与启动四步填写，步骤之间保留输入。最终页汇总实验身份、起始权重、任务数量、资源和预算；高级参数按优化器、记忆、验证和消融分组折叠。检查配置只做预检，启动或排队仍需点击对应按钮；修改配置会清除过期检查结果。训练记录中的断点续训入口保持独立。

V_2_1 训练指标在工作台查询时转换为共享展示字段：Loss 沿用已记录的 `fm + state_weight × state`，显存字节转换为 GiB，验证 `fm` 显示为验证 Loss。原生训练的吞吐按日志区间的样本增量和耗时计算，ETA 采用最近50个优化步覆盖的日志区间均值，包含区间内保存和验证耗时；旧入口继续使用逐步计时。每10步记录的 Loss 标为「记录点 Loss」，未记录 Epoch 的作业禁用 Epoch 曲线；已有 Epoch 只按实际记录汇总。所有转换只影响查询响应，不改原日志、训练配置或运行中的源码快照。

删除训练记录时，可选择是否同时永久删除输出目录。未勾选时保留权重和日志；勾选后直接删除该次训练的输出目录，不移入 `.trash`，无法恢复。删除评估直接永久删除该次评估目录（结果、录像和回合备注），本机和远端及其本地缓存采用相同规则。仍在运行、清理或验证中的任务须先停止，训练共享输出目录仍只允许删除记录。此规则不改变单独删除 checkpoint 或台账文件的回收选项。

早期 V_2_1 Stage1/baseline 的训练源码快照只包含记忆模型推理入口。对这类 checkpoint，工作台优先推荐已同步的兼容推理源码；启动器也检查该兼容性，必要时使用 `deployments/web_live` 并冻结为独立推理快照，实际路径和哈希保存在服务记录中。原训练源码和 checkpoint 保留；缺少兼容源码时，预检明确提示先同步源码。

实验台账的「数据权重」页支持逐层打开实际目录、当前目录文件名筛选、分页和 UTF-8 文本预览（最多 64 KiB），二进制权重显示文件信息，可继续查看同目录配置。磁盘卡片实时显示所在设备的总容量、已用与剩余空间；设备不可达时保留带有「上次扫描」标记的数据。目录总占用按需点击「统计目录大小」，浏览时不递归扫描整个数据盘。

「添加已有目录」登记本机或已配置远端上已有的数据 / 权重文件夹，不执行上传或复制；登记保存在 `outputs/registry_resources.json`，重新扫描后仍保留。在目录内可新建文件夹，删除文件或文件夹时移入同级 `.workbench-trash`，页面提供恢复刚删除项目的入口。回收站仍占用磁盘，存储根目录不能删除，恢复时不覆盖已有同名数据。

资源页另提供固定配方的历史测试产物永久清理：只覆盖明确列出的旧 `outputs/` 产品及 `Output/test_01|02|04/experiment_NN` 运行产物；保留 `Output/B1k2026`、当前训练、Git跟踪文件、旧目录中的源码/脚本/工作流/恢复锚点、共享元数据、数据集、模型和部署快照。必须先预览精确清单和摘要，输入 `DELETE LEGACY ARTIFACTS` 后才可提交；提交及后台执行会再次检查本机实时作业、文件身份和活动进程。运行中的旧同步 watcher 只有在预览明确列出精确进程身份后才会停止。每次执行在 `reports/resource_cleanup/<id>.json` 留回执；不可读、跨挂载点、软链接或发生变化的目标会被拒绝或跳过。GUI、HTTP和CLI共用清理后端；无需为历史清理重启服务；若部署确需重载，遵循下述独立进程维护原则，而不是以存在活动训练作为阻塞条件。

尚未重启的旧服务可能在内存保留已清理的终态作业。CLI `resource cleanup-reconcile ID --local-repo /实际仓库` 只对该次清单中被删除、且旧服务实际报缺失的 `logs/<job-id>.log` 写极小清理说明占位，并保存回执；不恢复结果、权重或视频。新版作业查询直接兼容终态日志缺失，活跃作业日志缺失仍报错。历史引用修复完成后再次查询 jobs 验证，不能把删除成功当作工作台功能验收。

资源接口为 `GET /api/registry/storage`（`action=hosts|disks|browse|size`，`host=4090|A100|A6000`，浏览时传绝对 `path`，可附 `query`、`offset`、`limit`），以及同路径的 POST（`action=register|mkdir|trash|restore`）。远端使用既有 `configs/workbench_devices.json` 的 SSH 配置，浏览和预览限制在已登记资源与数据存储目录中。

单个 checkpoint 可在训练详情「权重、备注与控制」、推理权重选择、评估模型服务和评估结果「Checkpoint 备注」中编辑备注。同一设备、同一绝对路径共用一份备注，训练运行备注仍独立保留。填写后点击「保存备注」，清空再保存可删除；未保存的输入在本次页面自动刷新、切换权重时保留。备注存储于工作台 `outputs/checkpoint_notes.json`，不修改远端权重、训练配置或评估成绩。接口为 `GET /api/checkpoint-notes`（备注和设备映射）、同路径 POST（`device`、`checkpoint`、`notes`，最多2000字符）。旧结果缺少 checkpoint 或设备来源时不能编辑，需先核对身份。

训练详情「权重、备注与控制」选中已保存权重后，可点击「删除此 checkpoint」，仅移除所选权重文件夹，保留训练记录、其他权重、备注及历史评估。默认移入同级 `.workbench-trash`（仍占磁盘），可在页面撤销刚才的回收；勾选「永久删除」会实际释放空间且无法恢复。正在被训练、排队、验证、推理或评估使用的权重不能删除；训练活跃时保留最新恢复断点。删除终态训练的最新断点会影响该步续跑，不将旧模型与最新优化器状态重新配对。接口为 `POST /api/training/checkpoint-delete`：先传 `device/run/arm/checkpoint/preview:true`，确认后用返回的 `expected_checkpoint`、`confirm:true` 及可选 `permanent:true` 提交，提交时重新核对占用。回收撤销沿用 `/api/registry/storage` 的 `restore`。

已安装 `memory-workbench` 时，可直接使用 `status`、`train|infer|eval options/jobs` 和 `train|infer|eval preview/start -f <配置.json>`。CLI 的 `start` 会先预检，再通过同一工作台 API 提交。安装和用法见 [工作台 CLI](../../workbench-cli/README.md)。

| 任务 | 接口前缀 | 设备和参数来源 |
| --- | --- | --- |
| 训练 | `/api/training` | `options?device=a100` 或 `a6000`。核对任务数据、权重、`gpus`、验证配置和训练预算。请求字段见 `train/dashboard.js` 的 `parameters()` |
| 推理 | `/api/inference` | `options?device=a100` 或 `a6000`。核对目标设备上的 `checkpoint`、`source_dir`、`python_path`、`gpu_index`、端口和历史模式。字段见 `collectInferenceRequest()` |
| GR00T/B1K 评估 | `/api/launch` | `options?device=local` 或 `a6000`。核对 `ready`、任务、`policy_host` / `policy_port`、`mode`、协议、回合数、实例和种子。字段见 `collectLaunchRequest()` |
| Benchmark 面板已有任务 | `/api/benchmarks` | 先从 `options` 核对当前支持的任务和设备。请求字段见 `evaluation/scripts/benchmark_workbench.js` |

两个 `collect` 函数位于 `evaluation/scripts/result_viewer.html`。设备选择型接口的 GET 请求通过查询参数指定 `device`，对应的启动 POST 将 `device` 放在 JSON 内。评估的 `GET /api/launch/jobs` 汇总本机和远程记录。

### V0_0 / N1.7 / B1K-2026 原生链路

2026-12-03 用户确认的科研默认：后续完整任务使用 public indices 0–9，每个不同实例一回合，跨 checkpoint 固定实例配对；仅换 seed 不算不同实例。旧批次若只有两个实例各重复五次，保留记录并明确标为重复诊断。阶段多起点评估须有不同 episode/真实物理状态及逐来源认证，不能把8180同快照重复当作泛化。评估结束先提供客观计数、来源、实际控制步数和准确批次/回合视频入口，标记“待人工视频核查”；用户看视频前不自行定性行为或失败原因。本段优先于下文历史同场景诊断默认。

统一评估默认每配置10个有效回合：单卡双环境、每环境5回合。原生 `rollouts=5` 为每环境预算，双环境合计10；`rollouts=10` 会运行20回合。阶段诊断允许同卡双环境共享 `connection-v1` 服务，两环境独立恢复同一认证场景（`instances=[0,0]`），seed42–51交错分配；完整任务仍使用不同公共实例。工程冒烟须传 `engineering_smoke=true` 与已登记独立工程号 `engineering_id`，不入科研分母。阶段诊断独立统计成功/有效、无效尝试、未到达，Q不适用；暂停后只补原计划剩余有效单元。正式10回合调度未实测验收前，不发布后续队列。

A100 的2026训练显式使用 `benchmark=b1k2026`；GET参数与POST请求均携带该字段，`device=a100`。不带benchmark的历史入口仍保持原路由。代码通过同一`/api/training/sync`同步到独立`deployments/b1k2026_live`，启动时冻结源码快照；严格恢复沿用该快照。当前用户批准并已启动的是两A100 Task40：180/20、2×microbatch8×accum4=64、torchcodec、BF16、6000 optimizer steps、每2000步完整保存，示例见 `configs/b1k2026_task40_two_gpu.example.json`。已通过100步两rank更新及严格暂停恢复预检，归档凭证需匹配配置和训练执行源码。原四卡示例只作为历史可选配方，不代表当前作业。正在训练时不得同步替换其冻结快照。

N1.7 新版数据游标在独立spawn CPU进程预取下一分片，`dataloader_num_workers`仍为0；原分片种子、排列及cursor-v1保持不变，断点只记录已消费位置，不记录预取进度。视频解码器缓存须在子进程重建。已有冻结作业不会自动获得优化；用户授权工程迁移时，先保存完整断点，再经同一resume接口显式传`expected_checkpoint`、同步后的`expected_adapter_source_sha256`和`reason`，先`preview:true`核对，再提交同run恢复。工作台保存原源码摘要与恢复事件，并创建新冻结快照；不能编辑旧快照。真实数据等价性可用原生Python运行`python -m benchmarks.b1k2026.training.check_prefetch --job <run目录> --checkpoint <完整断点>`，只做CPU数据路径验收，不加载模型或执行训练。

工作台 Benchmark 下拉框默认选择 **BEHAVIOR-1K 2026**；**BEHAVIOR-1K 2025 · 历史** 单独查看旧记录。可用 `/?benchmark=b1k2026` 或 `/?benchmark=b1k` 直接进入对应视图。2026「结果分析」直接展示原生回合指标和内嵌视频，默认显示有效回合与运行中作业；启动失败记录在「全部作业」中查看。自动刷新保留正在播放的视频及播放位置。2026 四卡训练检测状态以 `/api/training/options?device=a100&benchmark=b1k2026` 的 `accepted_preflight` 为准；受保护清理后凭证标记为 `archived`，不再依赖临时测试权重。2026 页面不展示科研实验文档及工程测试历史，正式训练仍使用独立原生入口，详见 [前端与记录边界](frontend-adapters.md)。

当前本机 8765 的 `/api/launch/options?device=local` 提供 `model_versions.V_0_0`，系列V0、具体版本V0_0；V_1_2 已退役，不再接受新请求。页面沿用共用「启动推理 → 选择就绪服务 → 启动评估」，使用原生 WebSocket、temporal ensemble、RTC off。通过 `/api/inference/options|jobs?benchmark=b1k2026&device=local|a100` 查询，再以同身份 preview/start 启动推理；A100 复用已配置 SSH 与独立 N1.7 环境，启动前通过训练 sync 部署源码。评估传 `use_existing_policy=true`，精确验证所选服务的权重、任务、指令和进程身份；远端服务启动评估时通过 SSH 核对 PID、启动时间和已发布 checkpoint 身份。推理与评估启动只检查已发布的权重摘要、配置、文件存在性和服务身份，不重新读取模型或优化器文件计算 SHA256；完整文件哈希保留在权重发布和严格续训路径。禁止原地覆盖已发布 checkpoint，变更权重须重新发布身份。A100 推理按源码摘要变化同步，不变时跳过强制 rsync。

2026 每轮每环境运行一回合，可配置多轮。新版推理服务只加载一份模型，各连接独立保存动作历史和 reset 状态，声明 `session_isolation=connection-v1`、`max_envs_per_service=4`。双／四环境的 `policy_endpoints` 可重复指向该服务同一端口，`instances` 指定不同测试实例，`environment_gpus` 逐环境指定仿真 GPU；例如双卡四环境为 `[0,0,1,1]`。界面直接复用所选共享服务，预览和提交均核对已有评估占用的会话数。没有隔离能力标记的旧进程仍限单环境，历史双独立服务记录继续兼容。各环境独立输出，seed 按环境数交错递增。录像可选择2/16/32/64倍采样保存，不改变仿真控制步数。暂停后可补完预算或追加任意正整数回合；追加写到原评估目录的新 `envNN` 子目录并保留旧结果。详情页和运行总览均可暂停、追加及经预览确认删除单条评估；删除不触及 checkpoint。恢复同一回合的仿真中间阶段尚未验收。评估结束保留独立服务，由 Agent 在整批无后续依赖时通过工作台释放。

旧版不带此开关的组合启动 API 保持兼容。官方权重仍只允许 `turning_on_radio`；自训练 `make_microwave_popcorn` 仅按实际验收的checkpoint白名单和工程作用域开放。读取 `capabilities`、`checkpoint_whitelist` 和任务的 `model_roles`，不得把radio权重用于Task40。先读 [最新迁移计划](../v1_2/n17-baseline.md) 和当前 workflow，不复用 2025 ZMQ 参数或训练候选。

新B1K-2026产物根目录固定为 `Output/B1k2026/v0/v00/`。每个训练目录包含 `trainNNN/run.json` 与 `data_manifest.json`；检查点为 `trainNNN/stepNNNNNN/checkpoint/checkpoint_manifest.json`；评估按真实任务放在 `stepNNNNNN/eval/taskNNN/evalNNN/evaluation.json`。官方权重不是训练run，评估放 `official/step000000/eval/taskNNN/evalNNN/`。新身份为 `b1k2026__v0__v00__train001`，新记录不带`testNN`/`expNN`。历史路径只读兼容，不批量改写。

项目整体代码归属与映射见[项目结构与迁移映射](../architecture/project-structure.md)。B1K-2026数据、训练、推理、评估和Isaac仿真适配位于 `benchmarks/b1k2026/`；LIBERO的数据、训练、评估和Workbench适配位于 `benchmarks/libero/`。共用 HTTP 服务、现有页面静态资源、设备/资源管理、训练和Benchmark作业控制分别位于 `workbench/api/`、`workbench/ui/`、`workbench/devices/`、`workbench/resources/` 和 `workbench/jobs/`。旧入口保留为同一实现的兼容shim或静态资源symlink。任务级评估路径已接入产物读取及恢复；不改写历史目录。仍有少数混合边界待拆分，见架构迁移清单。本轮共用评估控制已部署至本机8765；未改变训练或评估作业的冻结源码快照。

官方评估请求显式包含 `benchmark=b1k2026`、`version=V_0_0`、`protocol=b1k2026_websocket`、`task=turning_on_radio`、`instance`（0–19）、`rollouts=1`、`gpu_index`、`policy_host=127.0.0.1`、空闲 `policy_port`、`record_video=true` 和简短 `notes`。`attempt` 默认为1，后续同实例的独立尝试显式填写2–99，保留原目录；不是续跑同一条已完成回合，也不自动推断新 seed。自训练Task40另显式传 `model_role=self_trained`、`engineering_only=true`、确切 `checkpoint` / `checkpoint_sha256`；实际请求见[已锁定配置](../../Output/test_04/experiment_01/configs/evaluation.json)，不能把该文件直接重复提交为新回合。

必须核对 `language_mode`：`task_description` 会验证本地 Task0 原文，并通过本仓库 adapter 显式交给官方 wrapper，preview/job/runner 保存文本与元数据 SHA256；`official_default`（API 兼容默认值）保留上游的 `pick up the object and place it on the table`，用于原样服务复现。工作台表单默认选择任务原文。两种输入配置分别报告，不混为一个成功率。固定上游不作修改。

仍按同配置 preview → start → jobs 核对真实作业。工作台作业卡提供 `native_metrics`、`language`、`notes`、原生 JSON/MP4 和实际启动元数据；原生产物通过 `/api/launch/artifact` 的 GET 读取，不生成假的旧 `results.json`。正式训练走同一 `/api/training` 公共入口；是否允许提交取决于当前请求与真实预检凭证的精确匹配，不以固定卡数代替验收。当前两卡Task40已在旧冻结快照运行；迁移后源码需要重新进行匹配的工程验收，不能借用旧源码凭证开放新启动。本入口通过不代表所有任务、训练或模型成功率已验收。

2026 结果页读取 `GET /api/launch/jobs?benchmark=b1k2026`，仅返回本机原生 2026 作业，不等待无关的旧远端设备。旧 `/api/results` 保持读取历史 `results.json`。回合正常完成只标为「回合完成」，任务成功与终态 Q-score 分别按原生指标展示。

Task40 正式基线训练仍使用规范身份和 Agent 计划绑定，并记录 `training_category=formal_training`、`formal_training_number=1`；此前工程测试不计入正式训练次数。A100 四卡请求须显式给出四个GPU索引、microbatch、梯度累积与有效Batch等式，以及模型底座、数据manifest、torchcodec、冻结模块、LR/优化器、WD、scheduler/warmup、梯度裁剪、BF16/TF32、seed、训练/保存步数、shard采样和checkpoint完整性选项。固定研究方案的历史身份见[旧任务记录](../../Output/test_04/experiment_01/task.md)，当前路径改造见[Benchmark产物计划](../../Output/B1k2026/v0/v00/workflow/plan-v008.json)，既有测试产物清理见[清理计划](../../Output/B1k2026/v0/v00/workflow/plan-v009.json)；用户批准值外的硬件参数不得作为默认值隐藏。工程预检独立标为 `engineering_test`，正式训练前只可经有预览/确认和审计回执的 Workbench 删除入口清理，不直接删除目录。训练和严格恢复仍走同配置 preview/start/resume；恢复沿用原run。

以训练请求为例，`REQUEST_JSON` 是按当前任务填写的 JSON 文件，包含 `device`。推理和评估使用表中的接口前缀。

```sh
WORKBENCH=http://127.0.0.1:8765
curl --noproxy '*' -fsS "$WORKBENCH/api/services"
curl --noproxy '*' -fsS "$WORKBENCH/api/training/options?device=a100"
curl --noproxy '*' -sS --fail-with-body -H 'Content-Type: application/json' \
  --data-binary @"$REQUEST_JSON" "$WORKBENCH/api/training/preview"
```

检查 `preview` 返回的设备、参数和计划，核对资源后，用同一份 JSON 调用同前缀的 `/start` 提交实际任务。远程评估预览可能同步源码或诊断依赖，只查状态时使用 GET。实际启动和记录由现有工作台负责。接口报错时查看返回的 `error` 和设备状态。提交超时或结果不明确时先查 `jobs`，确认是否已创建再决定是否重试。

从对应的 `/jobs` 查询状态和进度，训练可从 `/api/training/detail` 查询运行详情，评估可从 `/api/results` 查看回合进度与结果。记录实际运行 ID、设备和 GPU、状态及日志或输出路径。需要续跑时使用已有记录和工作台提供的续跑接口。汇报提交、排队、实跑和完成的实际状态，并注明仍等待的资源或依赖。

Exp13训练支持工程选项 `fsdp_accumulation=retain`：以更多显存保留参数和梯度，累计到最后一个microbatch再同步，保留有效Batch和优化器更新频率。默认`shard_each`保留旧行为。已有Exp13迁移时，通过`/api/training/resume`的`preview:true`先核对完整断点；显式传入`fsdp_accumulation`、可选的`gradient_checkpointing`及`microbatch`（1/2/4/8/16），并传入已同步`engineering_source_digest`，再提交同一请求（去掉preview）。工作台建立独立源码快照、记录`engineering_revision.json`，不改原科学配置或原快照；后续普通续跑沿用最近一次工程源码及选项。关闭激活重算仅以显存换计算，不改变参数冻结配置。Adam分片须与原四rank布局一致，worker在载入时检查moment形状。当前retain实现每rank使用4个CPU loader worker，组顺序和每组seed独立于worker数；实际工程配置在详情中显示，ETA采用最近工程恢复之后的步耗时。

Exp13关闭验证的训练可在「续跑训练」中编辑「检查点保存间隔（步）」，默认1000步，支持1000的正整数倍；实际总步数仍遵循原续跑预算限制。对应`/api/training/resume`字段为`checkpoint_interval`，页面先发`preview:true`再提交。间隔从该次续跑起生效，按累计optimizer步数保存，后续续跑保留最近选值；历史断点和原配置记录保留。保存内容仍包含完整模型、优化器与各rank训练状态；更频繁保存会增加磁盘容量需求和保存耗时。

临时训练自检结束并记录验证证据后，在训练页选中对应终态作业，使用现有「删除」操作清理记录。确认作业的输出目录专用于该次自检且没有依赖后，勾选永久删除输出目录。删除后复查训练列表。

V2 本机短测接在现有 BenchmarkManager：`kind=v2_training_smoke`，`gpu` 为本机编号，`steps` 为 1–100（默认3）。它使用已同步的 Exp11 V1 6000步权重、两条官方示教各三帧经当前主干新编码的特征/动作和明确标注的人工状态测试值，只验收训练链路。HTTP 沿用 `/api/benchmarks/preview`、`start`、`jobs`、`detail`、`stop`。终态详情归档为当前实验的 `evidence/4090-<job_id>.json` 后，通过 `/api/benchmarks/delete` 删除专属临时记录和产物。已有工作台进程尚未载入新入口时，可直接调用同一 `BenchmarkManager.prepare/start/detail/delete`；作业仍使用相同 worker、GPU 检查、记录目录和 HTTP 查询，不需重启服务或另建调度器。


## V2_1 原生Stage1可配置训练与报告

工作台选择 V_2_1 后，仅在 A100 存在已核对的原生 Task40 历史任务上下文时开放入口。固定 Task40 180/20、seed42、随机分片、四卡；支持总步数、LR、Constant / Constant with Warmup / Cosine / Linear、Warmup、microbatch、accumulation、weight decay、梯度裁剪、Guarded/Min-Max、保存/验证间隔及原生组件训练 flags。视觉编码器与视觉投影在该上游实现中是一个开关；暂不开放原生LoRA、独立视觉投影、记忆训练或N1.7未验收能力。

- 旧 `native_random_v2` 默认配方保持锁定。新自定义请求显式带 `custom_config:true`，固定 recipe、stage、task、arm；使用相同 preview/start。
- 预检选4步（2步自动暂停），从训练记录严格恢复到4步。通过后独立证据写到训练根的 `preflight_evidence/<run>__preflightNNN.json`。原生正式训练必须匹配同谱系、相同配置及源码的证据；保留表单参数，将运行阶段切为正式训练后再次检查配置、提交。这是当前后端旧凭证匹配限制，不是每次科研训练都要重新消耗GPU的执行规则。按 [Skill 已验证能力复用与增量验收](../../.agents/skills/robot-vla-experiment-ops/robot-vla-experiment-ops/SKILL.md#已验证能力复用与增量验收强制) 优先复用适用证据；若旧门禁不支持跨训练号或非实质变化的复用，在现有工程主线修正凭证适用性判断，不伪造凭证、不绕过门禁、不重复运行已通过的GPU验收。预检大文件按现有清理规范处理。
- 「调整配置后继续训练」从已发布原生Stage1 checkpoint 发起**新 run**，训练步数为本次新增更新数；父步数另记。重置优化器与scheduler，继承原归一化（真实 processor 检查必须通过）。严格恢复仍保留原 run、预算和优化器状态。不得从旧V2_1顺序训练权重或B1K冠军权重走这个尚未验收的原生续训入口。
- 终态自动归档生成每run的 `reports/training/runs/<device>/<run>/<arm>/training_report.md`，原始证据与不可变报告版本继续保留。训练详情可下载最近归档报告（显示归档步数，不把暂停报告当作实时结果）。后续评估归档自动补入同run报告。报告由程序生成；AI分析另存。
- 本次改造需本地CPU回归和真实四卡预检，不以源码提交冒充GPU验收。历史训练源码快照、作业及报告不改写。


### 本地验证与下载

先在现有 checkout 核对 Git 工作区无未提交冲突并同步 main，按本机现有方式重启**工作台 HTTP 服务与归档定时器**，不终止现有训练/推理进程。建议先运行：

~~~bash
PYTHONPATH=scripts:train python -m pytest -q tests/test_stage1_native.py tests/test_v21_workbench.py
python -m unittest discover -s tests -p test_training_archive.py
node --check train/dashboard.js
python -m compileall -q train/dashboard.py train/dashboard_remote.py train/v21_workbench.py scripts/stage1_native_train.py scripts/stage1_native_prepare.py scripts/training_archive.py scripts/training_archive_remote.py evaluation/scripts/view_results.py
~~~

随后先用自定义参数创建4步工程预检、从暂停的step2恢复到4。详情的「预检转正式训练」复制配方、原谱系和预检序号；仍须用户核对并提交。「复制训练配置」创建新run；「调整配置后继续训练」选择父权重、默认重置优化器与调度器，显示新增预算。没有真实证据的选项不自动启动。历史记录的发起人未记录时显示未记录；用户表单写 initiator=user，Agent 请求显式填写 initiator=agent。

报告可直接下载Markdown，或下载ZIP证据包（当前归档事件、原始指标分片、配置、已归档评估与清单，逐项验证SHA-256；不含模型/optimizer张量或视频）。若旧run已经归档但缺少新收集字段，显式执行：

~~~bash
python scripts/training_archive.py --once --refresh-run <实际run_id>
~~~

该操作只读取终态证据并重建报告，不修改训练状态或原始输出。归档服务仍按原有定时机制发布；若Git发布开启，使用正常非强制推送。后续评估关联后再次生成报告版本。

### 工作台与 MCP 服务重载原则

独立训练、推理、评估进程已启动且身份可核实，就不因其运行而阻塞 8765/8767 服务重载。训练/评估进程与管理服务分离；HTTP 服务须验证实际 systemd `KillMode=process` 和无停止钩子，MCP 须保留子进程保护。原生评估重载前后核对 PID、启动 token、输出目录及 checkpoint，远程 A100 核对原有训练/推理身份与进度；不得停掉或重新启动 GPU 作业。持久化等待队列可跨重载，正在提交且可能出现重复副作用的短暂事务或无法确认的进程身份才需要等待/排查。优先使用已有 `engineering_action` 预览、提交和回执，不另建调度器。重载不等于训练中止，也不等于运行中的 worker 自动载入新代码。
