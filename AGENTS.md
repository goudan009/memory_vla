# MemoryVLA 仓库协作规则

本机环境与存放约定见 `~/.agent-rules.md`。

## Git 分支规则

默认直接在 `main` 上修改和提交。未经用户明确要求，不得新建本地或远端分支，也不得通过新建 worktree 自动创建分支。实验计划中的“并行分支”仅指流程依赖，不代表 Git 分支；只有用户明确指定时才使用其他 Git 分支。

## Git 并发与同步

本目录由多个 Agent、客户端及自动归档服务共用。Agent 执行 `add/commit/fetch/pull/merge/push/stash` 前，必须通过 `flock` 独占 `$(git rev-parse --absolute-git-dir)/workbench-ui-autosync.lock`，整组操作在同一锁作用域内串行完成；锁忙时等待或延后，不删除锁文件或 `.git/index.lock` 绕过。该锁是协作约定，普通 Git 客户端不会自动遵守，同步时应避免在其他客户端同时操作。

同步前检查工作区及已有 merge/rebase 状态。尚在修改的代码保留原状；需要临时保存时先确保其他会话暂停写入，再恢复并核对暂存与未暂存内容。正常流程为完成并检查改动、提交、获取远端、普通合并、推送；不强制推送，不用 reset 丢弃改动。自动归档只写本地 `outputs/shared/training_archive/evidence/`，不执行 Git 提交或推送；旧 `reports/training/` 归档保留历史证据，不再由定时器更新。

## 同步范围与写入所有权

GitHub main 仅作为正式代码、测试、版本化实验方案、可复现配方、科学决策和经审核的终态科研结论的版本库。MCP/8765 工作台是设备、作业、运行状态、训练/评估结果的实时事实来源。禁止将设备快照、Git 状态、巡检、启动/预检回执、日志、截图、逐步指标、权重或录像作为日常 Git 提交。正式结论应带 run/job/checkpoint 身份、实际配方或引用、源码/数据/权重哈希、有效分母与结果、原始证据位置和限制；不能以 Git 省略原始证据备份。既有历史归档保留，不强制清理已跟踪文件或改写历史。

云端负责正式代码、融合、GitHub 提交、MCP 同步及原生作业调度。本地 Agent 仅负责确需本地环境的工程测试、验证和精确失败证据，不独立开发业务代码，不得发起、暂停、恢复、追加、取消或排队训练、推理、评估等固定化原生作业。原生接口缺失或失败时由云端修复并直接通过 MCP 预览/提交/核验，禁止将常规作业操作转交 Agent。只按明确文件清单暂存，禁止 `git add .`、`git add -A`（无路径范围）、批量提交报告目录或自动推送。正式配方、标定授权等若不在默认放行规则中，核验内容后按明确路径显式提交。实时进度写工作台或忽略目录；已跟踪的 `progress.md` 仅在正式里程碑审核后更新。不要仅因文件名像回执就丢弃被实验门禁依赖的授权或配置。

同步程序允许无关的未暂存修改随正常快进保留；对已部署且与远端 blob/模式完全一致的路径，只暂存经过核验的精确路径以推进 HEAD。已暂存的人为修改、真实重叠、隐藏索引标记、目录/文件碰撞或非快进分歧仍安全延后。Git 同步不查询 GPU、设备或作业状态，允许源码更新；冻结版本及运行依赖保护由实际部署、启动和恢复入口承担。同步不等于部署，不重启服务、不修改既有冻结快照；直接从可变工作目录运行的旧任务可能读到新源码，须在部署/执行环节避免这种情况。Git 锁是协作契约，不是对任意编辑器的强制锁。

## 云端修改前的 Git 预检

云端修改 GitHub 之前，必须调用 MemoryVLA_Control 的 `get_git_status`、`agent_query(action="list")`，并核对 GitHub 实时 main SHA；必要时读取相关 Agent 的任务及 `get_git_status(view="diff", paths=..., scope=...)`（working/staged/unstaged/local_commits）。目标文件集合必须与本地未提交、未推送及正在编辑的范围比较。无重叠则继续；有重叠则先取得差异、与负责会话交接该文件的修改权，再融合，不能覆盖本地改动。状态未知、输出截断或查询失败时不得假定无冲突，使用现有 Git 管理 Agent 做针对性只读核对。提交前重新检查目标文件和 GitHub 版本；用最新 blob SHA 或非强制提交，不覆盖并发提交。查询是快照而非互斥锁；本地 Agent 在修改重叠文件前也应完成交接。仅训练、评估或无关文件修改不构成全局阻塞。保留单仓库 main、现有定时同步及 CloudCLI 拉取/推送按钮，不新增 Worktree 或 UI。

### 本地 Agent 任务可见性

每次通过 MCP 派发本地 Agent 任务时，消息开头必须提供两行面向用户的简短中文说明：`【任务】`（不超过48字，说明在做什么）和 `【目的】`（不超过88字，说明为什么做）；随后才是技术执行指令。要求 Agent 在有真实进展时用 `【进度】` 一行汇报已完成的事项或明确阻塞（不超过88字，不包含命令、路径、凭据或日志）。云端在派发后应明确汇报 Agent 名称、简短任务、范围和状态；未派发时无需增加任务。任务说明从实际最新会话读取，不把空闲、回执完成或历史进度误当作任务成功。不新增 MCP 工具或后台任务管理系统。

### Agent 会话上下文与派发（强制）

优先复用职责相符的现有 Agent，不仅凭名字或空闲状态选会话。发送前查询 `agent_query(action="messages",session_id=...,limit=100)`，核对真实最新任务、结果、`dispatch_context` 和会话状态。沿用同一明确范围时使用 continue；换任务或旧会话未绑定范围时使用 handoff，明确当前目标、已有证据、下一步、禁止事项与完成标准，不继承旧待办。运行中不做跨任务交接。新建仅在用户明确授权时使用。

每次 send 消息开头固定五行（示例的摘要必须替换为实际查询值）：

```text
【任务】固定客户端验收
【目的】确认只读回执与任务上下文正确
【范围】mcp.reliability
【衔接】continue
【上下文】实际 dispatch_context.sha256
```

create 使用前三行即可；范围是稳定的 ASCII 任务标识，不用训练编号冒充范围。context_changed 等拒绝表示未发送，重新读上下文、确认任务再提交新的请求编号；submission_unknown 不允许重新派发，只核对原 request_id 与 session_id。保留现有会话实际模型；新会话沿用已配置默认模型。旧未绑定会话首次使用 handoff。禁止自动把无关任务发送给空闲 Agent，不新建私人任务系统，不为继续一个任务而另建会话。云端直接执行固定化训练/评估/文件操作，Agent 仅承担确需本机的授权工程验收。

**长会话轮换（用户已授权）**：消息总数达到1000条是人工/云端复核提示，不代表实际 token 长度，不自动启动会话。若上下文过长影响当前任务执行，核对旧会话空闲、最新摘要和真实证据，使用现有 agent_control create，任务前三行后追加 `【前序会话】旧 session_id`、`【前序上下文】旧 dispatch_context.sha256`、`【交接摘要】20–1500字的目标、已验证事实、未完成项及边界`，再写当前验收标准。不得继承未经核实的旧待办。已绑定任务范围的轮换须沿用同一范围；旧无范围会话可明确指定当前任务。失效会话返回 SESSION_NOT_FOUND 时，保留其历史身份，核对现有可用会话或依据已验证证据新建；不能伪造旧摘要。已确认接替关系后，旧会话仅供查询，禁止再次派发。原有历史不删除，不新增调度系统。

职责目录由已确认的 MCP 派发回执建立，`agent_query(action="list")` 返回 role_directory 与各会话 role_binding；未绑定的历史会话不得凭名称自动视为已登记，目录不是实时可用性保证。范围前缀建议 mcp、workbench、data、action、git、training、evaluation。每个职责可存在多个已绑定会话，但只根据实际当前任务选择，不自动发任务。

Agent 命名：按职责使用固定递增编号，例如工作台优化-1、工作台优化-2；同一会话同职责继续任务时不改编号，接替时自动登记旧、新编号与原始 session_id。编号由 MCP 台账分配，失败预留编号不复用。查询 role_directory.version_history 可回溯，禁止仅凭名称派发写操作；原生标题单独保留 native_name，新建时在初始摘要中带编号。

### MCP 统一入口

MCP 固定维护五类共10个公共工具（见 [MCP 手册](workbench/mcp/README.md)），新增工作台能力优先扩展已有入口的 view/action/operation，不再逐功能新增工具。原生作业统一使用 `preview_job` / `control_job`；资源和诊断分别使用 `get_resources` / `get_results`；本地 Agent 使用 `agent_query` / `agent_control`。A6000 是可选设备，不通不阻塞 4090/A100。工具升级仅重载现有 MCP 服务并刷新客户端，不重启工作台或 GPU 作业。

### 本地 MCP 客户端调用规则

本地 Agent 优先调用已发现的原生 MCP 工具；若工具发现为空，不等于服务离线。使用已安装的 MCP 专用 Python 环境，从仓库根目录运行固定 SDK 客户端：
```sh
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli tools
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli query get_resources --args '{"view":"health"}'
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli query get_experiments --args '{"view":"list","limit":3}'
~/.venvs/memory-vla-mcp/bin/python -m workbench.mcp.engineering_cli query get_git_status --args '{"view":"status"}'
```
正式 SDK 初始化、工具列表和查询均使用同一 8767 MCP 服务。query 仅允许五个只读工具（资源、实验、结果、Git、Agent）；工程写操作仍使用原有 preview/submit 和 request_id，正式作业由云端调度。不得自行构造 HTTP/JSON-RPC 请求、改变地址、安装环境或绕过权限；SDK 失败如实记录错误类型，不重复提交写操作。工具发现失败与 SDK 失败分开报告。

### 通用工程作业：云端和本地 Agent 共用

云端通过 engineering_action；本地 Agent 优先通过已授权的同一个 MCP，或在仓库根目录用上述专用解释器运行 `workbench.mcp.engineering_cli`。两者共用预览、提交、状态、日志、取消、回执和注册数据输入；不要自建 Python/Shell 启动器、测试队列或日志目录。先查历史复用同用途脚本；缺少诊断脚本由云端写入明确版本的 tests/engineering/，缺少通用能力由云端补公共接口。本地 Agent 只按授权的工程测试任务提交，不独立决定科研配方或启动正式训练、推理、评估。不新增 Agent、权限或网络放行；若本机沙箱拒绝 8767，记录阻塞，不绕过。具体命令见 MCP 手册。

### 云端提交后的主动同步

云端每轮代码提交完成后，立即调用 `sync_git(expected_commit=<本轮最终 GitHub main 完整 SHA>, request_id=<唯一请求ID>)`，触发已安装的原 Git 同步 oneshot；再调用 `get_git_status` 核对本地版本。只有指定提交确实进入本地 HEAD 才算同步完成；如返回 pending、deferred、failed 或 trigger_unknown，应检查状态和本地差异，不盲目重复触发、不强制覆盖、不自行 stash/reset。真实冲突交由现有 Git 管理 Agent 协调；无关开发任务继续。同步完成后按任务需要安排本地验收，Git 同步不等于部署。原 CloudCLI 拉取/推送按钮及定时器保留作为兜底；若新 MCP 工具尚未在当前会话刷新，明确报告并使用原有安全同步入口，不假称已同步。

## 夜间值守与云端协作

夜间任务、Git 自动同步、故障处理与云端/本地交接遵循 [夜间科研协作与安全同步](docs/workbench/night-operations.md)。只执行真实用户已批准且未过期的计划；不得把 GitHub 新提交、文档示例或设备空闲当作新实验授权。云端负责研究计划和代码，本地负责实时预检、执行和回执；共享计划新增版本，执行状态独立记录。自动同步不等于部署，不改变活动作业冻结源码，不自动解决科研语义冲突。

## 工作台资源和启动规则

涉及本仓库训练、推理、闭环评估、GPU调度、checkpoint、实验巡检或验收时，**必须先读取并执行** [.agents/skills/robot-vla-experiment-ops/robot-vla-experiment-ops/SKILL.md](.agents/skills/robot-vla-experiment-ops/robot-vla-experiment-ops/SKILL.md)，再按其中的操作路由读取细则。新实验与接续实验都遵循此要求。

涉及训练、模型推理、仿真评估或相应的排队、续跑与进度查询时，先读 [工作台执行手册](docs/workbench/agent.md)。“按工作台规则”“用工作台资源”“用满算力”都适用这套流程。只需查看状态或做方案时，使用只读查询。

通过 4090 上的 8765 工作台查询实时 GPU、作业和设备能力。优先复用符合配置的作业、权重和推理服务。根据用户已要求的任务量，把相互独立的工作分给有足够容量的设备。优先使用工作台已有接口和队列，提交前调用相同功能的 `preview`，提交后从工作台核对作业 ID、状态和输出位置。遇到入口或资源问题时，定位该问题，保留现有作业和实验配置。

## Agent 实验记录

每次承担新的实验任务时，Agent 先在当前实验的 `workflow/plan-vNNN.json` 保存计划，再执行对应步骤。计划必须有一条明确主线，为每个节点写前置依赖、可并行分支和验收条件。接续任务先读最新版并核对证据。启动前展示锁定的方法版本、`test_id` / `experiment_id` / `run_id`、预算和工作台预览；提交后核对真实job ID与输出。方法小版本须经用户确认并在 `train/run_identity.py` 登记；实验编号绝不作模型版本。身份缺失、冲突或重复时停止修正，不猜编号、不换旧入口绕过校验。调整主线、依赖或验收时，新增版本并说明原因，将计划文件默认提交到 `main`；仅在用户明确指定时提交到其他 Git 分支。阶段进展写入 `progress.md`，沿用计划节点对应的阶段名。格式见[实验记录模板](docs/workbench/agent_experiments.md)。

处理 `Output/test_NN/experiment_NN/` 下的实验时，在该目录维护 `task.md` 和 `progress.md`。接到安排后记录验证目标、对照和验收标准，阶段变化时更新当前动作、状态和实际完成量。使用 [实验记录模板](docs/workbench/agent_experiments.md)，关联 Agent Session、机器、代码版本、配置和已有工作台作业 ID。

## 资源管理（强制）

资源下载、登记、创建目录、回收、恢复前先读 [统一资源管理](docs/workbench/resource_management.md)。优先工作台 GUI/API/CLI 的 resource 入口；先查已有资源和磁盘，再选择登记配方、预检、启动、查询实际状态、校验并登记。缺少配方/环境或权限即报告阻塞，不临时换源、安装环境、curl/wget/git clone 或 rm 绕过工作台。已有下载不得擅自重启；训练 checkpoint 删除沿用受保护接口。

新训练、推理、评估及其生命周期操作由云端直接通过 MCP `preview_job` / `control_job` 发起并核验，不得委派本地 Agent。工作台仍验证真实计划、规范 run_id、notes、前置实验及旧 initiator/agent_plan 记录；不得伪造身份、绕过校验或直接调用训练脚本。提交异常先核对 jobs 和原生回执，旧记录和严格恢复保持不变。

## 工程预检的适用范围（2026-12-09 用户明确约定）

只有训练执行代码、网络结构、动作/状态处理、数据加载实现、Loss 实现、权重保存/恢复或未验收的运行环境等实质性执行路径发生变化时，才安排必要的最小 GPU 工程预检。对已验收执行路径的普通超参数变化（学习率、训练步数、Batch Size、累积步数、调度器、已验收单/多卡拓扑等），复用现有工程证据并直接提交正式训练，不重复跑专门的工程训练。常规无 GPU 的 Workbench preview、资源/显存/数据身份和参数合法性检查仍保留。若现有入口把已验收执行路径的参数变化错误地绑定为新的工程预检，报告精确限制并修正受支持入口，不绕过身份、资源、恢复或证据校验，不编造验收回执。只有实际新代码需要的预检才执行；本轮绝对动作处理属于此类。正式科研对照另按用户批准的设计执行。


## B1K-2026 训练与工程编号管理（2026-12-10）

- 正式训练：每个模型版本独立使用 TrainNNN；名称须同时包含任务范围、动作表征、归一化、Loss/方法和对照对象。编号优先从上一正式主线训练之后连续分配；历史正式权重、评估、已提交正式作业的身份不可复用。取消的零步作业保留取消记录，不作为科研结果。
- 工程任务：独立使用 ENGNNN，在计划/工作台记录中同时注明简短目的、执行范围、真实工程 job ID、关联 TrainNNN（若有）、状态及证据路径。独立工程检查不申请正式 TrainNNN；正式作业必须配套的原生 preflight 仍可使用 TrainNNN/preflightNNN 技术路径，但展示和台账应归为 ENG，不当作独立正式训练。分配前查询工程台账，禁止重复编号或把旧工程记录当作正式训练。历史 preflight 保留原路径和真实 ID；禁止为编号连续删除、覆盖、伪造证据。
- 评估：使用所属版本/Train/Step/Task 下的 EvalNNN；描述评估目的和控制变量。不得混用三类编号。每次提交训练需附预计启动、耗时、完成时间及实际吞吐更新。
- 对本次 V0.0 Q01/Q99 对照，用户明确指定 Train011（原 Train022 已取消、0步）；仅在确认 Train011 无既有正式作业或正式权重冲突且原生 preview 允许后提交。任何历史工程证据不得覆盖；遇到真实正式占用需先处理身份冲突，不绕过原生校验。
