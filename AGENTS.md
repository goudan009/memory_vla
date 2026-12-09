# MemoryVLA 仓库协作规则

本机环境与存放约定见 `~/.agent-rules.md`。

## Git 分支规则

默认直接在 `main` 上修改和提交。未经用户明确要求，不得新建本地或远端分支，也不得通过新建 worktree 自动创建分支。实验计划中的“并行分支”仅指流程依赖，不代表 Git 分支；只有用户明确指定时才使用其他 Git 分支。

## Git 并发与同步

本目录由多个 Agent、客户端及自动归档服务共用。Agent 执行 `add/commit/fetch/pull/merge/push/stash` 前，必须通过 `flock` 独占 `$(git rev-parse --absolute-git-dir)/workbench-ui-autosync.lock`，整组操作在同一锁作用域内串行完成；锁忙时等待或延后，不删除锁文件或 `.git/index.lock` 绕过。该锁是协作约定，普通 Git 客户端不会自动遵守，同步时应避免在其他客户端同时操作。

同步前检查工作区及已有 merge/rebase 状态。尚在修改的代码保留原状；需要临时保存时先确保其他会话暂停写入，再恢复并核对暂存与未暂存内容。正常流程为完成并检查改动、提交、获取远端、普通合并、推送；不强制推送，不用 reset 丢弃改动。自动归档发现 `reports/training/` 以外有未提交改动时仅保存报告、延后 Git 发布，待开发改动提交后由后续扫描重试。

## 云端修改前的 Git 预检

云端修改 GitHub 之前，必须调用 MemoryVLA_Control 的 `get_git_status`、`list_agents`，并核对 GitHub 实时 main SHA；必要时读取相关 Agent 的任务及 `get_git_diff`（working/staged/unstaged/local_commits）。目标文件集合必须与本地未提交、未推送及正在编辑的范围比较。无重叠则继续；有重叠则先取得差异、与负责会话交接该文件的修改权，再融合，不能覆盖本地改动。状态未知、输出截断或查询失败时不得假定无冲突，使用现有 Git 管理 Agent 做针对性只读核对。提交前重新检查目标文件和 GitHub 版本；用最新 blob SHA 或非强制提交，不覆盖并发提交。查询是快照而非互斥锁；本地 Agent 在修改重叠文件前也应完成交接。仅训练、评估或无关文件修改不构成全局阻塞。保留单仓库 main、现有定时同步及 CloudCLI 拉取/推送按钮，不新增 Worktree 或 UI。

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

Agent 新训练通过工作台 preview/start 时显式传 `initiator=agent`、`notes`、规范 `run_id` 和 `agent_plan`（`version` 为当前最新真实计划版本，`node` 为实际节点 ID）。工作台验证计划与前置实验；不得通过去掉 initiator、改 run_id 或直接调用训练脚本绕过。提交异常先核对 jobs 和 `outputs/workbench_agent_bindings/` 回执；旧记录和严格恢复保持不变。

## 工程预检的适用范围（2026-12-09 用户明确约定）

只有训练执行代码、网络结构、动作/状态处理、数据加载实现、Loss 实现、权重保存/恢复或未验收的运行环境等实质性执行路径发生变化时，才安排必要的最小 GPU 工程预检。对已验收执行路径的普通超参数变化（学习率、训练步数、Batch Size、累积步数、调度器、已验收单/多卡拓扑等），复用现有工程证据并直接提交正式训练，不重复跑专门的工程训练。常规无 GPU 的 Workbench preview、资源/显存/数据身份和参数合法性检查仍保留。若现有入口把已验收执行路径的参数变化错误地绑定为新的工程预检，报告精确限制并修正受支持入口，不绕过身份、资源、恢复或证据校验，不编造验收回执。只有实际新代码需要的预检才执行；本轮绝对动作处理属于此类。正式科研对照另按用户批准的设计执行。
