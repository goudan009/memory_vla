# B1K-2026 阶段化训练与评估：工程任务书

状态：公共协议与纯 CPU 规划器已提交；真实标注、训练 worker、仿真恢复、UI 和运行验收待接入。非新模型版本、非新 Benchmark、非正式训练授权。不得影响现有训练、推理、评估或冻结源码快照。先读 AGENTS.md、实验 Skill、frontend-adapters.md、project-structure.md。只在 main 上协作，遵守 Git 锁，不创建分支，不强推。当前代码基点 da314a00b0b1963485b1377a2ae5ae36c0095498。

## 统一行为（用户已确认）
训练与评估共用任意阶段点选（全选、单个、连续区间、非连续组合）；没有固定四种模式。训练可任意组合；评估连续模式只允许相邻、真实连续的阶段，非连续选择独立恢复，不在物理执行中传送。全选+原任务语言+连续必须走原官方完整任务链路；训练全选+原任务语言绕过过滤，保证原生采样一致。独立模式以每个真实技能实例为评估单位；重复技能不得被误合并。技能语言为可选对照，默认原任务指令；连续技能语言只能在成功判定时更新语言，不重置物理状态，必须记录语言与动作缓冲切换规则。

## 01 数据标注与索引（本地 Agent，先执行）
- 从已登记资源和实际 Task40 的官方2026 annotation、LeRobot v3 episode metadata 核实字段、单位、fps、时间戳、source_episode_id、视频/原始HDF5对应关系。不要假定标注文件格式、阶段个数和示例名称。按现有 train/val 180/20 split 隔离。
- 使用 benchmarks/b1k2026/stages/registry.py 的 normalized v1 schema，生成 task040 registry（真实数据及派生产物不提交 Git），保留原始标注、原始文件摘要、固定 revision 与映射规则。阶段 ID 表示跨示教语义位置，不是 raw ordinal 或技能类别；保留 occurrence_id、对象与原标注引用（可用额外字段）。半开区间 [start,end)，本地源 episode 坐标。v1拒绝重叠标注；遇到真实并发、间隙、分支或重复语义先报告并明确规范，不裁剪伪造。上下层语义阶段/原子技能可在证据后扩展 schema，先保证真实原子标签。
- 每条示教覆盖、缺失、重复、顺序差异、未匹配数据统计；抽查边界视频及物理时间对齐。输出 registry SHA256、真实阶段列表、每阶段 episode/帧/窗口数量、不可映射原因。无数据不编造默认七阶段。
- CLI: python -m benchmarks.b1k2026.stages <registry.json> options。CPU测试: python -m unittest discover -s tests -p test_b1k2026_stage_planning.py。提交审计摘要和适配源码，不提交大数据。

## 02 训练采样接入（依赖01，可与03并行）
- 现有入口 benchmarks/b1k2026/training/sampling.py 的 ObservationStrideDataset、worker.py、workbench.py、data/manifest.py；读取固定 GR00T native sharding/processor。不要另建 trainer。
- 训练候选集合由 training_anchors 计算；使用原 episode ID 和 native 有效长度、实际监督 action delta indices（核实 padding/mask），stride 相位与原先一致。跨选中相邻区间可用，跨未选区间禁止；skill prompt 按 occurrence 禁跨边界。实际 sharding 必须先构建逻辑 anchor 域再做原生 shuffle/split/balance，映射回真实帧；不能简单在 shard 后删样本导致 shard 长度/游标错误。
- 预览输出 train/val 各阶段与合并后有效 anchor 数、覆盖 episode、等效 epoch 及无样本情况；保持原 split、原归一化统计和动作监督，不改变网络、horizon、batch、LR；先严格窗口，暂不修改 loss。
- 将 stage selection、registry/source SHA、anchor 计数/摘要写入 run/data manifest、训练配置及 resume/preflight identity；修改选择或 registry 必须新 run，严格 resume 校验完全一致。检查 preflight execution source 白名单、远程同步/快照、队列、spawn 预取与多rank一致性，未通过不开放启动。
- 验收：全选与旧 sampler 的 anchor 顺序、随机数、分片、样本和游标完全一致；单/连续/不连续、stride、边界、短阶段、空阶段、split 无泄漏，真实 CPU batch 核验；模型工程自检需按现有工作台授权/预检规则，不擅自提交正式训练。

## 03 中间状态生成（依赖01）
- Behavior-Skill https://github.com/nubot-nudt/Behavior-Skill 作为参考；核实许可证和固定 revision，有明确授权前不复制其代码或状态到本仓库。只适配已固定的 B1K-2026 3.9.3-post2 / R1Pro，不能覆盖上游 bddl_utils 或装旧环境。
- 按资源管理流程核对 HDF5 是否已存在；仅申请 Task40 少量未参与训练的示教及所需资产，缺配方报告阻塞。依据真实帧映射回放生成阶段初始快照，并绑定场景/对象实例、资产 revision、源 episode、原始帧、seed、物理状态 SHA、控制器/抓取约束和仿真版本。
- 本地验证 dump/load、机器人及物体位姿、关节/速度、驱动目标、抓取约束、容器开合/内容物、稳定化前后偏差、目标未预先满足；缺状态或不稳定标为 invalid，不计模型失败，不静默重选。使用原始示教剩余动作重放验证阶段可完成；保存日志/视频/容差。真实快照只对对应场景版本有效。
- 输出 snapshot manifest、各状态有效性及失败原因；registry state_ref/goal_ref 指向经验证的受控记录（不得直接接受任意文件路径），能力默认未验收。

## 04 阶段闭环执行器（依赖03）
- 现有 benchmarks/b1k2026/evaluation/{workbench,runner,evaluator}.py、simulation/environment.py、inference/sessions.py。共用原生 WebSocket、资源/调度、作业身份、视频、取消及追加机制；新增诊断 route，不改原官方 route。
- 根据 evaluation_plan 生成单元，状态恢复只在 unit 起点；连续执行不得重置状态，逐阶段确认 BDDL/物理目标并考虑稳定保持和终态回退。阶段成功条件须核验对应对象与真实技能，不用视频猜测或FUR替代。动作 chunk 若跨成功边界，按原生执行粒度监测，终止后丢弃剩余动作；技能语言切换须有清晰缓冲规则。每个独立 unit reset 策略会话；连续阶段保持同一会话。未来记忆模型空历史/历史预填充另设协议，不在此阶段实现。
- 记录 stage/occurrence、初始状态身份、prompt、预算、每阶段达成/未到达/失败/无效、终局、steps、视频；单技能SR、连续全段SR、条件SR独立分母；不冒充官方完整任务Q-score。评估 split 固定，训练和测试示教不混，公平配对快照/seed。
- 验收：单技能、连续三段、非连续独立恢复、全部官方原路径、无效快照、超时、断连、取消/追加、不重复分配、视频可读、指标分母；真实 Isaac 运行和现有 8765 preview/start 证据通过才宣告能力。

## 05 统一工作台（01后可开发，02/04验收后开放执行）
- 沿用 workbench/ui/workbench_adapters.js、training/dashboard.js、n17_training.js、result_viewer.html 和统一 API。共享 StageSelector 组件，不新增独立页面；任务下加载 registry options，默认全选，支持点选/清空/连续区间。阶段能力由后端 options/capabilities 按任务、设备和真实验收返回。无 registry 只显示原始完整任务，不展示假阶段。非连续 eval 自动建议独立并阻止连续提交；训练允许任意组合。用户在原有配置流程一次性预览并启动。
- 请求建议 stage_selection={stage_ids,execution,language,registry_sha256}；preview/start 都核对 registry 摘要与任务、设备、实际能力，不能静默丢弃字段。未接入的训练严格白名单和评估入口必须明确拒绝 partial，绝不能当作全任务执行。默认全选完整路径兼容旧请求；新字段仅在能力可用时发送。记录实际阶段配置及输入摘要。
- 结果沿用当前模型版本/训练/checkpoint/评估目录；在既有结果分析中显示阶段表、可点选录像、失败阶段、真实样本分母。历史完整任务不迁移。切换 B1K-2026/LIBERO/2025 和设备隔离状态，清除过期预检。浏览器 mock 验收全选/单选/多选/非连续/切换/启动错误；禁止用真实训练做UI验收。
- 最终报告：源码 commit、测试命令和结果、真实 registry/状态证据、工作台验收截图、未验收能力、当前运行未受干扰。不要提前开放部分阶段实际启动。任务书是工程规划，不自动授权任何资源下载、正式训练或评估预算。

## 基础接口
registry schema: schema_version=1, task_id, dataset_revision, annotation_revision, task_prompt, stages=[{stage_id,label}], episodes=[{source_episode_id,length,occurrences:[{stage_id,occurrence_id,start,end,skill_prompt?,state_ref?,goal_ref?}]}]。
planning.py 只生成计划与候选索引，不校验实际快照文件、不会启动仿真、不代表工作台已接入。缺少真实标签或状态不使用示例冒充。所有新增能力在本地 Agent 完成真实验收后再登记。
