# 01 数据标注与索引：Task40 实数审计

核查日期：2026-11-30；执行机：server-4090；代码基点：已在 main 合并 `e0274ae221d50d8bae4da99751920e3413031467`。本次为工程数据调查，不创建方法版本、train/run 身份或 GPU 作业；未修改 `workbench/ui/`、官方源码、训练数据、冻结快照或活动作业。计划见 [plan-v001.json](workflow/plan-v001.json)。

## 结论与可交接范围

已完成真实标注解析、训练集限定的跨示教语义位置对齐、全量 LeRobot 帧/时间戳/视频范围校验、HDF5 对应调查及 Behavior-Skill 固定源码兼容性调查。实际是 **8 个原子语义位置、200 条示教、1,600 个标注实例**，不是默认七阶段。

normalized v1 审计 registry 已生成：1,597 个可对齐 occurrence，3 个对象/语义位置冲突保持未匹配，未裁剪、补标签、修对象、填间隙或合并重复导航。197 条示教有完整八位置，3 条有明确缺失项。registry 保留每条原始 annotation、文件 SHA256、raw episode ID、对象、skill_idx、时间段、上下层 primitive_annotation 和逐 occurrence 引用。

这不是部分阶段训练或闭环执行能力验收。registry 的 `execution_verified`、`skill_language_verified`、`partial_training_verified` 均为 false；未制造 `state_ref`、`goal_ref` 或技能指令。不要把原子类别名直接用作经过核验的技能 prompt。

## 资源、固定版本与 split

先按 skill 读取工作台/资源手册；使用既有8765的 services、jobs、storage hosts/disks/browse 和 download-options，只读核查4090、A100、Ada。已安装的 `memory-workbench` CLI 尚无 resource 子命令，因此使用同一 HTTP resource API，不自行下载或装环境。

| 资源 | 实际身份 / 路径 |
| --- | --- |
| 官方2026数据 | `behavior-1k/2026-challenge-demos@4f50b44796641a4d526a19d9aeadc8aa51e2f2c2`；`/nvme3/datasets/b1k2026-task0-task40` |
| 原下载清单 | `docs/v1_2/downloads/manifest.json`；小文件按 Git blob SHA1、LFS 文件按 SHA256 和大小验证，另计算实际 SHA256 |
| 已有180/20视图 | `/nvme3/datasets/b1k2026-v0_0-task40-test04-exp01-run001/data_manifest.json`；旧资源路径只读保留，不据此创建旧身份作业 |
| CPU native环境 | `/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python`；已有 numpy / pyarrow / av / Pillow |
| 固定 GR00T | `ace36d935b376fbf25cd56371e23877b95407c40` |
| 固定仿真 | `BEHAVIOR-1K@a8247a8cc1633fe1ca0cc66aa07243d46c64f155`，3.9.3-post2 / Python3.11 / Isaac5.1 / R1Pro；未启动 |
| 既有HDF5 | `/nvme3/datasets/b1k2025_raw_task40_v2_audit/task-0040/`，200文件，15,735,613,322字节；`/usr/bin/python3` 已有 h5py / numpy |

Task40 source_episode_id 是 **LeRobot 的 `episode_index=8000..8199`**，不是 dense loader 位置，也不是 HDF5 的编号。训练8000..8179，验证8180..8199；从原 manifest 读取并和实际 split-view metadata 全量对照，通过现有 `validate_split` 核对完整性和 task_instance 不交叉。没有重分 split。模板只用训练标注的模态语义序列学习，验证集只映射和报告，不用于决定模板或修正训练标签。

三机资源查询发现：A100已有2026 LeRobot合并缓存及同一180/20视图，`/nvme3/data_wyh/b1k2026`也是 annotations/data/meta/videos 格式；Ada列出的数据为2025，不作为2026就绪资源。没有发现需要新增下载的 Task40 HDF5：本机上述历史目录已足够做数据对应调查。当前下载配方仅提供 N1.7 基础权重，没有 Behavior-Skill 或新增验证示教 HDF5 配方；本次未发起下载/传输。

## 字段、坐标与时间规则

实际官方 JSON 有 `meta_data.{task_duration,valid_duration}`、`skill_annotation`、`primitive_annotation`。原子条目有 `skill_idx`、列表形式 `skill_id/skill_description/object_id/manipulating_object_id/memory_prefix/spatial_prefix/skill_type`、`frame_duration`、`mp_ef`。这里 primitive_annotation 是上层组合，不将它与原子 skill 标签混合。原始字典完整留存。

`valid_duration=[a,b]` 满足 `task_duration=b-a`，skill 范围在该 raw 有效段中。normalized统一解释为半开 `[start,end)`；**不减 valid start、不按时长缩放、不补尾帧**。188条 a=0，12条 a>0，例如8008是 `[30,2970)`，不应错误地把标注30映成LeRobot0。

全部帧实际验证：`frame_index=0..length-1`；`index=dataset_from_index+frame_index`；`timestamp=frame_index/30`，最大绝对误差 `7.120768231061447e-06` 秒。meta/info为 v3.0 / 30fps / R1Pro；state61维、action23维的原契约不改。

映射由元数据显式字段连接，不猜编号：

`episode_index 8000 → raw_episode_id 400010 → annotations/task-0040/episode_00400010.json → episode_00400010.hdf5`。

200条 HDF5 的唯一非空匹配demo动作（完整二维数组、little-endian float32 SHA256）与对应 LeRobot 动作逐字节一致，长度一致；raw配置均为 R1Pro / make_microwave_popcorn / action30Hz / render30Hz / physics120Hz。故 LeRobot本地动作索引对应该 raw demo 的相同动作索引；annotation引用的是该raw编号的帧坐标。此证据加边界画面支持恒等帧映射，**不是所有物理状态或接触约束在新版模拟器重放等价的证明**。

`length != task_duration` 出现在178/200条：并非需要缩放。647,555帧可以完整分解为：590,896原始技能标注帧 + 48,016间隙帧 + 373有效段前缀帧 + 8,270有效段后缀帧。例8000：LeRobot3879帧，annotation `[0,3806)`，剩余73帧保留不标注。

RGB视频使用实际每个camera的 `chunk_index/file_index/from_timestamp/to_timestamp`，不是每episode一文件。检查14个共享MP4，600个episode-camera范围；所有视频30fps，尺寸按各camera feature核对（腕相机不强行当720×720）。局部帧 f 对应共享视频帧 `round(from_timestamp*30)+f`。视频文件逐个核对原固定清单摘要；未下载的depth视频不报告为已核验。

## 跨示教对齐、缺失与间隙规范

语义签名包含 skill ID、description、对象及被操纵对象、skill_type；重复技能再用前后语义签名区分。stage_id是签名与上下文的稳定摘要，不是 raw ordinal 或类别编号。`skill_idx` 只作为独立 `occurrence_id=skill_N` 和原标注引用。同一位置若重复实例，保留不同 occurrence，不去重；未知对象、不确定重复位置不强配。

真实八位置及严格窗口计数如下。表中 ID 去掉共同前缀 `task040_`；帧/窗口都按train与validation分列。

| stage ID后缀 | 真实语义位置 | episode数 train/val | 帧数 train/val | 窗口数 train/val |
| --- | --- | --- | --- | --- |
| `a0a78df61be3` | 到微波炉，随后开门 | 180/20 | 100515/11217 | 97815/10917 |
| `8f4e844fcf43` | 打开微波炉门 | 180/20 | 92582/9008 | 89882/8708 |
| `ab4451098817` | 到爆米花袋 | 180/20 | 38793/4133 | 36093/3833 |
| `1967bff4ce71` | 从吧台取袋 | 180/19 | 71365/7695 | 68665/7410 |
| `614082a26265` | 返回微波炉，随后放入 | 179/19 | 60017/7642 | 57332/7357 |
| `188a33b94c78` | 将袋放入微波炉 | 180/20 | 77864/7842 | 75164/7542 |
| `ffd654eaff30` | 关微波炉门 | 180/20 | 43799/4392 | 41099/4092 |
| `b57d225aa65a` | 打开微波炉开关 | 180/20 | 48522/4564 | 45822/4264 |

窗口是纯CPU规划计数：真实native action delta `[0..15]`，stride1，native valid_length=`max(0,length-16+1)`，每窗口全部16动作必须留在该位置的已匹配区间，不跨间隙。不是40帧padded horizon，也不是实际训练吞吐。全选+任务原文仍应绕过标注过滤，原native anchor域 train580,495 / validation64,060；阶段过滤未接入现有worker。

实际938个正间隙，195/200条含间隙，无重叠、零长条目或 raw skill_idx 重复；保留所有间隙，不把相邻语义位置当成物理连续区间。现有 `evaluation_plan` 对间隙拒绝 continuous 是正确行为，不能为了“三段连续”把空白补成某个技能。全原子类别序列200条一致；已匹配位置无顺序倒退或重复stage。未匹配3项：

| split / LeRobot / raw | 原标注差异 | 处理 |
| --- | --- | --- |
| train / 8091 / 400970 | skill4 返回导航的对象写为 popcorn_bag_73，非 microwave | 不映射返回微波炉位置；保留原skill4及 `[1487,1929)` |
| val / 8194 / 402950 | skill3的取物来源写为 microwave，非 bar | 不映射“从吧台取袋”；保留原skill3及 `[1548,1816)` |
| val / 8195 / 402960 | skill4 返回导航对象同8091 | 不映射返回微波炉位置；保留 `[1493,1729)` |

没有把验证集发现的对象冲突反向修到训练数据。可映射原子覆盖589,950帧；另946原始技能帧因这三项语义冲突未进入已匹配 occurrence。缺失原因在 audit.json 和 registry原注释中可追溯；原始数据没有被丢弃。

## 边界画面抽查与物理限制

抽查8000、8008（非零valid start）、8091、8194、8195。对每个技能提取 start-1/start/end-1/end 合法帧，三相机按精确PTS解码：共393帧次；生成5张每技能起止三视角接触表，实际查看了40个技能的240张端点小图。证据 `boundary_checks.json` 记录具体帧、图像摘要与路径。

- 8000：开门段起闭终开；取袋段后手中可见袋；返回段由吧台转到微波炉；放入、关门及开关后续顺序与画面一致。未见按时长比例整体缩放的依据。
- 8008：标注从30开始，30帧仍在初始导航，407帧已到微波炉；后续开门/抓袋/返回/放入顺序吻合，支持保持原坐标，不减30。
- 8091和8195：skill4画面显示持袋从吧台移向微波炉，原对象却写袋；保留为需人工确认的对象标注冲突，不用视觉推测自动改标签。
- 8194：skill3起点袋仍在吧台附近，末点已持袋；与标注“从微波炉取袋”不符，维持未匹配。

这些是样本级时间/对象合理性检查，未声称逐帧接触或BDDL真值认证。没有启动原动作仿真重放、dump/load或新版状态恢复；阶段成功条件、初始状态有效性和精确物理时间语义仍属03/04验收。

## HDF5资源调查

200文件全部对应本次200条示教，未引用额外raw文件，完整文件SHA256及动作SHA256已留证。首文件 `data/demo_0/action=(3879,23)`、`state=(3880,4871)`，保留state_size、transitions、scene_file、config和init_metadata；不能拿23维动作或61维proprio代替完整物理状态。

4个文件还有合计10个空demo组（400550的demo1..7；401200/401240/401250各demo1）。不能简单选“编号最大demo”；审计器用完整动作摘要唯一匹配实际demo，空组留证。该规则是本地调查结果，不修改官方转换器。

HDF5 scene记录 OG3.7.0-alpha、BDDL3.7.0a0、og_dataset1.2.0rc21，存在4种原始源码hash。与动作匹配不代表其serialized state能直接在3.9.3-post2恢复。当前所有200条均属于180/20既有训练/验证划分，不含独立held-out评估示教；若03要求训练之外的阶段评估起点，应明确采用验证划分或申请额外未训练示教，不能将训练180条伪装成独立测试。新增数据暂无受控配方，本次不扩展下载权限。

## Behavior-Skill固定源码兼容性调查

固定参考：[`f306427b0d5ed2d492f80ebc0ec8971de8e6cb2b`](https://github.com/nubot-nudt/Behavior-Skill/commit/f306427b0d5ed2d492f80ebc0ec8971de8e6cb2b)，2026-11-16。仅在线读取固定文件，不clone、安装、复制代码或下载状态。

| 参考源码 | 观察及与本仓库的差异 |
| --- | --- |
| [README](https://github.com/nubot-nudt/Behavior-Skill/blob/f306427b0d5ed2d492f80ebc0ec8971de8e6cb2b/README.md) | 独立技能评估；不包含原示教或离线状态生成流水线。Python3.10、OG3.7.2/BDDL3.7/Isaac4.5、2025场景；不能替换当前2026固定环境 |
| [core/observation.py](https://github.com/nubot-nudt/Behavior-Skill/blob/f306427b0d5ed2d492f80ebc0ec8971de8e6cb2b/benchmark/core/observation.py) | 使用 `omnigibson.learning.utils.*` 与旧env返回形状。当前为 `omnigibson.eval.utils.*`、多环境list obs/robots；不能原样import。旧注释的256维proprio不能套用本仓库61→25维N1.7契约 |
| [states/loader.py](https://github.com/nubot-nudt/Behavior-Skill/blob/f306427b0d5ed2d492f80ebc0ec8971de8e6cb2b/benchmark/states/loader.py) / [restore_fixes.py](https://github.com/nubot-nudt/Behavior-Skill/blob/f306427b0d5ed2d492f80ebc0ec8971de8e6cb2b/benchmark/states/restore_fixes.py) | 依赖完整scene restore、抓取/关节drive私有状态，再25步physics稳定化；fallback仅加载npz并承认不适合中间场景。当前不得接受这种缺scene降级或擅自重建近邻抓取；必须按03完整验证 |
| [core/evaluator.py](https://github.com/nubot-nudt/Behavior-Skill/blob/f306427b0d5ed2d492f80ebc0ec8971de8e6cb2b/benchmark/core/evaluator.py) | 每技能restore并policy.reset，切换任务使用旧 `update_task` 和 `_current_step`；当前Env接口不同。步0目标已满足只警告，异常技能被跳过，录像尾部还重复执行5步动作；不能原样用于本任务invalid分母/连续执行语义 |
| [policies/websocket.py](https://github.com/nubot-nudt/Behavior-Skill/blob/f306427b0d5ed2d492f80ebc0ec8971de8e6cb2b/benchmark/policies/websocket.py) | 通过prompt传技能语言，reset客户端；只可参考协议意图，不能替代本仓库会话隔离、动作chunk和语言切换契约 |
| [旧bddl_utils](https://github.com/nubot-nudt/Behavior-Skill/blob/f306427b0d5ed2d492f80ebc0ec8971de8e6cb2b/OmniGibson/omnigibson/utils/bddl_utils.py) | 增加 near/grasped/hand_over等谓词，使用旧BDDL AtomicFormula/BDDLBackend；当前post2使用 `bddl.predicates.Predicate/KnowledgeBase`，无这些旧类接入点，禁止覆盖上游文件 |

许可：根 LICENSE 返回404；README明确要求再分发完整benchmark前补根许可证。所捆绑 OmniGibson/LICENSE、bddl3/LICENSE 各为MIT，不代表新增benchmark整体获得MIT许可。故只做独立适配设计参考，复制benchmark代码或发布其快照前需要明确许可及用户授权。数据另位于 `mafangniu/Behavior-Skill`，本次未下载，未验证其revision、Task40内容或2026兼容性，不能冒充现成可用状态。

固定源码只读核验例：`benchmark/core/skill_bddl.py` SHA256 `8fcf9570a7e8d10f41db448d089c200eaaf76dd40d622101c0d06661645a8a1c`；其旧bddl_utils SHA256 `2e050bfe1f475b978a0d76fb73f7598842153add4a0bdc2e1b6a4d209f4fe78f`。本仓库官方上游未改动。

## 产物与复现

通过8765 resource mkdir分配输出目录 `/nvme3/projects/memory_vla/outputs/b1k2026-stage-audit-task040`；真实数据、registry、HDF5摘要、接触表均不提交Git。无模型/权重文件复制。

校验完成后通过同一resource register登记，资源ID `resource:1ca640f81c817eba8e32`（4090 / dataset）。这只登记本次审计产物，不改变原数据或训练资源归属。

| 文件 | 摘要 |
| --- | --- |
| `task040.registry.json` | schema canonical SHA256 **`ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0`** |
| 同上文件字节SHA256 | `09e74caba389c737dcd71752b732303c33116da4e8bf559cd7118a93f5db9f4f`（与schema canonical摘要区分） |
| `task040.train.registry.json` | canonical SHA256 `d53f6d507dba8d84472f1292d184fbc7647d96f0485bb4f64a92fe85341e3ca7` |
| `task040.validation.registry.json` | canonical SHA256 `b128bc6b130387dafd0589e47153ad555fe08f831543f30c5b50abd18d4d8203` |
| `audit.json` | 文件SHA256 `655236bafd3d3237f0f854e4f317484f940eb3ac06729e5ea7c8fcc3ea768fa6`；逐episode索引、14个视频、200个HDF5及版本记录 |
| `boundary_checks.json`、`episode_*_boundaries.jpg` | 精确PTS解码记录与5张人工查看的边界接触表 |

主审计命令（output须另经工作台创建为空目录；不会覆盖现有结果）：

```sh
/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python -m benchmarks.b1k2026.stages.audit \
  --source /nvme3/datasets/b1k2026-task0-task40 \
  --split-manifest /nvme3/datasets/b1k2026-v0_0-task40-test04-exp01-run001/data_manifest.json \
  --pinned-manifest docs/v1_2/downloads/manifest.json \
  --raw-root /nvme3/datasets/b1k2025_raw_task40_v2_audit/task-0040 \
  --hdf5-python /usr/bin/python3 --output <工作台已分配的空目录>
python3 -m benchmarks.b1k2026.stages outputs/b1k2026-stage-audit-task040/task040.registry.json options
```

CPU测试与最终提交信息见下节和 [progress.md](progress.md)。阶段02可以消费已记录的真实统计与split，但仍须接入native逻辑anchor域、身份/恢复和公共协议验收；阶段03须独立验证2026状态转换，未授权任何正式训练或评估预算。

## 测试与运行保护

- 用户指定：`python3 -m unittest discover -s tests -p test_b1k2026_stage_planning.py`，**5/5通过**。
- 全部阶段CPU测试：`python3 -m unittest discover -s tests -p 'test_b1k2026_stage_*.py'`，17项，16通过、1因系统环境无pyarrow跳过。
- 同命令用上表native Python再跑，17项，16通过、1因native环境无h5py跳过。两次互补覆盖全部17项，未为测试安装环境或依赖。
- `python3 -m compileall -q benchmarks/b1k2026/stages` 通过；真实audit全量通过；原CLI `options` 可读真实registry及八位置，未改公共registry/planning协议文件。
- 新测试覆盖raw非零起点/间隙、重复语义位置、ordinal变化、未知对象、缺失/顺序变化、独立重复实例、错误上下文拒绝、重叠/零长/重复编号、模板歧义、Git/LFS摘要、空HDF5 demo和帧/全局索引/时间戳错位。

核查期间8765已有 `b1k2026__v0__v00__train005__preflight005` running、`preflight006` queued；未调用其start/stop/resume/sync，不重启服务，不改任何活动输出。现有评估只读查询；本次没有新增训练、推理或评估job。共享工作区其他会话的UI/报告/实验改动保留，不纳入本次提交。
