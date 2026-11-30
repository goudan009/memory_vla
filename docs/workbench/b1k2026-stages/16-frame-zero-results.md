# 15 frame-zero恢复实测

状态：SUPERSEDED。用户已明确停止15自研迁移路线，改执行16-official-reuse。以下保留历史调查；本轮新增但未发布的迁移代码及入口已撤回，历史作业和输出未删除。训练侧14报告及冻结源码凭证保留，正式训练步数0，新增工程训练步数0。

## 已完成接线与CPU验证

在原`b1k2026_stage_restore`增加`mode=legacy_frame_zero_export`，复用原BenchmarkManager的prepare/start/detail、GPU容量检查、作业记录、源码摘要及worker。仍在原8765查询记录；不新增服务，不修改工作台UI。不重启8765，不改旧冻结快照。

入口固定held-out源8180、raw402800、demo_0。`max_actions=1`仅沿用原请求形状，实际`replay_actions=0`：官方wrapper构建原场景，初始化原transitions要求的系统，仅反序列化state[0]，要求完整消费4951项，再同运行时load/readback。输出具名完整状态与机器人关节/世界位姿；`execution_verified=false`、`physical_equivalence_verified=false`。

- 首先按任务书运行原fixture：2 passed。
- 补充解码完整消费、state/action帧约定、同版本load后读回、输出不覆盖及具名q/qd候选设置：5 passed。
- 阶段回归`python3 -m pytest -q tests/test_b1k2026_stage*.py`：72 passed、7 skipped、6 subtests passed；包括test_b1k2026_stage_planning.py。
- `compileall`与`git diff --check`通过。跳过项不是物理验收通过。

## 实际作业

| job ID | 状态 | 证据 |
| --- | --- | --- |
| 20261130-220720-7f35a00c | failed | 模块模式运行时旧脚本短名导入不存在；已改为evaluation.scripts完整包名，0动作 |
| 20261130-220745-8996fd91 | complete | 官方旧环境完整消费4951/4951，同版本load/readback；0动作，无认证 |
| 20261130-221643-7a1816ed | stopped | 本会话停止自己的诊断，修复报告覆盖问题；0动作 |
| 20261130-221820-eaa29ba5 | failed | 新版28关节q/qd误差0，世界pose与旧读回相同；相机键失败；0动作 |
| 20261130-222229-6809c395 | failed | 同一相机命名空间错误；原生dump保留；0动作 |
| 20261130-223023-101516a3 | complete | 扩展旧对象DOF/AG/粒子坐标系证据；0动作；在用户切换路线时已终态 |

产物根为`outputs/benchmarks/web/<job ID>/`：`plan.json`、`legacy-spec.json`、`legacy.json`、`state.json`、`run.log`；成功时才产生`initial-named-state.json`。提交前预览GPU0可用47247MiB，门槛16000MiB。GPU UUID `GPU-49fbbb98-a702-2adb-f148-a55b95f77252`，总49140MiB。GPU1已有外部VR进程1493945，本轮保留；A100独立性能预检train015等由其他会话管理，不触及。

## 版本与资源证据

- 原raw SHA256：`a9ad4856b0756c1c81b09923657ef49d73617bc8aa9c01ec3413242aca9e5812`；3323 states、3322×23 actions。
- raw记录OG3.7.0-alpha/BDDL3.7.0a0，git`4788e6dd4245aa1a0080687124ebba90aedd2602`，og_dataset1.2.0rc21。
- 实际旧源码`/nvme3/projects/GR00T/BEHAVIOR-1K-task-progress`：OG3.7.1，HEAD`4a6b45d02196c815bd0bfd5f6ff77e693b373821`。该checkout含5个既有修改文件，本轮未修改；`git diff --binary` SHA256为`ef6f2d350c6bc09fd6d403b15ad80560cb269a6fa5af9ccb7973ebdd2a360bc2`。不将HEAD当作干净源码证明。
- 旧Python`/nvme3/envs/b1k2025-sim/bin/python`；Isaac版本`4.5.0-rc.36+release.19112.f59b3005.gl`；旧behavior资产VERSION为`3.7.2rc1`，不是raw记录版本。
- 完整scene模板SHA256：`753257597509c47c9f9005eb23c68d6ebe5ed88ec8465253e7f7a87e117505c6`；B50_task_misc.csv SHA256：`3d59b23ba11c16d074910caf41dae2ecaac711afd696894eb716234437319325`。
- 官方房间配置：corridor_0、garden_0、kitchen_0、living_room_0。raw仍含原任务对象inst_to_name，未替换场景或移除对象。
- 运行中已经发现资产USD hash不一致警告，包括popcorn_bag_73：预期`8f40ea1093f6c42f4a837128a11e80ee`，实际`c3c3fc108cc259127e8a5781cf04ef9b`。完整日志保留；不因此声称物理等价。
- 8765 services、benchmarks jobs与A100 training jobs均HTTP200；A100登记的`/nvme3/data_wyh/b1k2026`实际为annotations/data/meta/videos的LeRobot目录，没有在该根发现原生仿真快照。
- 已查询下载/传输options：现有固定配方没有OG3.7.0-alpha或对应旧资产恢复配方；没有临时下载、安装或换源。

## 状态字段迁移调查

| 范围 | 已核对的源码差异 | 当前结论 |
| --- | --- | --- |
| 全关节q/qd | 旧joint.dof_indices来自articulation metadata的DOF offset/count；具名映射不能依赖dict顺序 | CPU候选接口通过；实际旧解码和新版设置待实测 |
| root与世界pose | 旧HolonomicBaseRobot.get_position_orientation返回base_footprint_link；root_link单独保存 | 不能把canonical root与base-link直接比较；待同名link/静态对象实测坐标 |
| 对象与非运动状态 | 对象root_link、joint_pos/vel、is_asleep、non_kin按实际具名schema解码 | 资产hash漂移已观察到；待完整解码及新版dump逐字段核对 |
| 控制器与驱动 | 旧controllers/goal_is_valid/goal，新controller_groups/goal_set/goals；目标关节控制由下一物理步回调更新 | 不能直接改字典顶层键后声称兼容；需目标维度、单位及回读实测 |
| assisted grasp | 旧ManipulationRobot.serialize只返回super、不保存AG；旧dump另有ag_obj_constraint_params；新版新增带magic的AG序列化 | raw未保存的抓取约束不能从关节向量恢复；需要初态读回和证据区分缺失与空 |
| 粒子/系统 | 原transitions在3275添加cooked__popcorn，按原官方审计逻辑预初始化系统再deserialize | 未核验初态系统具名状态与新版粒子schema，不声明覆盖 |
| 完整等价与阶段能力 | CPU测试、反序列化长度和机器人关节候选均不授予执行能力 | 迁移通过前不跑780/1209/3322，不执行认证、不发布bundle |

## 剩余门禁

旧解码和具名关节候选已实测；机器人28关节q/qd误差0且base世界pose相同，但scene_file袋子初态相对记录偏移约5.3厘米、粒子263而非270、控制器目标不同。未进行完整迁移、导航或认证。扩展旧证据SHA256为cf4f41a8fde59bf67e2364290916faa8322a6a415d0744b1ba00fddb2f42d077。用户切换官方路线后停止该方案，以16-official-reuse及后续报告为准。
