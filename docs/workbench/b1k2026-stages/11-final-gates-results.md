# 10-final-gates 本地执行记录

2026-11-30，server-4090，接续 `3a3afdb`，计划 `workflow/plan-v003.json`。本记录接续09的历史结果；未把CPU验收改称GPU或物理认证。未创建分支或修改旧冻结快照。

## 8765和A100的连接结论

两者连接正常。实测 `/api/services`、`/api/training/options?device=a100&benchmark=b1k2026` 和 `/api/training/jobs?device=a100&benchmark=b1k2026` 均HTTP200，services的remote.ok=true。使用原SSH配置登录A100返回主机名 `gpuserver`，能读取实际manifest，SHA仍为 `2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786`。故09中的阶段API404是运行中HTTP进程未加载阶段后端，不能描述为8765或A100网络不可达。

独立临时端口运行原 `workbench.api.server.Handler`，实际GET options/preview通过：八阶段，首阶段train97815、validation10917个anchor，execution_verified=false。独立Firefox共用整页回归及真实catalog组件回归通过，无真实写请求。

随后经原 `memory-vla-web-8765.service` 更新HTTP进程，确认实际 `KillMode=process`、本机2026无活动/排队评估且device_errors为空。HTTP PID由775204变为1060062。更新前后本机GPU进程1493945、681309、1059778的PID/start token完全相同，未停止独立worker。更新后A100 options仍HTTP200。

线上现在 `/api/b1k2026/stages/options?task=40&device=local|a100` 返回200，八阶段可读。本机sampling preview可用；A100 sampling preview明确缺少目标设备审计。实际Firefox以8765为origin加载生产stage_selector/stage_scope及实际GET options/preview，八选项与只读预览通过，partial提交被拒绝，拦截到的写请求为0。实际 `POST /api/launch/preview` 单阶段请求返回400 `stage execution not verified for this task/device`，已不再是unsupported stage_selection；没有调用评估start。能力开关保持false。

## 4090实际恢复工程预检

新增 `simulation/restore_workbench.py` 与 `restore_probe.py`，接入原BenchmarkManager的prepare/start/detail，沿用原worker、GPU检查、作业ID及日志，不另建服务。输入锁定真实held-out8180、原registry/HDF5摘要、固定BEHAVIOR revision和执行源码摘要。保留原场景/控制器和原频率；不删除资产摘要检查，不修改上游，不按帧传送状态，不加载模型。旧初始serialized state与native scene原动作重建分别记录，不以加载成功颁发阶段认证。

首次preview：GPU0，UUID `GPU-49fbbb98-a702-2adb-f148-a55b95f77252`，可用47201MiB，预检需16000MiB；单环境，每路径最多1个原始控制动作，零optimizer更新、零正式评估回合。经同一BenchmarkManager preview/start提交 `20261130-200005-0d64cb06`，source_digest=`8a62a180a546d9d7beb1fd5602735219ac669d224ae0f7614470267c95a7e6d2`。在8765原 `/api/benchmarks/detail` 已查到真实作业与报告。该动作是受控兼容性工程检查，不是阶段成功率实验。

首轮257.77秒后失败，实际进入post2、原场景成功加载；直接旧state反序列化抛 `AssertionError: Could not find object while deserializing with hash_key uuid: 0`，0个动作。其fallback还在同进程clear后遇到 `Viewer width mismatch! Expected 1280, got 1080`，退出阶段出现SIGSEGV。这是预检自身生命周期问题，不能记为fallback数据不兼容。

修复为每种模式使用独立native子进程；父入口向自己拥有的native进程转发暂停/终止，15分钟超时，20秒清理超时后终止该子进程，不触及其他进程。`20261130-200609-8dafb3a2`第一次修复重试因本次代码括号错误，在Python解析阶段失败，未启动native；修正后补上模块导入回归。随后经同样preview/start提交仅fallback的 `20261130-200856-512368c1`，source_digest=`615a3b7355b4587da6dde44e8a9da557503819a28f3cbfee67a2effb4afa80c2`，GPU0空闲47225MiB、仍最多1动作。

第三次作业243.77秒后终态failed（工程认证未通过，入口returncode=1）；其独立native子进程正常退出，returncode=0。实际 `scene_loaded=true`、`replayed_actions=1`、`outcome=replayed_without_certification`。新版物理状态向量6517项，原记录下一状态4951项，不能直接逐项比较；`initial_state_verified=false`、`frame_convention_verified=false`、`execution_verified=false`。因此这次证明原场景和原动作能在固定2026环境运行，尚未证明初始物理等价或state-before-action约定，没有认证八阶段snapshot、grasp/controller、导航阈值或余段replay，也没有启动阶段诊断闭环。

原始证据在 `outputs/benchmarks/web/20261130-200856-512368c1/` 的 `state.json`、`restore.json`、`restore.native_scene_action_rebuild.json`、`restore-spec.json` 和 `run.log`；前两次作业保留在同级各自job目录。8765原detail接口可读取终态。HTTP更新早于本轮后续training/restore入口改动；线上阶段GET接口已部署，本轮新工程入口通过同一BenchmarkManager执行，尚未再次重载HTTP进程或同步A100新源码。

## 回归

`3a3afdb`补齐旧DOM替身后，原先失败项与API/sidecar相关测试共6通过。共用整页三Benchmark/五宽度Firefox回归、真实catalog浏览器回归和上述线上只读浏览器均通过。

新增恢复入口与原validation测试：8通过（其中恢复入口6个非法输入subtests通过），native Python直接unittest运行新增入口2项通过，无pytest依赖。

阶段训练入口/两卡配方/排队/严格续训回归50通过、1因缺native环境跳过。固定native Python的全部阶段unittest：68项，67通过、1因缺h5py跳过，包含原stage_planning及本次训练/恢复入口。

本轮较广2026回归命令 `python3 -m pytest -q tests/test_b1k2026*.py tests/test_workbench_shared_controls.py tests/test_task_stage_api.py --tb=short`：157通过、7跳过、6个subtests通过（70.73秒）。09报告里的旧DOM替身失败已在3a3afdb修复并实际验证；本组无失败。

额外运行 `tests/test_benchmark_dashboard.py tests/test_b1k2026_viewer.py`：32通过、2失败。两失败都是旧V2评估测试依赖已不存在的 `Output/test_02/experiment_01/evidence/evaluation_protocol-v003.json`，在原2025路径读取时FileNotFoundError；没有重建旧资源或借本任务修改旧实验。它们不是本次恢复入口的失败。

## A100及剩余关卡

训练端新增独立 `stage_worker.py`，只在工程worker进程内复用原训练并安装阶段factory/cursor。原 `worker.py/sampling.py/resume.py/continuation.py`未改；全选走原入口。阶段计划含 `n17-stage-preflight-v1`、冻结registry/selection/stride/binding/source。只有目标设备audit匹配、原任务语言、显式<=100步与内部暂停点的工程预检才可进入；正式partial继续拒绝。新增 `stage_validation.py` 仅从held-out所选阶段取最多5个完整动作horizon合法anchor，缺阶段不回退full-task。checkpoint/index记录阶段绑定，恢复先核对，阶段预检不能成为原完整任务的accepted_preflight。

发现并修复原两卡配方硬编码pause50会阻止新的pause2/stop4阶段预检的问题：仅独立阶段工程校验接受显式内部暂停点；全选归一化后重新执行旧两卡校验。两卡/四卡Batch64的stage2/4可通过，原full-task2/4仍拒绝。没有改变科学配方、模型版本或旧冻结源码。

A100只读核对：下列文件均不存在：`outputs/b1k2026_stage_registry/task040.json`、`outputs/b1k2026-stage-audit-task040/task040.registry.json`、后者同目录 `audit.json`。实时resource transfer-options共6条配方，没有stage/audit配方，因此没有绕过资源入口用scp/rsync/base64或源码sync夹带数据。需要管理员登记精确4090→A100配方，源目录 `/nvme3/projects/memory_vla/outputs/b1k2026-stage-audit-task040`，文件清单如下（文件SHA不同于registry canonical SHA）：

| 文件 | 字节 | 文件SHA256 |
| --- | ---: | --- |
| task040.registry.json | 3564069 | 09e74caba389c737dcd71752b732303c33116da4e8bf559cd7118a93f5db9f4f |
| audit.json | 1149970 | 655236bafd3d3237f0f854e4f317484f940eb3ac06729e5ea7c8fcc3ea768fa6 |

还需A100→4090的审计receipt受控返回路径；目标catalog为既有已登记 `outputs/b1k2026_stage_registry`，不得覆盖不同文件。缺配方时按统一资源管理第3条报告阻塞。A100工作台源码sync的enabled=false，最后成功时间19:41:57，本轮没有在资源缺失时同步或启动GPU。目标原生check_stage_sampling/device_audit未执行；阶段GPU更新、暂停/保存/恢复及held-out validation未执行，没有新训练job ID。正式partial训练和诊断闭环仍须各自的真实预检及物理认证，不能借完整任务旧凭据开放。
