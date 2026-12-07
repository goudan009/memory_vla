# V113：云端决策绑定代码安全同步及真实wire CPU验收

状态：CPU传输契约兼容；云端测试存在1个fixture别名失败；正式接线未实现/未部署。类别工程，沿用工作台诊断身份契约主题。本地只同步云端两个文件、运行验收及记录证据，没有修改正式代码。

## 安全同步

从已有只读Git对象按精确commit取出两份原文，经apply_patch创建此前不存在的文件；没有fetch/pull/merge/add/commit等Git写，没有整体同步工作区。

|commit|文件|字节|SHA256|
|---|---|---:|---|
|973ceb95f4c16fa4016a49199d11faeec050f579|benchmarks/b1k2026/evaluation/decision_binding.py|11878|37fdb5beaebb11d4b44efa1832eaaefe129e975c6aa68a09626136a61691a685|
|36d6434d2a59e617df4421e684c90e837a05468d|tests/test_b1k2026_decision_binding.py|5651|5caf669418cfa9ffd8446774a2a29bf26640ba2a133e9938b12be166432295aa|

同步后及验收后与精确blob逐字节相同，见diagnostics-v113/sync.json。现有本地stage_native 49行新增、server 115增/5删全部保留；isaac_stage_backend与本地HEAD无diff；spatial_ablation是既有本地文件，未整文件覆盖。

## 实际CPU结果

命令：`PYTHONPATH=. python3 -m pytest -q tests/test_b1k2026_decision_binding.py tests/test_b1k2026_behavior_diagnostics.py tests/test_workbench_episode_diagnostics.py --junitxml=/tmp/v113-cpu-tests.xml`

**16 passed / 1 failed / 0.38s**：新契约8通过1失败，行为诊断4通过，结果诊断4通过。没有把46份观测检查混算成pytest通过数。compileall及两个新增文件diff空白检查通过。

失败：`tests/test_b1k2026_decision_binding.py:115`，期望`executed action`，实际`model action mismatch`。fixture在:81-90把同一`client` Python list写入rows[2]/[3]/[5]/[6]；`rows[6]['action'][0]=1.`同时改变了model_action。已实际证明四个对象`is`相同。只在临时fixture内将rows[6]动作copy后再改step，则原实现确实拒绝为`executed action mismatch`。没有修改云端代码/测试；待云端修fixture。

## 真实原始观测，不用合成数组代替

复用V112逐文件SHA已校验的10态46份v102 raw NPZ以及真实receipt动作，重新核对各文件SHA后，逐份执行：实际`_batch_obs`→`make_tag`→原生`WebsocketPolicy.forward`→原生client.act/Packer→服务端unpackb/_handler→`receive_tag`剥离→归档动作替身→原生服务端packb→原生client float32返回。**46/46兼容**，标签没有被过滤，全部6个原字段的name/shape/dtype/bytes SHA与request_id保持一致。

执行环境直接沿用runner既有兼容PYTHONPATH：`/nvme3/envs/b1k2026-sim/bin/python`，sim site-packages优先，再b1k2025-policy与serf-official-clean。torch2.7.1+cu126、msgpack1.2.4（来自sim环境）、websockets16.1（来自b1k2025-policy）、numpy1.26.4；`torch.cuda.is_initialized()`全程false。没有安装依赖。裸sim Python没有torch，按现有runner的路径补齐既有兼容依赖后可执行，未更改环境文件。

为避免导入OmniGibson包初始化仿真，使用AST直接编译**实际已安装源码中完整未改写函数/类**：`policies.WebsocketPolicy`、`network_utils.WebsocketClientPolicy/pack_data/unpack_data`、`evaluator._batch_obs`、N1.7`websocket_b1k_server.WebsocketPolicyServer/pack_array/unpack_array`。仅WebSocket连接对象为内存mock；策略为返回真实归档post-TE动作的stub。没有真实网络/服务连接、模型、SimulationApp、GPU或闭环；不是实跑成绩，也不证明模型forward集成已经完成。

真实8187/tick0各字段：

|完整array key|shape|dtype|原始bytes SHA256|
|---|---|---|---|
|robot_r1::robot_r1:left_realsense_link:Camera:0::rgb|1,224,224,4|uint8 / \|u1|b9d65c2a97b451a8c12f763c44f24e8e4b8a262382eabfcc5639c7ccac4179da|
|robot_r1::robot_r1:right_realsense_link:Camera:0::rgb|1,224,224,4|uint8 / \|u1|34555c78e2b494924053654d65e97127e60a2b706c1766641a7bdde22b918011|
|robot_r1::robot_r1:zed_link:Camera:0::rgb|1,224,224,4|uint8 / \|u1|80fbe534660565fad9f48c964ca5c6e5d0c134f5d81f03900355b0e35dd0ddd1|
|robot_r1::proprio|1,61|float32 / <f4|daf6c7ead54f0b4baff811a80a53d6f696aea9ab9a957370ba98b62a4e168213|
|robot_r1::cam_rel_poses|1,21|float32 / <f4|61871b8f1bac7f6f41c29df486e33116574737b4760c3dd6791570e716e3af6b|
|task_id|1,1|int64 / <i8|552a4a6608d384327b0410f4da0f5da26e1e983f02e8d6ca1e115cd89bef0829|

该新tag为`__memoryvla_decision_v1__`、uint8[1338]；新的字段JSON指纹SHA为`1b3813169f37c3e9be523aabf9947a943205880c791b5fc291d01a82260d9aac`，request_id=`7d0fcc6f39ec90e2a04fbf941d966d790dde84e15be73e3228ba3f7156ed6e92`。实际float32动作签名shape23/dtype<f4/SHA=`d5494957a99e4e76c94149ede4320e57f9b28b0bdb9ed8a4f6d7932a699a3632`。这些是本轮CPU重算的契约证据，**不是历史执行时已记录的新request**。

新fingerprint哈希的是字段摘要JSON，旧spatial_runtime.observation_sha拼接key/dtype/shape/raw bytes；两者算法不同，不能将新SHA与历史旧full observation SHA直接比较。必须在新capture/receipt明确沿用同一算法或分别记录两个字段。

## 精确约束/缺口

1. tag必须在`_batch_obs`之后、`policy.forward`之前加入。若放进单env state.obs，batch后变成uint8[1,N]，`receive_tag`原样报`invalid diagnostic request tag encoding`，不能在云端未确认时本地squeeze。
2. 现有`spatial_ablation.install`只pop旧`__spatial_diagnostic__`，未接入新TAG。正式接线应在真正wrapper/model前调用receive_tag；本轮只在CPU stub验证剥离，不能声称现网已支持。旧KEY非空会触发paired首观测分支，不应用来承载新的逐决策tag。
3. `validate_execution`要求真实`decision_observation(t,request)`在model_action(t)前、step(t+1)后；10个真实历史首帧trace均如预期拒绝`missing or ambiguous independent decision_observation event`。没有往历史trace补记录，没有借新request认证历史capture。
4. 新helper严格校验terminal身份/valid/steps及capture bytes SHA、内部NPZ身份，并返回实际trace SHA；**terminal JSON文件SHA并非该函数的输入/输出**，正式publisher仍需读取实际注册terminal并在sidecar保存其SHA。model_action/step目前只按tick/order/动作签名验证，没有单独检查它们携带的request_id；未来事件字段要与云端实际实现一致。
5. 新request_id为身份+字段摘要的确定性SHA，相同unit/attempt/tick/obs得到同ID；并非随机UUID。重试/去重应尊重这个事实，不能沿用V112交接中的UUID建议冒充当前实现。
6. `stage_bundle.EXECUTION_SOURCES`当前16项不含decision_binding.py；正式采集若依赖新helper，应由云端更新新计划的source集，stage_native会检查集合精确相等及每文件SHA，不能编辑旧冻结计划/快照以过关。
7. `stage_job.py:43-47`真实计算attempt_index并增加unit.attempt，但未把attempt_index写入传给initialize_unit的unit；仅在:59终态record.update写入。逐决策身份不能在初始化时按unit_id猜retry，云端须显式接通该值。当前stage_native.unit_start也没有source_episode_id/attempt_index/job_id；真实父job与unit字段可分别从owner/job.json和initialize参数获取。

补充本地受限旧入口：`benchmarks/b1k2026/simulation/behavior_earlier_policy.py:31`严格固定kind=b1k2026_stage_restore、mode=behavior_earlier_policy、gpu0、seed42、max_steps60、port5586；:48 prepare验证v109唯一正控和每模型最多一次，不能作为通用诊断入口。本轮只读，不提交。不要误找evaluation/behavior_earlier_policy.py（该路径不存在）。

## 交付与保护

完整实际函数摘录在`diagnostics-v113/actual-source-excerpts.md`；精确本地扩展diff在`preserved-local-extensions.diff`；本轮最终文字另直接提供接线所需源码，而非只给路径。真实请求字段例来自v102归档，未提交。

V112十份manifest和31PNG共41文件SHA不变；服务PID2155542 / active/running / NRestarts0不变；暂停2978a76a4f85保留。未重载8765、未触碰他人资源、未新建Agent、未训练/推理/评估、未改模型/冻结代码。仅云端两份新增源码及本轮测试证据/计划进度落盘。
