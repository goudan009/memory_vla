# 8765 诊断覆盖只读核验（2026-12-07）

结论：**不要直接部署 949c5057**。10 个真实历史回合均未绑定 joint/action mapping；用原封不动的新旧 `diagBehavior` 函数读取相同真实 HTTP 响应，旧版关节位置曲线 1 条，新版 0 条。另用 949c5057 后端源码在内存读取两个真实阶段回合，新后端仍未提供 mapping，不能通过同步后端解决这个回归。

本轮仅 GET、读取已有文件、CPU 测试和真实浏览器查看。未修改正式源码/UI、未发布 manifest、未同步 Git、未部署或重启服务、未训练或 GPU 评估、未新增采集；未重复 187 回合全量验收。新增内容仅为本报告目录的证据和 /tmp 核验脚本。未向云端发送消息，以下内容可直接交接。

## 1. 实际部署

- 本地 Git HEAD：`3b69beb6d853c3fa5dc4d2327db6da033224d503`。
- 已有 origin/main：`949c5057c0e1f230178692beb0a2f123b36215e7`（本轮未 fetch）。
- 8765 实际 HTTP HTML 与磁盘文件、`abb53b4:workbench/ui/result_viewer.html` 逐字节相同，与 949c5057 不同。
- HTML SHA256：`4793d810aae20aef0dd5933cafdf283ca08589e439deba2c301ea2499d66ceb6`。
- `memory-vla-web-8765.service`：active，MainPID `2619992`；本轮未触碰服务。
- 后端保留上一轮严格身份校验修复。本轮以真实 HTTP 响应和精确身份核对结果为证，不把 Git HEAD 当成全部已加载代码的 SHA。
- 证据：[deployment.json](deployment.json)。

## 2. 为什么页面看起来只有动作曲线

|区域|真实已有产物|实际 API / 页面|缺口|
|---|---|---|---|
|L1 空间定位|8182、8187：与 trace/checkpoint/terminal 绑定的几何 NPZ，逐步 XYZ/旋转/到袋物体原点距离|缺少 `grasp_distance_m`、`grasp_angle_deg`、`grasp_object_frame_error_m`，页面空态|API 没读取这些 NPZ；已有字段要求成功示教参考，几何产物语义与其不同，不能直接冒充|
|L2 视觉感知|10 个已认证历史回合，31 张正式 attention PNG；另有 210 张分相机隔离渲染图|31 张 HTTP200、hash一致；真实页面能显示历史合成图，但 `presentation=[]`，走旧图 fallback|三相机结构化结果尚未发布到正式 manifest；不是这些已认证首帧完全没有 RGB/attention|
|L3 网络分析|上述 capture 有 FM 残差；独立 paired 请求有真实 `physical_chunks.npz`|上述10回合 `presentation` 无 network、无 residual 图；8187 页面明确未绑定|残差有结构化发布缺口；physical_chunks 另有身份不匹配，以及 schema/API/前端未接入，不能按 source ID 强挂|

“全部都没有采集”与证据不符；“直接把已有数据挂进去就行”也不成立。L1 的参考语义和 L3 的闭环决策身份必须保留。

## 3. 已验证的闭环回合身份及 API

以下10个回合逐一与原认证证书中的 terminal row 和 identity 完全相等。共同 checkpoint：`925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da`。

|source|真实 job|unit_id|attempt / seed|
|---|---|---|---|
|8182|2dddb45f6bd5|env01-ep8182-f1712-f2189-r001-a01|2 / 42|
|8188|2dddb45f6bd5|env02-ep8188-f891-f1133-r001-a01|2 / 43|
|8187|8da3174da770|ep8187-f1808-f2229-r001-a01|1 / 43|
|8181|114749c1dc03|env01-ep8181-f1506-f1849-r001-a01|1 / 42|
|8186|114749c1dc03|env02-ep8186-f1608-f2093-r001-a01|1 / 43|
|8190|ea9d153f9261|ep8190-f1267-f1642-r001-a01|1 / 42|
|8191|7900866c3b9f|env01-ep8191-f1332-f1761-r001-a01|1 / 42|
|8192|7900866c3b9f|env02-ep8192-f1207-f1515-r001-a01|1 / 43|
|8183|6b545287738e|ep8183-f1182-f1483-r001-a01|1 / 42|
|8185|e4042735121f|ep8185-f1622-f2173-r001-a01|1 / 42|

实际接口例子：

```text
GET http://127.0.0.1:8765/api/episode-diagnostics?run=b1k2026%2F8da3174da770&episode_key=native%3Aep8187-f1808-f2229-r001-a01
GET http://127.0.0.1:8765/api/episode-diagnostics/image?run=b1k2026%2F8da3174da770&episode_key=native%3Aep8187-f1808-f2229-r001-a01&frame=lambda0-right-arm-tick0
```

8187 的实际诊断 identity：842 步、attempt1、seed43；trace SHA `c7c3ed55d98b1acee1b21e293328eaf4a8d18afcc92d756ae350ca277e5834ff`；state_ref `native-state:167b0fdc2d4de23578af4ac4599a11cfd81a7e6bd029cccb00e6cf541aea9429`。

全部10回合：28维真实关节、23维执行指令，`summary.joint_mapping` / `summary.action_mapping` 缺失，`presentation=[]`。已发布 attention 只有 control tick0，不代表完整时序视觉采集。

完整响应保留在 [api-responses.json](api-responses.json)；精确 manifest、原始 capture/raw/receipt 路径及 SHA、图片 HTTP 状态在 [live-coverage.json](live-coverage.json)。

## 4. L1 可复用几何及语义限制

已有目录：`Output/B1k2026/engineering/workbench-reliability/spatial-lambda-core-geometry-v2/`，含 `8182.npz`、`8187.npz`、`summary.json`。

- 8182：954 个控制步，ticks1..954；trace SHA `89f6f38bd81051f83d77c3988b551ee5a8001ba1e218c513579b4f89a636efed`；右侧中心到袋原点最近 `0.5655342300451038 m`，tick12。
- 8187：842 个控制步，ticks1..842；右侧中心到袋原点最近 `0.6371628960670505 m`，tick382。
- 已复核 trace、terminal、checkpoint、校准 SHA；XYZ 范数与距离数组及 summary 最小值一致。具体 NPZ hash / terminal hash 在 [geometry.json](geometry.json)。
- 校准：`outputs/benchmarks/web/20261206-224354-0a4557f1/train-8000.json`，SHA `39af96db15ca906d16892413d75e153387059a9d59bad21f1a2eaf32bdfde390`。
- 数组：`control_tick`、`left/right_object_from_grasp_xyz_m`、`left/right_object_from_grasp_rotation`、`left/right_distance_to_bag_origin_m`、`left/right_eef_validation_error_m`。

这里是**测得碰撞支撑中心相对于袋物体原点**，不是 factory TCP、真实接触点、成功示教抓取位姿或成功距离阈值。云端若接入，须按这个真实语义绑定，不能改名为“成功参考误差”。当前 `reference_distances` 明确要求 `successful_train_demos` 参考，未提供该参考时返回 None。

可复用既有构建器：`Output/B1k2026/engineering/workbench-reliability/spatial-lambda-geometry.py:26` 的 trace/terminal/state/checkpoint 绑定，以及 :36 的 EEF 独立校验和 :41 的真实相对位姿数组。本轮未运行构建器。

## 5. L2 可复用产物、实际页面

正式图来自 `reports/workbench/diagnostics-v112/publication.json` 中的10个认证回合。全部31张通过实际8765 GET、SHA与正式 manifest 比对、PNG解码。

分相机隔离产物已存在：`reports/workbench/diagnostics-v114/rendered/<source>/`，每回合21张，本轮共复核210张已有文件 hash，未重新渲染。原始归档、RGB 独立绑定等证据见 `reports/workbench/diagnostics-v114/real-archives.json`；已重新核对 capture/raw/receipt hash。8187 的可复用结构化示例 manifest：`reports/workbench/diagnostics-v114/isolated-unit/diagnostics/ep8187-f1808-f2229-r001-a01/manifest.json`，仅隔离样例，不是线上发布结果。

已有发布器 `workbench/artifacts/diagnostic_presentation.py:115 publish_verified_capture` 要求调用方独立核对源绑定，只接受已有认证 attention tick，保留旧图并原子替换 manifest。本轮未调用。其函数存在并不等于发布工作已经通过验收；前轮报告中的旧录像 fixture 阻塞不能由本轮14个范围测试代替验证。

**其他36个稀疏 tick 未有独立 simulator RGB 绑定**，不能因存在服务器 raw 就自动发布。当前已核验可复用范围是这10个历史已认证 tick0。

真实 Firefox 1440 宽页面，选中聚合评估的第3单元，实际 API target 是 `b1k2026/8da3174da770` + 上述8187 native key，而不是聚合目录。聚合 `_annotation_key` 为 `8da3174da770:ep8187-f1808-f2229-r001-a01`，与 `_diagnostic_episode_key` 不同；截图核验已检查真实 target。

页面 L2 图实际 `naturalWidth=1210,naturalHeight=1320`，图片请求为上文真实 endpoint；无水平溢出。旧合成大图缩放后标签偏小，没有新版分相机控件；这是现状观察，本轮未改 UI。

- [L2 实际热图截图](02-live-8187-L2-real-heatmap.png)
- [L1 空间缺绑定截图](01-live-8187-spatial-gap.png)
- [真实浏览器 DOM/identity 证据](live-browser.json)

## 6. L3 独立配对数据：有效，但不能挂到上述闭环回合

仅抽查下面3个现有请求，不跑推理、不复核全部18组历史请求：

|现有目录（outputs/eng028-lambda-native-pairs-20261206/ 下）|关键差异|
|---|---|
|v102p0b-ep8182-seed42|obs SHA `bd1a255da2dcd7d025f13d382e23af758e13bb8201bad32f76f0b0d9b53bb8d0` 不等于闭环8182 tick0的 `4556521b1017dcd181489c6425b590d8afb64535a2c11a79902dcaa41b82aff4`|
|v102p0b-ep8187-seed43|obs SHA 不同；receipt 的 unit 为 `env02-ep8187-f1808-f2229-r001-a01`，闭环实际 unit 无 `env02-`|
|v102p0b-ep8188-seed44|obs SHA 不同；请求噪声 seed44，闭环 seed43|

3组均验证 receipt / physical_chunks / raw_observation / lambda0&1-call0 的 SHA及字节数与既有 transfer manifest 一致。`native_physical_chunk0`、`lambda1_physical_chunk0` 为 float32 `[1,16,23]`；first_action 为 float64 `[23]`；初始噪声 float32 `[1,40,132]`。native/lambda1 chunk及first_action逐位一致；三路保存噪声一致；lambda1-vs0存在非零差异。8182 chunk 最大差 `1.3200169801712036`，这不是改善/成功证据。

receipt 标识为 `kind=direct_websocket_diagnostic_request`、`protocol=v102-residual-paired-v1`、`decision_id=restore-first`，不是工作台闭环 job。三组均缺 `job_id`、`attempt`、`attempt_index`、`trace_sha256`、`control_tick`、`terminal_sha256`。同 source/checkpoint/seed 不足以证明同一次决策。具体 request、observation_source_job、完整 hash、shape、门控见 [physical-pairs.json](physical-pairs.json)。

目前上述10个线上回合中**可验证已绑定的 L3 physical-pair 样例为0**。实际8187页面显示“本回合没有已绑定的模块诊断或物理动作配对证据”，没有绘制虚构矩阵：[L3 实际空态截图](03-live-8187-L3-unbound.png)。

此外，当前发布器只产出归一化 FM RMS；API `_presentation` 只接 raw_delta/effective_delta/native_velocity，页面只画这些残差高级矩阵或旧 residual PNG。没有 physical_chunks 的工作台读取/展示路径。独立配对数组可保留供云端明确设计身份契约，但不能降低现有闭环身份约束。

## 7. 949c5057 部署门槛实测

[949-compatibility.json](949-compatibility.json) 保留全部输入 identity、旧/新函数返回及语法结果。

- 使用真实HTTP的10个历史响应，原样提取新旧 `diagBehavior`，在 Node 最小 DOM stub 中执行 `quality + position`：10/10旧版画1条关节位置曲线，新版0条并给 mapping 未绑定空态。
- 在内存载入**准确的949c5057后端源码**，读取真实8182、8187已注册阶段记录：二者仍无 joint_mapping/action_mapping，再走949函数仍0曲线。这没有启动候选HTTP服务，也没有冒充候选版本浏览器验收。
- 949 `diagMotionVariation` 还要求 mapping 长度与 channel_count 一致；缺 mapping 时源码直接 return，会隐藏原有关节变化热图。本条为源码门控证据，未声称对候选版本做过完整热图浏览器渲染。
- 云端后端 mapping 从 `_full_episode -> _read_common_motion` 返回；阶段 `read` 路径没有补 mapping，且该后端改动未产出 `action_mapping`。因此新采集完整任务有 joint metadata，也不自动保证“执行指令”可用。

修复要求应交由云端处理：历史 mapping 需可验证绑定或保留诚实的历史兼容路径，不能凭索引发明名称/单位；没有绑定之前不得把949覆盖当前可见曲线。

## 8. 测试、范围和交接

CPU测试：

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts:train:evaluation/scripts python3 -m pytest -q -p no:cacheprovider tests/test_workbench_episode_diagnostics.py tests/test_workbench_diagnostic_presentation.py tests/test_b1k2026_behavior_geometry.py
```

结果：**14 passed in 3.93s**。当前 HTML 与949各3个内联 JS block，共**6个语法检查通过**。语法与范围单测通过不消除上述真实历史兼容性失败。

源码最小片段及精确位置单独列于 [SOURCE_EXCERPTS.md](SOURCE_EXCERPTS.md)。这些是现有代码摘录，不是补丁。

本轮不宣称完整任务 L1物理/L2/L3全覆盖，也不把独立配对请求当作闭环回合。当前阻塞：949历史mapping回归；L1真实几何与成功参考语义不同；L2结构化正式发布未完成；L3物理配对既缺准确闭环绑定，也缺API/前端读入路径。以上均保留给云端编写最小补丁，未在本地修改正式代码。
