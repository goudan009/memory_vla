# V111：8765 诊断正式发布与真实验收

类别：工程；主题：工作台结果诊断发布；方案：复用 V110，正常重载工作台、只读线上验收。2026-12-07 用户明确授权发布。没有创建 Agent、训练、推理或闭环评估，没有 Git 写操作。

## 实际发布

- 18:33:39 CST，通过既有 `systemctl --user restart memory-vla-web-8765.service` 正常发布一次。主 PID **1645034 → 2155542**；`KillMode=process`、active/running，`NRestarts=0`。没有更改 systemd 单元、端口、驱动、冻结快照或模型。
- 服务刚启动、监听尚未建立时第一次探测返回 connection refused（HTTP000）；初始化完成后真实 GET **200**，不是第二次重启。新增 `/api/episode-diagnostics` 已不再是404。图片 GET 也实际返回 **200/image/png**。
- 当前 server.py 相对云端 ce2211c 的本地扩展为14增/9删：v00/v01恢复发现、训练身份、auto-evaluation/recover、v01视频路径；HTML相对4fb0a2c为6增/5删：逻辑组备注来源与缓存版本。全部原样保留，无整文件替换。精确对比在 `diagnostics-v111/preserved-local-extensions.diff`。
- 13份精确备份（源码、服务持久记录、暂停评估元数据/trace）逐文件大小/SHA验证；重载后这13份原文件SHA全部未变，详见 `preflight.json` / `postflight.json`。本轮不改生产源码，只新增本轮审计/测试脚本、报告和一个严格绑定的诊断产物目录。
- 发布针对性CPU回归 **60 passed / 6.60s**：diagnostics、V0.1路由、auto恢复、continuation产物/视频、评估控制。V110的48 passed/2 skipped、32 Node与隔离Firefox证据复用，不重复相加。

## 暂停记录与资源

`2978a76a4f85` 是 eval012 的静态暂停记录，原生runner.json明确paused，查询 `pid=0, returncode=130`。用全新 LaunchManager 和真实持久记录调用 `restore_evaluation_jobs()`，仍得到原ID、原目录、pid0、poll130、stage_plan存在。systemd实际cgroup状态仅见管理进程和监控/同步子进程，没有该评估worker。重载后再次查询仍paused/pid0；job.json、runner.json、stage-native-spec、stage_diagnostics、progress SHA不变。**没有恢复、删除、补跑或改变暂停记录。** 源推理PID4191264此前释放证据在v102回执保留，没有因发布重新启动。

前后评估99条、Benchmark65条等记录ID集合一致，训练/推理/评估活动列表为空；auto计划只剩complete/existing/review，未发起新任务。`postflight.json`保存逐接口200与ID核对。

A100 SSH只读nvidia-smi实际核实：GPU0 UUID182f3808…、GPU1 UUIDa9b38e95…，外部进程PID1482753，命令 `/nvme3/data_dyd/serf/envs/robotwin2-pi05-aloha/bin/python`，各70581MiB/100%；GPU2为32MiB、GPU3为36MiB。归属不在本任务，**未停止/重启/占用/修改**。本机4090监控健康，未使用GPU做本轮验收。详见 `a100-external-resources.txt` 与前后services。

## 线上 Firefox：真实响应、无fixture

脚本 `tests/workbench_episode_diagnostics_live_v111.py` 使用系统Firefox，访问正式8765；未拦截fetch/未替换响应，未发送作业控制请求。截图、逐项响应与DOM证据在 `diagnostics-v111/live-browser.json`、三个 `*-live.png`。

|真实source job|实际unit|步数|最大抬升m|已发布帧|实际检查|
|---|---|---:|---:|---:|---|
|0f40e7c54a44（V0.0 Train02120k）|ep8185-f1622-f2173-r001-a01|1102|2.980232238769531e-7|0|真实API200、曲线、步数、未采集项|
|e4042735121f（V0.1 λ0）|ep8185-f1622-f2173-r001-a01|1102|2.980232238769531e-7|0|真实API200、曲线、未发布视觉提示|
|8da3174da770（V0.1 λ0）|ep8187-f1808-f2229-r001-a01|842|1.7881393432617188e-7|1|API200、实际30Hz、PNG200且Firefox解码/SHA匹配|

均在真实逻辑组内选择成员，`diagnosticTarget`请求的是 `b1k2026/<source job>` + `native:<unit>`，不是batch ID或展示序号。切换成员不串用图片；0帧回合仍显示“本回合未发布视觉或残差关键帧”。三段原视频均实际解码672×448，无媒体错误，Range1024字节均 **206**。

普通初次加载、刷新以及 B1K2025→LIBERO→B1K2026 往返均 **0诊断请求**；点开折叠区才有请求。真实缺失夹爪参考距离/物理接触显示“未采集”，不是0。抬升真实数值极小，界面cm两位小数显示0.00，这是显示精度，API保留非零原值；不推导行为成功。故障重试/过期响应隔离沿用V110隔离回归，本轮没有故意破坏线上服务制造故障。

## 46帧核对与仅一帧发布

旧报告“没有新schema的manifest”正确，但不能推论“46帧都无法绑定”。本轮进一步读取了实际归档：

- `spatial-lambda-rollout-bindings.json` 有connection→真实job/env/unit/attempt、source/seed、首RGB与动作匹配证据。
- `spatial-lambda-sparse-tenstate-summary.json` 有10态46帧逐帧control_tick、observation_sha、capture_sha、receipt_sha、trace路径/SHA，以及实际客户端float32转换后动作误差0。
- 本轮对 **10条trace、46份receipt和46份capture NPZ** 重新SHA核验全部通过，见 `46-frame-audit.json`。不是46张都已有可直接信任的发布PNG。

只选择job8da3174da770/source8187/attempt1/control_tick0做独立绑定：注册terminal valid、seed43、state_ref、842步、job.json checkpoint SHA `925ffae3…`；trace SHA与summary一致；transfer清单中的raw/receipt/capture大小和SHA一致；full observation SHA `7087c5ac…`、三路实际RGBA SHA逐项等于该trace的tick0 observation_refresh；receipt post-TE动作经真实float32转换后 **等于model_action(tick0)并等于step1实际action**；NPZ metadata identity一致、lambda0 effective_delta全零。不是另一个条件或离线单观测冒充闭环。

CPU使用原有 `spatial-lambda-rollout-plots.py` 从该已验证归档重绘，未运行模型或仿真。系统Python缺matplotlib，改用已有 `src/v1_groot_memoryvla/.venv/bin/python`，没有安装依赖。旧PNG由Matplotlib3.11，新环境3.10.1，文件/像素不能据此宣称一致，因此**不发布未溯源旧PNG**，发布当前从绑定原数组重绘的PNG，SHA `9adf24a884b6e0bd927538d3f1b3267dd0c5193d79271c6a1ce260de97b64740`。

发布位置：`Output/B1k2026/v0/v01/train001/step020000/eval/task040/eval008/diagnostics/ep8187-f1808-f2229-r001-a01/manifest.json`，schema为 `workbench-episode-diagnostics-v1`，identity逐字段严格采用线上read()返回。真实原HDF5 SHA重新计算匹配 `cfe17879…`；`data.attrs.config.env.action_frequency=30`，并核对执行stage-native-spec记录的stage_scene源码SHA及30Hz强制检查，作为control_hz_evidence。没有用视频fps或墙钟吞吐冒充频率。

PNG/manifest在同文件系统pending目录构建、逐文件SHA/身份校验后原子rename发布，再用read()/image()以及正式HTTP/Firefox读回核验。未修改原trace、job、成绩。全部证据在 `frame-publication.json`。

剩余45帧：服务端identity本身未写source job/unit/attempt/trace SHA，需要外部binding+terminal/trace join；tick>0的模拟端并非每tick保存obs SHA，不能仅凭connection计数推定观测一致。summary中已有执行动作核验值得复用，但本轮未逐张完成独立obs/tick核对、重绘与发布。目标mask、真实视频帧同步仍缺失；不将attention叫TCP、目标接触或因果归因。原λ1 V0.1正式历史回合没有绑定图，**未将λ0图绑给λ1**。

## 云端一键接线：现有精确入口

这里只交接入口，不发布通用启动选项，不解除固定协议守卫。

|位置/函数|已有字段/职责|仍需通用接线|
|---|---|---|
|workbench/jobs/benchmarks.py:132 `BenchmarkManager.prepare` → restore_workbench.py:41 `prepare`|kind=b1k2026_stage_restore；mode显式分派；同一 /api/benchmarks/preview,start 生命周期|复用生命周期，不私建launcher|
|simulation/behavior_earlier_policy.py:31 `validate_request`，:48 `prepare`|固定gpu0/model=train02120k或train00120k/seed42/max_steps60/port5586；要求唯一成功295步正控；每模型一次已用完|不能直接重放请求或放宽门禁；通用方案应独立受批计划/证书/预算|
|simulation/behavior_earlier_policy.py:84 `worker`，:106 `event`|runtime_dt真实30/120/30；每步grasp_frames/physical_contacts/joint_mapping，policy_request签名、model_action、step；物理特权量仅写诊断|其earlier-policy.jsonl是restored→terminal格式，不是旧read()要求unit_start→unit_stop；通用采集须输出注册terminal stable unit和相同trace契约，不能直接嫁接|
|simulation/behavior_capture.py:64 `measure`|已验证碰撞支持几何中心、刚体接触对、实际关节名/limits；未证实factory TCP保持null|复用测量函数，别以held替代物理接触|
|inference/workbench.py:88 `NativeInferenceManager.prepare`，inference/server.py:18 `validate_behavior_seed_spec`、:44 `session_server_class`|behavior_seed=42；GPU3/5586、原TE/RTC off、与residual/spatial observer互斥；server metadata存seed schedule|保留原模型及seed规则，不混用未验证组合|
|inference/behavior_seed.py:28 `install`|连接独立seed=42+control_tick，reset归零；真实noise SHA|复用，不另造随机协议|
|evaluation/spatial_ablation.py:133 `install`，:210起lambda分支|residual_diagnostic=paired/lambda0/lambda1；tick0/60/180/360/720最多5捕获；connection UUID、checkpoint、obs SHA、动作、noise、NPZ、receipt|未来显式传并绑定source job/unit/attempt、trace/decision/tick；当前纯connection计数不是正式回合身份|
|evaluation/spatial_ablation.py:149 paired分支|`__spatial_diagnostic__`中source_episode_id只准8182/8187/8188、seed42/43/44、request_id必填；只做真实同输入配对，不等于物理闭环|特权测量不可放进policy；不把paired单观测图绑定历史闭环|
|simulation/spatial_capture.py:26 `prepare`、:101 request|固定native_spatial_capture入口；单次认证观测；现有request缺paired要求的seed/request_id|不能不带字段就接paired；先按批准protocol补明确身份，不泛化到任意源|
|workbench/artifacts/episodes.py:8 `resolve`；episode_diagnostics.py:145 `read`、:174 `image`|原注册job→terminal native unit→trace；manifest identity严格相等；PNG SHA；不接任意路径|继续复用；v109若接入需独立真实注册/适配，不放松身份|
|ui/result_viewer.html:4193 `diagnosticTarget`；adapters.js:261|`episode._diagnostic_run`、`_diagnostic_episode_key`定位真实source；折叠lazy fetch|沿现有回合详情，不新增一级页|

实际归档请求（只作字段示例，**不得重新提交已用完预算**）：

```json
{"kind":"b1k2026_stage_restore","mode":"behavior_earlier_policy","gpu":0,"model":"train00120k","seed":42,"max_steps":60,"port":5586}
```

原始文件 `Output/B1k2026/engineering/behavior-diagnostics/train001-policy-request-v109.json`。推理实际请求 `train001-inference-request-v109.json`：device=a100、benchmark=b1k2026、checkpoint精确step020000、gpu_index3、port5586、task=make_microwave_popcorn、language_mode=task_description、behavior_seed42、原source_dir/python_path。Train021实际请求在 `train021-policy-start-v109.json` 的plan.config保留。

v102实际服务请求 `Output/B1k2026/engineering/workbench-reliability/spatial-lambda-serving-request.json`：device=a100、benchmark=b1k2026、gpu_index2、port5585、精确V0.1 checkpoint、`residual_diagnostic:"lambda0"`，不是V111授权启动配置。其实际稀疏receipt示例为 `outputs/eng028-lambda-core-rollout-20261206/connection-39c858503dc84388ba0334c7d8555a1b/tick0000-call0.json`。

## 交付边界

正式服务已发布，行为API/浏览器及严格绑定1张λ0图实际验收完成。未验收：其余45帧逐张发布、λ1有图回合、精确视频同步、通用一键诊断启动、v109额外物理量的通用结果适配。未启动实验补齐这些缺项。暂停记录保留，所有外部GPU任务未干扰。后续无需为本轮发布再次重启8765。
