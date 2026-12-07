# V114 云端诊断展示：本地同步与验收回执

状态：PARTIAL / 发布暂停。云端新诊断代码、真实归档renderer/publisher隔离验收及候选Firefox检查通过；广回归中的旧视频流水线fixture仍失败。依据用户“若测试失败返回证据、云端修复”的要求，不修正式功能/测试、不放行现网部署。没有重载8765，没有向正式10态manifest发布新图。

## 同步及回退边界

只读本机Git对象，未fetch/pull/add/commit/merge/push。通过apply_patch移植指定commit：c247680 episode_diagnostics.py，b1e3db2 diagnostic_presentation.py，c3fa2ff test_workbench_diagnostic_presentation.py，75853cd test_b1k2026_decision_binding.py；这4文件与精确blob逐字节一致，SHA见diagnostics-v114/sync.json。

16b67a2 HTML仅移植云端诊断CSS、KPI/媒体布局HTML、诊断JS和对应宽屏规则。其余本地logical batch备注定位、origin source映射、workbench_adapters.js?ui=21全部保留；候选对云端仅剩这些既有本地差异。备份在diagnostics-v114/backup/，候选在candidate/workbench/ui/result_viewer.html，精确增量在v114-increment.diff。

发现广回归失败后，将生产HTML按备份恢复，避免静态HTML先于后端验收生效。当前HTTP /返回的HTML与备份逐字节一致。后端新Python代码仍在工作区供云端审阅/复测，未重载；实际线上API返回中仍无presentation字段。完整生产部署未执行。

## CPU实际结果

命令：`PYTHONPATH=. python3 -m pytest -q tests/test_workbench_diagnostic_presentation.py tests/test_workbench_episode_diagnostics.py tests/test_b1k2026_decision_binding.py tests/test_b1k2026_behavior_diagnostics.py tests/test_episode_heatmap_publication_v112.py tests/test_groot_live_videos.py tests/test_groot_episode_results.py tests/test_groot_video_names.py tests/test_groot_video_pipeline.py tests/test_workbench_annotations.py tests/test_b1k2026_stage_annotations.py tests/test_b1k2026_continuation_artifacts.py tests/test_b1k2026_evaluation_controls.py --junitxml=reports/workbench/diagnostics-v114/cpu-tests.xml`

真实总数：95 passed / 10 failed / 2 skipped，20.68s。新presentation 2/2；episode 4/4；decision binding 9/9（V113别名失败已由75853cd修复）；behavior 4/4；V112真实历史身份门禁8/8，共27项诊断相关通过。其他68项结果/视频读取/标注/控制回归通过。两项skip是既有环境依赖，不计为通过。候选HTML三段内联JS均node --check通过。

10个失败均为未修改的tests/test_groot_video_pipeline.py参数化fixture：complete/interrupt/exception/physx/invalid × 1/2env。未加载模型或启动模拟器。

云端可直接核对的具体问题：

1. tests/test_groot_video_pipeline.py:27-35仅复制旧脚本清单；被复制的scripts/groot_eval_output.py:11实际`import b1k_metrics`，临时目录缺少该模块，首轮报`ModuleNotFoundError: No module named 'b1k_metrics'`。
2. 仅在进程环境补齐现有绝对PYTHONPATH后做1个有界诊断（video-env-probe.xml），暴露第二个过期点：test:148假nvidia-smi只`printf '0\n'`；scripts/run_groot_priority_eval.sh:424-426实际查询memory.free,memory.used并`free, used = map(int, raw.split(','))`，报`ValueError('not enough values to unpack (expected 2, got 1)')`，以blocked_before_task退出。没有为通过测试改启动器或绕过资源核查。
3. test:178硬编码`evaluation/V_1/baseline/groot_task26_1`；真实当前启动器输出`evaluation/V_1/baseline/task26_eval01`。这是源码/输出证据可确认的第三处fixture差异，尚未修复前两处后执行到该断言，不宣称已完成后续流水线验收。

没有修改上述测试、正式启动器或GPU规则，交云端修fixture后再回归与部署。

## 10态真实数组验收：正式新增发布0张

real_archive_probe.py复用V112 summary/bindings/core+extra transfer manifests、verify_decision及真实终态/API登记：逐态重新验证capture/raw/receipt文件SHA与大小、真实source job/unit/attempt/attempt_index/seed/checkpoint/trace SHA、tick0三路RGB observation_refresh、full observation SHA、post-TE float32 model_action/step精确一致。只选独立认证tick0，不认证后续36帧。

来源8181/8182/8183/8185/8186/8187/8188/8190/8191/8192均由云端render_capture生成21张224×224 RGB PNG，合计210张，位于diagnostics-v114/rendered/，仅测试产物。每张逐文件SHA与PIL真实解码通过。

camera_map来自实际capture.layouts和原生r1pro.py:44-46：head→zed_link；left_wrist→left_realsense_link；right_wrist→right_realsense_link，完整raw key与config SHA保存在real-archives.json。query_nodes严格复用V112 plot GROUPS：global=[global]、left_arm=[link:left_arm_link7]、right_arm=[link:right_arm_link7]；未擅自扩为全臂平均，未发布夹爪query。

三相机、三query及semantic/fused共用同一决策色标。示例8187 scale_max=0.06599584221839905；global/fused相机mass：head=0.0321369571258856，left_wrist=0.6453905388116254，right_wrist=0.32266157943422513。

8187右臂FM四步原始残差RMS=[1.031055548150193,1.232406744364528,1.5210481962965094,1.6502598171037688]；实际施加=[0,0,0,0]；原生速度=[0.16751478787556898,0.23197699887557663,0.49643314122574167,1.0101549084285146]。这是归一化flow量，不能称为关节物理速度。全部10态effective_delta真实为零，raw_delta存在非零。

单态publisher验收：将8187原job.json、真实trace、旧manifest及旧PNG字节复制到明确隔离的isolated-unit/，调用原云端publish_verified_capture追加21图，再调用read/image校验身份、presentation和PNG SHA。不是新job，不回写原日志、不向正式目录发布。真实原manifest SHA与原图保持。其余9态只CPU render，未对正式或隔离manifest追加。

## Firefox证据：隔离候选，非现网发布

candidate_browser.py使用真实系统Firefox，临时只读HTTP服务提供候选HTML与上述真实8187复制单元诊断；其他GET代理原8765；所有POST拒绝405。没有浏览器fetch拦截，也不应将这个隔离API误称为正式8765新API。

1440×900及1920×1080各三张真实截图：candidate-<宽>x<高>-behavior.png / visual.png / network.png；实际viewport经innerWidth/innerHeight核实。已实际查看截图。

通过：默认KPI与行为图无需展开；行为物体抬升曲线、held条、分组动作差分RMS；视觉全局/左臂/右臂×原始/语义/融合，三张独立真实图同时HTTP200解码，SHA与云端renderer产物一致；共用色标与真实camera mass；仅Step0 1/1，单采集时刻滑条禁用；网络三分量图与四步矩阵，实际施加六组均0.000且柱宽0%；无横向溢出；逻辑组内8187→8182→8187诊断及备注source目标正确且不串旧图；跨B1K2025/Libero/B1K2026及普通刷新0诊断请求。

当前真实逻辑组id=v01-train001-20k-lambda0-three-v102，8187诊断与备注均使用source job8da3174da770、native:ep8187-f1808-f2229-r001-a01；不是batch id。原672×448录像实际解码，Range返回206。

另运行既有tests/evaluation_video_refresh_browser.py，使用候选HTML与原静态assets，真实Firefox/CPU MP4的录制等待、封口发布、错误重试、刷新保留播放位置、关闭录像、三benchmark及1440/1024/768/390/320布局通过。首轮测试注入PAGE路径导致sibling静态assets解析到候选目录，已只修正内存测试适配的with_name路径后通过；未改生产代码。

人工标注/备注后端回归通过，本地origin映射源码与浏览器目标保留；未对用户真实备注/标注做写入验收。正式8765新布局、新三相机API及新网络页未上线，不能报线上验收完成。

## 现网保护与剩余缺口

8765 PID2155542 / active/running / NRestarts0 / KillMode=process不变；没有发重载或作业控制请求。2978a76a4f85仍paused/PID0。jobs无running/starting/queued记录；部分旧终态记录留有非零pid字段，单独标注为陈旧登记，未当成真实活动进程或尝试停止。

真实线上10回合诊断API HTTP200；原31张图逐张HTTP200且SHA匹配；10manifest+31PNG共41文件SHA不变。7个既有执行/服务文件SHA与V113前相同。没有新Agent、Git写、GPU/模型/仿真评估/训练、核心网络或冻结采集接线改动。

未采集/未认证：抓取参考距离与姿态、认证TCP/双指物理接触、正式视频帧同步、后续tick及lambda1图；继续显示null/—。不按30Hz推导视频联动。

部署前待云端修复旧视频fixture并重新通过必要回归；随后使用已备份候选，先正式单态验收再发布其余9态及正常重载/线上Firefox。当前正式新增图片=0、原V112图片=31、隔离CPU渲染=210、隔离单态publisher=21，四者不混算。
