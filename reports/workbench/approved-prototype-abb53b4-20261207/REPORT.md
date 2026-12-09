# 已批准诊断原型：本机部署与真实浏览器验收

结论：已实际部署；验收未全部通过。三个主 Tab / 三个子页及主要交互正常，发现 3 项原型不符，详见下表。未重新设计 UI，未启动 GPU 训练或评估，未改原始实验记录。

## 部署及 Git 状态

- 云端来源：`abb53b4b9726ddde588e922b30e715a8d5908dac`，包含用户指定的全部 9 个提交，以及之后的 `b5e158d`、`a2f7a6d`、`abb53b4` 身份/精确峰值/播放游标修复。`git ls-remote origin refs/heads/main` 确认该 SHA。
- 实际部署 = 上述云端版本的 7 个相关文件 + 保留的本地身份校验补丁。HTML 与云端该 SHA 完全相同；未更改云端页面结构。
- 本地 Git HEAD 仍是 `3b69beb6d853c3fa5dc4d2327db6da033224d503`，不能将其冒称最新 main。持有 `.git/workbench-ui-autosync.lock` 的独占锁后执行 `git fetch origin main`，退出 255：`不能打开 .git/FETCH_HEAD: 只读文件系统`。没有 commit/push/merge 成功；没有 reset、强推、分支或 stash。
- 云端 7 个文件的现有对象已在本地可读，在持锁范围内通过差异补丁应用，保留上轮本地修复。各文件 SHA256 和与云端是否相同见 [deployment.json](deployment.json)。
- 工作台 `memory-vla-web-8765.service` 使用 `KillMode=process`，无 ExecStop/ExecStopPost；仅更新该 HTTP 进程，PID `2583900 → 2619992`。实际 `8765` HTTP 200，页面响应逐字节等于磁盘 HTML，SHA256 `4793d810aae20aef0dd5933cafdf283ca08589e439deba2c301ea2499d66ceb6`。
- [更新前](before-deploy.json) / [更新后](after-deploy.json)：所有所查作业 ID、PID、状态、自动评估计划及本机执行进程身份完全一致。原生评估 99 条、全局评估 571 条；训练原生/历史分别 16/10；推理原生 A100/本机/历史分别 63/2/104，所查注册作业均无活动项。远端 A100 GPU0/1 前后仍各使用 70579 MB、利用率 100%，未停止或接管这些工作。
- 187 个完整任务原始 result JSON 及存在的 progress 日志 SHA 与上轮验收一致。其他会话的训练巡检文件原本已有未提交改动，本次未编辑。

## 原型逐条验收

PASS 指本次真实页面/API 已覆盖；FAIL 指有明确反例；未验收不计作 PASS。

| 原型条目 | 结果 | 实际证据或失败位置 |
| --- | --- | --- |
| 左树止于评估集，右侧唯一回合条 | PASS | 两种宽度；左树回合节点 0，回合条 1；完整任务/阶段各 10 按钮，Task0 两按钮 |
| 顶部成功率、有效回合、平均回合耗时 | FAIL | 顶部仍为成功率、有效/计划、平均 Q、平均任务进度；平均回合耗时只在“详细指标”内。`workbench/ui/result_viewer.html:5024` / `:5039` / `:5216`；见截图 01/02 |
| 约 46:54 双栏，录像下同宽单列时间轴/事件/备注 | PASS | 1440 下列宽 481.17/564.83 px，左侧单列 481.17 px；1920 亦为两栏；无横向溢出 |
| 人工标注也在录像下的左栏 | FAIL | `#review-box` 仍在 `#episode-analysis-grid` 外，1440 下宽 1060 px，横跨左右栏；`workbench/ui/result_viewer.html:1875`。仅回合备注在左栏；见截图 01/05 |
| 恰好三个主 Tab，无 L4 | PASS | `L1 行为执行 / L2 视觉感知 / L3 网络分析`，数量和名称逐字检查 |
| L1 三子页与默认页 | PASS | `任务执行 / 空间定位 / 动作质量`，完整任务、阶段、切回合默认均为任务执行 |
| 完整任务原生条件时间轴，不当阶段/评分 | PASS | Task0 radio 条件、Task40 cooked/contains 条件真实绑定；页面明确“不是语义阶段或综合评分”；无真实首次满足/失效的历史记录，不编造变化 |
| 阶段仅显示当前绑定对象，非抓取不强制抬升/抓持 | FAIL | 实际开门任务 `52439c7ad5af` 的默认页仍画爆米花袋抬升/抓持，并称“当前物体”。`diagBehavior` 在 `workbench/ui/result_viewer.html:4758` 仅凭存在 `bag_lift_m` 绘图，未核对当前阶段对象；后端 `benchmarks/b1k2026/evaluation/behavior_diagnostics.py:187` 返回 bag 物理曲线。反例见截图 08 / browser-supplement.json；需要云端明确阶段与目标对象证据绑定，不能猜门状态替代 |
| 未绑定参考时不绘制空间定位曲线 | PASS | 真实阶段参考缺失显示说明，SVG path 为 0；完整任务亦不从录像反推 |
| 有绑定参考时距离/XYZ/姿态与恢复趋势 | 未验收 | 本次选择的真实阶段缺少可靠操作参考绑定，没有用虚构参考补图 |
| 动作指令、实测位置、实测速度可切换且不混同 | PASS | 真实阶段 23 指令通道、28 关节记录；执行动作图、位置图、速度图分别检查；未猜关节名称/物理限位/Chunk |
| 波动先全控制频率计算再压缩 | PASS | Python 回归验证；真实 954 步、600 显示采样，波动独立使用原始控制频率；未用显示采样推导峰值 |
| 波动蓝色行内幅值、无伪异常阈值 | PASS | 真实 1344 个格子使用 `#507fb9`，每行独立透明度，thresholds=null；明确深色不等于抖动异常 |
| 波动点击 → 对应速度/录像峰值步 | PASS | 点击关节索引 0 第 44 格，定位精确峰值 Step435，速度曲线索引0，录像14.5s；非区间起点431。视频是按时长近似联动，未声称精确帧同步 |
| 播放期间不重建热图 | PASS | 播放后格子 DOM 实例不变，游标/step 正常前进，无浏览器异常 |
| L2 三相机同观测原图/热图成对 | 未验收结构化新格式；旧格式 PASS | 实际只有 1210×1320 认证历史复合图，原样加载，不拆裁或冒充新结构化数据；见截图06 |
| 稀疏视觉采集步与偏移 | PASS | 选择控制步457，实际采集Step0，明确偏移-457步/-15.23秒；不声称图像同步 |
| L3 无绑定不绘制曲线 | PASS | 实际阶段显示未绑定说明，SVG曲线0；无物理配对、无残差矩阵数据时不造图 |
| L3 高级矩阵默认收起、真实物理配对 | 未验收真实矩阵/配对 | 对现有注册阶段的 manifests 查询未找到 residual/structured presentation 可用条目；不能把普通“数据说明”的折叠当高级矩阵验收。代码/CPU发布测试通过，真实矩阵默认收起仍需已有真实产物覆盖 |
| 录像拖动与时间轴双向、事件定位、Tab保持step | PASS | range→Step1000 与视频时长比例一致；视频中点反向更新step；完整任务条件事件点Step1、阶段结束事件Step954均能定位；三Tab切换step不变 |
| 快速切回合不跳错实例/不残留旧图 | PASS | Task40顺序2,6,3,10,1,9，最终env02/302/rollout3；Task0切至env02/302/rollout0；阶段10,1,8,2,7最终source8191；无视觉采集回合图片0 |
| 旧录像与折叠旧表格 | PASS | 实际视频可解码播放；回合明细默认折叠，展开仍有完整阶段单元、状态、步数、耗时与标注 |
| 备注、人工标注、统计/配置/日志旧功能 | PASS（功能）；布局单列另记 FAIL | 真实页只读展开已有表单、字段和统计/配置；保存/清除回归使用隔离浏览器测试，所有写入 mocked，未覆盖用户注释或分类 |
| 冷蓝、无默认RMS/张量/综合分 | PASS | 真实截图检查；仅显示真实数据和必要空态，没有填充假指标 |
| 1440/1920全页截图、文字与图可读性 | PASS，局限见下 | 8张全页、7张视口截图；主控件未见文字重叠/横向溢出；蓝色波动格可点击。历史复合PNG本身含较小且局部拥挤的英文注释，未裁切或重画；新结构化三相机/L3图没有真实覆盖 |
| 新完整任务真实采集 | 未执行，交科研Agent | MotionRecorder lifecycle/identity/hash/isolation/缺数据CPU测试通过，不代表真实机器人getter和整回合采集已实测；未运行GPU评估 |
| 身份、原记录与Git如实报告 | PASS（保护/报告）；Git发布阻塞 | 187回合HTTP身份错误0，raw hashes不变；本地补丁保留；Git只读，未声称远端同步成功 |

上述 3 项 FAIL 没有自行通过改布局或猜目标数据“修好”。本任务保留云端页面原结构，将反例交由云端按已批准原型处理。

## 实际数据覆盖

- 完整 Task40：`c24833597ad6`，首回合 `native:env01/json/make_microwave_popcorn_301_0.json`，instance301、rollout0、steps4857、success=false。条件 `cooked__popcorn1 is real`、`popcorn__bag1 is contains cooked__popcorn1`；均未观察到满足。
- 完整 Task0：`6c6e74ee73ef`，首回合 `native:env01/json/turning_on_radio_301_0.json`，instance301、rollout0、steps3225、success=false；`radio_receiver1 is toggled_on` 未满足。
- 全量已存在完整任务22作业/187回合：Task0 3作业/13回合，Task40 19作业/174回合。157回合有终态一致的有效条件日志；10回合没有条件数据，日志不能认证为条件时间轴；20回合没有条件日志和 action_steps。存在日志167份无重复/逆序控制步，action_steps 与终态 steps 无冲突。见 [http-audit.json](http-audit.json)。
- 跨env/instance拼错的Task0/40 key分别实测HTTP400。success保持bool，instance/rollout/steps保持int；本地终态步数修复用测试覆盖。
- 阶段：逻辑批次 `v01-train001-20k-lambda0-three-v102`，实际首回合原始run `2dddb45f6bd5` / `native:env01-ep8182-f1712-f2189-r001-a01`，attempt2、seed42、954步。checkpoint SHA `925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da`，trace SHA `89f6f38bd81051f83d77c3988b551ee5a8001ba1e218c513579b4f89a636efed`。
- 缺采集：完整 `f7518606c5f6` 没有条件图，阶段逻辑组 `0f40e7c54a44` 第10单元无视觉图；均真实空态。未发现可用现成Task34，不补跑。
- 没有把上述历史全任务称为已实现全套物理/网络诊断；精确video sidecar、通用目标语义、预测/TE/执行decision绑定及limits、原生DiT/真实mask、模块物理配对仍未完成真实覆盖。

## 测试

```sh
PYTHONPATH=.:scripts:train:evaluation/scripts python3 -m pytest -q \
  tests/test_workbench_episode_diagnostics.py \
  tests/test_workbench_diagnostic_presentation.py \
  tests/test_episode_heatmap_publication_v112.py \
  tests/test_b1k2026_progress.py
# 23 passed, 1 warning (PyTorch已有torch.jit.script弃用提示)

/home/1024201092WYH/.nvm/versions/node/v22.23.1/bin/node --test \
  tests/workbench_adapters.cjs tests/workbench_logical_batches.cjs
# 35 passed

python3 tests/workbench_shared_browser.py
# PASS: 三Benchmark往返隔离、五宽度、备注/标注/比较/训练控制，写入均mock

python3 tests/workbench_presentation_browser.py
# PASS: 共享设备、服务、分组结果、五宽度
```

HTML三段非空内联JS分别 `node --check` 通过；相关代码 `git diff --check` 通过。真实Firefox在8765执行，1440×1014、1920×1114 CSS视口，执行完整页截图；浏览器error/unhandledrejection为0。交互断言通过不表示上表原型布局/语义全部通过。

## 截图与给云端的补丁

- [1440完整Task40默认任务执行](01-1440-task40-default-full.png)
- [1920完整Task0默认任务执行](02-1920-task0-default-full.png)
- [1440历史缺采集空态](03-1440-historical-uncollected-full.png)
- [1440阶段动作质量](04-1440-stage-action-quality-full.png)
- [1920速度曲线与波动热图](05-1920-stage-velocity-peak-full.png)
- [1920真实历史热图与稀疏偏移](06-1920-stage-visual-legacy-full.png)
- [1920网络未绑定空态](07-1920-stage-network-full.png)
- [1440开门阶段错误展示袋子抬升/抓持反例](08-1440-nongrasp-default.png)
- [浏览器断言、布局坐标、真实数据身份](browser-acceptance.json)；[位置/空间/非抓取补测](browser-supplement.json)
- [本地保留修复相对abb53b4的精确补丁](local-identity-fix.patch)：`workbench/artifacts/episode_diagnostics.py:297` 校验success bool及instance/rollout非负int，`:303` 校验workbench.action_steps与steps一致；`tests/test_workbench_episode_diagnostics.py:186` 保留回归。云端已包含跨类型结果身份对比与截断日志终态步验证，本地补丁不重复替换这些逻辑。

补丁和报告保存在本机，没有因Git只读而上传成功。云端Agent可基于abb53b4审阅并应用此补丁；以上3项FAIL的定位与截图供其按原型修正，不能把本报告误读为全项通过。
