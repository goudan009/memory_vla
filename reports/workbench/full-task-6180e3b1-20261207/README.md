# 完整任务条件时序部署验收 · 2026-12-07

类别：工程；主题：结果分析；方案：部署云端完整任务条件时序，核对实际身份与历史日志，保留阶段诊断。

## 交付状态

HTTP 部署与可用真实数据验收完成；Git 分支同步、提交与推送受当前会话 `.git` 只读权限阻塞。不能把工作文件更新称为 main 已同步。

- 远端 main 经 `git ls-remote` 核对为 `6180e3b105acfb1b76ab831d9c361c5d4cae1291`，包含 `82a548dd`、`6821541b`、`6180e3b1`。
- 本地 HEAD 仍为 `3b69beb6d853c3fa5dc4d2327db6da033224d503`。在共用 flock 内尝试 fetch，报 `不能打开 .git/FETCH_HEAD: 只读文件系统`；未绕过保护、重置、stash 或新建分支。
- 三个目标文件更新前均与本地 HEAD 相同；在同一共用锁内应用已存在对象库中的三个云端文件。UI 与云端完全相同，API/测试仅增加下述最小身份修复。其他会话修改与实验记录保留。
- 8765 已返回新 UI，SHA256 `8401db98376a8fa8faf4dcbbb97d6067cd6c7e7433903846d49526e14d95aa06`；实际 API 已返回 `scope=full_task`、完整 native key、条件与原生日志摘要。
- 当前 API 文件 SHA256 为 `b945b13afd87795d94f05feb4593c7406edb15e2472775e44f3f4f9bed5812d0`。来源提交、实际文件摘要和测试计数见 `deployment.json`；可审阅最小修复见 `local-identity-fix.patch`。

## 最小运行校验修复

新失败用例先复现 Python 把 `False` 与 `0` 比较为相等的问题。随后仅修改完整任务读取校验：

1. instance/rollout/steps/success 的原生 JSON 与注册行同时比较类型和值；success 必须是真 bool，instance/rollout 必须为非负整数。
2. 原生 `workbench.action_steps` 存在时必须为整数且等于终态 `steps`；历史未采集字段保留缺失，不补零。
3. 条件日志末条控制步必须到达终态 steps，且条件终态一致，才发布事件；不能只因较早的谓词值相同就认证截断日志。

没有放宽 env/key/rollout/条件身份，未把条件顺序当阶段，未改 UI 设计、官方 success/Q 或原始实验记录。

## 数据覆盖与身份

对现有 22 次完整任务、187 回合逐一读取原生 JSON、同环境 progress 文件，并实际请求 8765 诊断 API，全部187次返回200，无身份不一致。

| 真实覆盖 | Task0 | Task40 | 合计 |
| --- | ---: | ---: | ---: |
| 评估记录 | 3 | 19 | 22 |
| 原生回合 | 13 | 174 | 187 |
| 有条件且日志可核对 | 13 | 144 | 157 |
| 有日志但没有条件状态 | 0 | 10 | 10 |
| 没有采集条件/日志 | 0 | 20 | 20 |

- 187回合的 success 均为真实 bool；instance、rollout、steps 与注册指标严格一致。结果路径使用完整 `native:envNN/json/...json`，未按显示回合号或单独实例号猜测环境。
- 167回合保存 `workbench.action_steps`，均等于原生 steps；20回合字段未记录，不能记为数值不匹配。
- 167份存在的日志控制步均严格递增、末步等于原生 steps，无重复或倒序日志。每份 progress 路径均对应本回合真实 instance/rollout，读取范围锁定其 JSON 所在 env。
- 10回合的日志有 `[1,4857]` 等正常首尾记录，但每条 `task_conditions=[]`，原生终态也没有条件。这是旧采集没有状态，不能绘制为全程未满足；API不发布事件，页面明确缺数据。
- 最早20回合完全没有 progress 引用、条件或 action_steps，页面显示未采集，不补零。
- 更新前读取与更新后HTTP验收的187份结果JSON及已存在progress日志SHA256完全一致。
- 未发现注册的 Task34 完整任务结果或 `Output/B1k2026/**/task034/eval*/evaluation.json`，故未测试Task34、未补跑。
- 实际缺环境、未知rollout、未知env和跨Task的4个错误key请求均返回400，见 `http-identity-rejections.json`。

## 真实页面

Firefox 直接访问 `http://127.0.0.1:8765/?benchmark=b1k2026&page=results`；1440/1920桌面宽度，未拦截真实HTTP数据；共14项记录、7张实际截图，见 `browser-acceptance.json`。

- Task40：`b1k2026/c24833597ad6`，`native:env01/json/make_microwave_popcorn_301_0.json`，instance301、rollout0、steps4857、success=false。UI与API显示真实两个BDDL条件 `cooked__popcorn1 is real`、`popcorn__bag1 is contains cooked__popcorn1`，不是旧8项工程检查或语义阶段。日志初始Step1、终态Step4857，无条件满足。
- Task0：`b1k2026/6c6e74ee73ef`，`native:env01/json/turning_on_radio_301_0.json`，instance301、rollout0、steps3225、success=false。显示唯一原生条件 `radio_receiver1 is toggled_on`。第二回合正确切到env02/instance302/rollout0及其独立录像。
- L1默认“任务条件”，明确注明“不是语义阶段或综合评分”。左树到评估集，右侧唯一回合条；录像下时间轴/事件/备注单列，左右双栏无横向溢出；截图未见新增文字重叠或异常连线。
- 点击真实Step1条件标记定位控制步；Step1000联动录像约2.0898s，录像中点反向联动Step2429。录像采用按总进度近似映射，非逐帧标定，页面保留明确说明。
- 跨四Tab保持控制步。连续快速切换回合2/6/3/10/1/9，录像路径逐个与目标记录一致，最终诊断为 `native:env02/json/make_microwave_popcorn_302_3.json`，instance302/rollout3，没有串实例。
- 完整任务其余L1子视图明确提示动作/关节未采集、对象/物理/参考位姿未绑定；不填零、不从录像反推。旧缺数据回合与有空日志回合均不显示伪造曲线。
- 阶段回归：逻辑组7900866c3b9f默认仍为原空间定位；真实诊断run `2dddb45f6bd5`、源回合8182，原4个L1子视图不变，执行动作曲线正常，历史1210×1320热图可解码，四Tab继续独立。浏览器 error/unhandledrejection 为0。

## 测试

- 云端原始 `tests/test_workbench_episode_diagnostics.py`：5 passed；增加最小修复回归时先得到1 failed/5 passed，修复后通过。
- `PYTHONPATH=.:scripts:train:evaluation/scripts python3 -m pytest -q tests/test_workbench_episode_diagnostics.py tests/test_workbench_diagnostic_presentation.py tests/test_episode_heatmap_publication_v112.py tests/test_b1k2026_progress.py`：20 passed。包含完整任务新增测试，阶段证据、产物身份及条件失效/累计状态回归；1条第三方Torch弃用警告。
- `node --test tests/workbench_adapters.cjs tests/workbench_logical_batches.cjs`：35 passed。
- 3段内联JS语法、API与测试文件Python AST语法通过；目标文件 `git diff --check` 通过。
- `python3 tests/workbench_shared_browser.py`：PASS，备注/人工标注保存、对比、历史视图、三Benchmark隔离及五视口宽度；全部写请求在独立测试服务器拦截，未写真实实验记录。

## HTTP 更新安全

更新前实查本地无活动训练/仿真/推理执行进程，原生与历史作业均已结束或暂停，自动评估无待提交节点。服务 `KillMode=process`、无ExecStop/ExecStopPost；仅重启HTTP主进程，PID2517448→2583900。启动就绪前一次立即查询短暂Connection refused，等待HTTP200后重新验收成功。

更新前后7个作业列表的ID/PID/启动标识/状态完全一致：原生评估99、全局评估571（包含前者）、原生训练16、历史训练10、原生A100推理63、本地推理2、历史推理104。远端A1000/1仍约70GB、100%利用率，未停止或触及该工作、未更新冻结源码。完整快照见 `before-http-update.json`、`after-http-update.json`。

## 未覆盖与限制

- 现存157个可验证条件回合全部为“从未满足”，没有真实首次满足/失效变化。因此实际页面仅验证真实初始未满足标记；首次满足/失效与倒序日志拒绝仅有单元测试覆盖，不能声称已通过真实变化场景验收。
- Task34无现成可用记录，未验收。
- 完整任务只新增原生条件线索；全任务物理、动作、视觉和网络诊断并未因此实现。缺失保持空态，不代表已验证为0或模型无此行为。
- Git同步/提交尚未完成，原因是当前环境强制将 `.git` 设为只读；本地工作文件与修复补丁已准备好，可审阅后在可写会话按共用锁规则普通合并、测试和提交。

截图：`01-1440-task40-conditions.png`、`02-1440-task40-controls.png`、`03-1920-task0-conditions.png`、`04-1920-task0-controls.png`、`05-1440-historical-uncollected.png`、`06-1440-stage-action-regression.png`、`07-1440-stage-heatmap-regression.png`。
