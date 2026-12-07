# L1–L4 结果分析部署验收（2026-12-07）

类别：工程；主题：工作台结果分析；方案：部署云端确认版本并用真实 8765 页面验收。

## 部署与 Git

- 云端来源：669fe767、ed76cd9d、dd463620；普通合并后的代码提交为 `2cbe429`，已包含完整云端提交祖先。
- 本地修复提交：`65649fe`。保留已验证的配置页研究归属编辑器打开/刷新修复及浏览器回归；无 UI 重设计。
- Git 操作使用 `.git/workbench-ui-autosync.lock` 串行执行。合并仅出现备注区空白行冲突，已移除空白并完成普通合并；未 reset、stash、创建分支或强推。
- 8765 HTTP 返回当前磁盘 HTML，SHA256：`f830bc65f994563ddc459aa14b0e0cd96e75b90b88927b357e554c563601b9b2`。
- 仅重启 `memory-vla-web-8765.service` HTTP 主进程，PID 从 2155542 更新为 2517448，`KillMode=process`，无停止作业钩子；未操作训练、推理、仿真进程或冻结源码。
- 更新前后工作台 190 条作业 ID 与状态完全一致：历史训练 10、原生训练 16、A100 推理 63、本地推理 2、原生评估 99。远端 GPU0/1 均仍为 70579 MB、100% 利用率，不能把工作台列表无活动记录解释为设备空闲。
- HTTP 服务已加载新模块，诊断 API 200，返回实测关节位置/速度和执行动作及各自控制步。

## 测试

共 49 个单元/API/适配器测试通过：

- `PYTHONPATH=.:scripts:train:evaluation/scripts python3 -m pytest -q tests/test_workbench_episode_diagnostics.py tests/test_workbench_diagnostic_presentation.py tests/test_episode_heatmap_publication_v112.py`：14 passed。
- `node --test tests/workbench_adapters.cjs tests/workbench_logical_batches.cjs`：35 passed。
- HTML 中 3 段有内容的内联 JS 通过 `node --check`，另含空的外部脚本标签；API 与回归测试文件通过 Python AST 语法检查。
- `tests/workbench_presentation_browser.py`：PASS，设备组件、结果分组、配置归属及五种视口宽度。
- `tests/workbench_shared_browser.py`：PASS，回合备注/人工标注保存、统计入口、原生与历史视图、三个 Benchmark 隔离、五种视口宽度；写请求均在独立测试服务器拦截，未改真实记录。

## 真实浏览器验收

实际访问 `http://127.0.0.1:8765/?benchmark=b1k2026&page=results`，Firefox 原生渲染，未替换 HTTP 响应。外窗宽 1440/1920；可见区域高分别为 1014/1114。结构、身份与联动证据见 `browser-acceptance.json`。

- 左树有 48 个评估记录叶子，无回合子节点；右侧回合条只有 1 个、10 个唯一按钮，默认打开首回合。全页重复 DOM ID 为 0。
- 阶段评估左右双栏无横向溢出；左侧录像、统一时间轴、事件、备注依次同宽单列；回合明细表默认折叠，展开为 10 行。
- 四个 Tab 正常；L1 四个子视图正常，执行动作/关节位置/速度各渲染真实 SVG 曲线，28 个实测关节记录索引。空间定位及闭环纠错缺少几何绑定时明确空态；物理交互显示实际物体抬升及抓持记录。
- 时间轴 Step37 → 录像 1.2333s；录像 15.9s → Step477；点击开始事件 → Step0。跨四 Tab 保持 Step37。页面明确说明录像按进度近似联动、非逐帧标定。
- L2 真实历史图可解码，1210×1320，含三相机原图及热图。当前 Step37 显示最近采集 Step0、偏移 -37 步/-1.23s，未伪称当前视频帧。
- 连续快速切换 9 次后，最终阶段单元7正确关联源回合8191、实际 run7900866c3b9f，未串用之前请求。
- 未采集回合切换后图像数为0、显示“视觉关注未采集”，没有残留上一回合热图。
- 完整任务连续切换回合2/6/3/10/1/9，对同实例重复回合逐一核对录像路径与实际记录一致；旧录像672×448，Range请求返回206及1024字节。
- 真实备注/标注控件可打开，读取现有内容；空标注未选满时保存禁用符合预期。真实数据未做保存写入，保存链路由隔离浏览器回归覆盖。
- 统计表显示53个统计行；配置与研究归属可见。监听期间浏览器 error/unhandledrejection 为0。

## 真实数据身份

| 用途 | Run | 回合 |
| --- | --- | --- |
| 实测曲线、历史热图 | `b1k2026/2dddb45f6bd5` | `native:env01-ep8182-f1712-f2189-r001-a01`，source8182，attempt2 |
| 快速切换落点 | `b1k2026/7900866c3b9f` | `native:env01-ep8191-f1332-f1761-r001-a01` |
| 未采集视觉 | `b1k2026/0f40e7c54a44` | `native:ep8185-f1622-f2173-r001-a01` |
| 完整任务与旧录像 | `b1k2026/c24833597ad6` | 实例301/302各5回合，最终回合9/实例302 |

主回合 checkpoint SHA256：`925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da`。
trace SHA256：`89f6f38bd81051f83d77c3988b551ee5a8001ba1e218c513579b4f89a636efed`。
关节状态与动作轴各600个稀疏样本，首状态 tick0、首动作 tick1；保持不同轴，不平移猜测。

## 限制与待验收

- 本次真实主回合 `presentation=[]`：只有已有复合图，不能验收新版独立三相机原图/热图成对组件或 L3 高级矩阵的真实数据渲染。L3 正确显示“网络残差未采集”；真实绑定后再验收。合成数组的产物/API合同测试通过，不等于真实图谱验收通过。
- L4 无通过身份核验的配对产物，正确显示未绑定；没有推断配对。
- 抓取参考位姿/几何未绑定，无法验收空间距离与收敛曲线。未伪造、补零或启动 GPU 评估。
- 页面按钮、曲线、双栏未见文字重叠或连线异常；历史合成 PNG 内部底部小标题较密且局部拥挤，这是原图内容，按本次范围保留，不裁切重绘。
- 完整任务的历史布局仍有留白，未为填空白增加指标或改版。
- 完整更新前后快照 `before-reload.json`、`after-reload.json` 共约37MB，仅本地留存；仓库发布精简的 `reload-comparison.json`、浏览器证据与17张真实截图。

## 截图

- `02-1440-l1-action.png`、`02-1440-l1-position.png`、`02-1440-l1-velocity.png`：真实动作与关节曲线。
- `05-1440-l2-real-detail.png`：视频下时间轴/事件/备注与历史三相机热图。
- `06-1920-l2-real-legacy.png`：1920双栏。
- `07-1920-network.png`、`07-1920-intervention.png`：缺失网络数据与未绑定配对空态。
- `08-1440-uncollected.png`：未采集回合无旧图残留。
- `09-1440-expanded-table.png` 至 `14-1440-statistics.png`：旧表、配置、完整任务、备注、标注、统计回归。
