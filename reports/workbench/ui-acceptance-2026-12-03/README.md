# 8765 工作台 UI 验收：2026-12-03

按 [验收任务书](../../../docs/workbench/2026-12-03-ui-acceptance.md) 执行。结论：现有交互缺口已修复；规定命令 8 项通过、1 项环境阻塞，尚不能标记全部验收通过。真实 8765 只读检查及 Firefox 五页五尺寸截图检查通过。训练详情读取较慢，见下文未解决项。

## 代码与运行边界

- 初始 main 为 `462853b`；获取 GitHub `origin/main` 的 `afd8842`，包含要求的 `d23fb9e`。
- 为保留同步前已有的 `result_viewer.html` 视频反馈修改，先保存为 `2444534`；普通合并后的执行基线为 main `92501c4`。本报告及修复随同一个 main 交付提交保存，最终 SHA 见交付回复及本文件 Git 历史。
- 验收修复与证据提交为 **`88e0b77`**。发布前再次 fetch，远端已推进到 `8599591`；普通合并为 **`bc7ae01`** 并已推送。新增远端内容没有修改本次已验收的 UI 或验收脚本，合并后确认这些文件差异为空；本条发布记录随后补充提交。
- 全程使用现有 main，没有新分支、worktree、reset、stash 或强推。Git 写操作及同步使用 `workbench-ui-autosync.lock` 的 flock 独占锁。
- 保留其他会话的后端、Benchmark、适配器测试及 `reports/training/` 改动，不纳入本次提交。没有创建科研编号、训练、推理或评估作业。
- 顺序为：隔离 HTTP fixture 回归 → 8765 GET-only 代理截图与性能采样。代理在本地拒绝 POST/PUT/PATCH/DELETE；真实验收的写请求记录均为空。

## 修复与回归

| 文件 | 修复 |
| --- | --- |
| `workbench/ui/result_viewer.html` | compact 模式复用原历史树；完成后的选中详情保留；主动选择后更新真实记录深链接；状态读取失败禁用已有生命周期按钮；390px 底部按钮不再横向溢出；资源 iframe 重载断开旧 ResizeObserver。 |
| `workbench/ui/registry_view.html` | 同路径跨设备不自动猜选；歧义在重绘后保持；明确选择设备后，URL、父页面及刷新恢复精确资源。 |
| `workbench/ui/training/dashboard.js` | 研究方案新训练等待现有表单打开；模拟提交成功后，通过已有 research-graph 接口保存并回读精确训练归属；409 冲突重读后重试一次，保留其他内容；失败明确提示已提交及手动归属。 |
| `workbench/ui/unified_workbench.js` | LIBERO 评估展示按既有适配器要求传入 `{job: ...}`。 |

未新增后端契约、页面、框架或业务功能，未改变缓存和轮询间隔。研究方案归属验证仅使用隔离模拟回执，不在真实环境提交训练。

规定测试按已合并 main 的现有界面更新选择器：compact 拓扑、扁平目录、折叠指标与日志、备注保存按钮、明确刷新详情。`96b4649` 已移走结果页内联归属编辑；测试检查其隐藏，再对保留的旧函数检查数据契约，没有恢复旧界面。各测试仍检查真实状态、请求及保存结果。

## 规定测试

执行环境：本机 Firefox headless、Node v22.23.1；各浏览器测试串行运行，避免 Marionette 2828 端口冲突。

```sh
PATH=/home/1024201092WYH/.nvm/versions/node/v22.23.1/bin:$PATH \
PYTHONPATH=.:evaluation/scripts:train python3 -u tests/ui_acceptance_runner.py
```

| 实际子命令 | 结果 | 秒 |
| --- | --- | ---: |
| `python3 tests/experiment_management_browser.py` | 通过 | 8.58 |
| `python3 tests/workbench_shared_browser.py` | 通过 | 6.98 |
| `python3 tests/workbench_presentation_browser.py` | 通过 | 5.82 |
| `python3 tests/inference_evaluation_browser.py http://127.0.0.1:36195` | 隔离 fixture，通过 | 4.47 |
| `python3 tests/inference_source_sync_browser.py` | 通过 | 5.02 |
| `python3 tests/evaluation_startup_feedback_browser.py` | 通过 | 6.43 |
| `python3 tests/n17_training_browser.py` | 通过 | 6.33 |
| `node tests/workbench_layout_browser.cjs` | 环境阻塞，退出 1：缺少 `playwright` 模块 | 0.03 |
| `node tests/unified_workbench_browser.cjs` | 通过 | 8.93 |

合计 8 通过、0 业务断言失败、1 环境阻塞、0 静默跳过；总运行器因阻塞项返回 1。没有为绕过环境问题下载依赖或修改该 Chromium 测试。完整命令、退出码和日志在 [tests/results.json](tests/results.json) 与同目录日志。

新增 `tests/ui_acceptance_browser.py` 复用现有 Firefox/HTTP fixture，12 项专项交互检查通过，写请求未触达真实服务：

1. compact 历史可达，当前记录仍只在现有拓扑呈现。
2. N1.7 checkpoint 路径、SHA256、Task40、A100 精确交接。
3. 设备窗口训练、评估、服务链接分别定位原记录。
4. 服务设备、PID、端口、start_ticks 一致。
5. 运行转完成后不丢选中详情。
6. 刷新后恢复精确 annotation_key 回合。
7. B1K-2025 保存权重兼容交接。
8. 资源同路径歧义重绘后保留，明确选择设备后刷新恢复。
9. iframe 三次重载始终只保留一个活动 ResizeObserver。
10. 断网保留未知状态、禁用生命周期操作。
11. 实际 fixture HTTP 404 保留未知状态并禁用操作。
12. 模拟 TimeoutError 保留未知状态并禁用操作。

研究方案归属、409 冲突、并发图谱内容保留及仅一次模拟 start，由 `n17_training_browser.py` 验证。原测试另覆盖快速切页/Benchmark、独立草稿、模拟启动回执、防重复提交及备注刷新。

## 截图与视觉

隔离和真实服务均覆盖实验、训练、推理评估、结果、资源五页 × 1440/1280/1024/768/390 CSS 像素，全部 document 横向溢出检查通过。用同源 iframe 提供精确 CSS 视口，避免 Firefox 外窗最小宽度影响 390px 测量。A2 冷蓝灰、浅蓝选中及小节点保留；没有重新引入深蓝大按钮、下划线导航或大面积绿色。

归档共 56 张：fixture 25 张页面图、2 张交接/设备选择图、2 张按钮区域图；真实服务 25 张页面图、2 张按钮区域图。训练页最终截图等待曲线与详情完成加载；早期加载占位图不作为最终页面图。两个证据 JSON 分别保留首次全量检查及补拍记录。

| 关键证据 | 截图 |
| --- | --- |
| 精确 checkpoint 交接 | [checkpoint-handoff.png](fixture/checkpoint-handoff.png) |
| 同路径明确选择资源设备 | [resource-device-choice.png](fixture/resource-device-choice.png) |
| 真实实验图谱 | [1440px](live/experiment-1440.png) |
| 真实训练详情与曲线 | [1440px](live/training-1440.png)、[390px](live/training-390.png) |
| 真实推理/评估标题与底部按钮 | [1440px](live/launch-1440-footer.png)、[390px](live/launch-390-footer.png) |
| 真实窄屏结果及资源 | [结果390px](live/results-390.png)、[资源390px](live/registry-390.png) |

全量截图和检查明细：[fixture/evidence.json](fixture/evidence.json)、[live/initial-evidence.json](live/initial-evidence.json)、[live/loaded-evidence.json](live/loaded-evidence.json)。两套截图均无写请求、无横向溢出错误。

## 性能实测

`tests/ui_acceptance_performance.py` 用 Firefox Performance Navigation/Resource/Paint Timing 和 GET 代理请求日志采样，1440px、真实 8765，冷/热各 3 次。冷缓存清 Firefox HTTP cache；热缓存紧接重载，不清服务端缓存。首屏耗时是导航到数据就绪加两帧；训练必须等待详情完成，其他页等待各自列表/拓扑数据。FCP 单独列出。切换为用户主动选择另一记录到绘制完成；训练额外等待详情加载占位消失。单位均为 ms，中位数；请求列为真实发起的 GET 数，包含背景轮询及 iframe，不是仅统计完成的顶层 ResourceTiming。

| 页面 | FCP 冷 / 热 | 数据就绪 冷 / 热 | 加载 GET 冷 / 热 | 切换记录 冷 / 热 | 切换 GET 冷 / 热 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 实验 | 78 / 77 | 942.24 / 984.43 | 17 / 16 | 62 / 52 | 1 / 1 |
| 训练 | 109 / 119 | 6613.23 / 6176.99 | 23 / 22 | 13266 / 12681 | 8 / 8 |
| 推理评估 | 113 / 122 | 1319.93 / 1306.06 | 23 / 22 | 637 / 594 | 8 / 8 |
| 结果 | 104 / 94 | 647.04 / 659.66 | 29 / 38 | 71 / 70 | 5 / 10 |
| 资源 | 155 / 97 | 371.20 / 370.33 | 27 / 26 | 24 / 24 | 1 / 1 |

真实结果页已有 MP4：冷首帧 140 ms、热首帧 134 ms，冷 GET 中位数 2、热 GET 0；每组均 3 次成功解码。其余四页没有视频播放器，视频首帧不适用。首帧计时从选择录像前开始，到 `loadeddata` 的可解码帧，原始 URL 与每次值在 trace。选择和播放器初始化可能各触发媒体 GET，不能将请求数解释为唯一文件数。播放中执行现有刷新，6/6 次保持同一媒体 URL 且未暂停。推理评估配置刷新 6/6 次保留未提交草稿。隔离测试另验证备注刷新不丢失。

训练初测出现测试脚本 10 秒等待耗尽，以及只等到回调而未等到最终绘制的低估；这些样本保留作诊断，不作为最终训练切换值。修正计时器等待真实详情后补测。训练多阶段详情需要读取约 13–21 MB 的既有完整响应，trace 显示秒级网络/服务读取时间。没有据此随意改缓存、刷新间隔、后端接口或训练数据。

原始证据：[performance/trace.json](performance/trace.json)、[performance/medians.json](performance/medians.json)。汇总表中的训练值以最终 [training-ready-trace.json](performance/training-ready-trace.json) / [training-ready-medians.json](performance/training-ready-medians.json) 为准，替代主 trace 中较早的训练计时；其余四页取主 trace。早期诊断 trace 在 `performance/diagnostic/`。结果详细日志仅在展开后读取/渲染，目录仍按现有适配器按需读取；没有增加隐藏页面的批量详细日志请求。

## 真实作业及部署核对

快照：[live-before.json](live-before.json)、[live-after.json](live-after.json)，性能采样收尾后再核对 [live-final.json](live-final.json)。8765 为 user service `memory-vla-web-8765.service`，PID **3592723**，启动时间 **2026-12-03 00:38:56 CST**，检查前后相同，没有重启。

| 既有作业/服务 | 前后证据 |
| --- | --- |
| A100 train006 | PID 2542217 不变，运行中，step 11069 → 11321 |
| A100 train009__append001 | PID 2035639 不变，运行中，step 33278 → 33483 |
| A100 推理8033 | PID 2661336、start_ticks 1456740593、ready 不变 |
| A100 推理8034 | PID 2620795、start_ticks 1456599402、ready 不变 |
| 本机评估 f16ea76cebe4 | PID 3541398 的既有评估自然完成；01:42:51 `complete`、returncode 0、10 个 native_episode_keys，未执行停止请求 |

评估完成凭证是已有产物的只读副本 [existing-evaluation-completion.json](existing-evaluation-completion.json)，不作为本次科研成绩或新评估记录。

真实服务 `/`、`/training.js`、`/unified_workbench.js`、`/registry` 返回内容的 SHA256 与本次磁盘文件逐一相同，均在快照中记录。前端已实际同步。Python 后端进程没有重新加载，其他会话未提交的后端修改不在本次部署范围。

## 未解决项

1. `workbench_layout_browser.cjs` 缺少 Playwright，未完成该原始 Chromium 命令；已补充真实 Firefox 五尺寸检查，但不将其冒充 Chromium 通过。
2. 真实训练详情首开和多阶段切换较慢，完整响应约 13–21 MB；保留实测与 trace。本次未修改后端协议或重启服务，未将此项标记为性能通过。
3. 真实写路径按任务约束未执行；启动、归属保存、暂停/删除等只在隔离 fixture 验证。既有 favicon GET 404 记录在 trace，页面数据接口未因此失败。

复现入口为 `tests/ui_acceptance_runner.py`、`tests/ui_acceptance_browser.py`、`tests/ui_acceptance_performance.py`、`tests/ui_acceptance_live_snapshot.py`。浏览器命令须串行；真实模式始终经本地 GET-only 代理。
