# Workbench per-episode diagnostics integration — 2026-12-07

类别：工程。主题：工作台诊断结果集成与兼容验收。方案：增量读取云端四个指定提交，在真实注册回合上只读验收 API/产物绑定，并回归现有结果页。

## 代码接入

- `workbench/artifacts/episode_diagnostics.py` 与云端 `79e3a75` 字节一致；`tests/test_workbench_episode_diagnostics.py` 与 `d2b9eb6` 字节一致。
- `workbench/api/server.py` 保留 `ce2211c` 的两个只读 GET 路由（约第 1404 行）。同文件仍有本地 V0.1 路由/恢复等既有扩展；没有用云端整文件覆盖。
- `workbench/ui/result_viewer.html` 保留 `4fb0a2c` 的折叠区、按需读取、图表和关键帧代码，并保留本地逻辑批次的来源 job/unit 身份以及缓存版本扩展。逻辑批次不作为诊断产物身份。
- 为适配现有视频索引将回合扩展为带展示字段的对象，仅调整 `tests/test_groot_live_videos.py` 的一个断言：现在验证视频仍指向同一回合对象且原始字段完整保留。
- 未执行 Git 写操作；当前工作区原有修改均保留。

## 真实记录/API 核验

从 8765 的只读注册作业快照，按三个真实逻辑清单逐个解析 source job；对每个 job 同时核对清单中的 output、checkpoint SHA、注册记录和磁盘 `job.json`。再以稳定 `native:<unit_id>` 读取该 unit 的 progress trace，并核对 unit、attempt、attempt_index、seed、steps、checkpoint SHA 与 trace SHA。结果：

| 记录清单 | source job 数 | 有效 unit | trace 可读且身份相符 | 已发布图片帧 |
| --- | ---: | ---: | ---: | ---: |
| `v01/workflow/train001-20k-tenstate-v095.json` | 6 | 10/10 | 10/10 | 0 |
| `v00/workflow/train021-20k-tenstate-v100.json` | 6 | 10/10 | 10/10 | 0 |
| `v01/workflow/train001-20k-lambda0-three-of-tenstate-v102.json` | 7 | 10/10 | 10/10 | 0 |

未使用逻辑批次 ID 或界面序号定位文件。三组的动作与实际 step 记录均对齐；最大 bag 抬升约 `4.17e-7 m`，`held` 事件均未出现。真实日志没有已验证的控制频率证据，所以 `control_hz=null`；夹爪参考 frame/距离、接触对、关节名及 limits、加速度/jerk、pre-TE decoded chunk/decision ID、成功训练示教 reference 均未记录，保持 null，不能由 held 状态推断物理接触。

用原生 `Handler.do_GET` 启动临时隔离 HTTP 服务，并注入来自只读作业快照的真实注册 job，访问真实 v0.0 unit，返回 HTTP 200、`available=true`、926 个控制步、真实 trace SHA `685386394e7779d96f4b453a3f7124e99af8e54f65e2862789eb259b1c18b4ef`。该临时服务只用于本地源码验收。

真实十态历史记录中没有与控制 tick、checkpoint 和回合 trace 一致的 `diagnostics/<unit>/manifest.json` + PNG。没有将独立观测或其他条件的图片绑到正式回合，也没有改写日志/成绩。故“V0.1 有真实关键帧”的图像分支暂不能用真实回合验收；临时界面 fixture 不视为真实产物。

## 浏览器、视频与测试

- 新诊断模块及历史回归：`PYTHONPATH=.:scripts:train python3 -m pytest -q tests/test_workbench_episode_diagnostics.py tests/test_groot_episode_results.py tests/test_groot_live_videos.py tests/test_workbench_annotations.py tests/test_b1k2026_stage_annotations.py tests/test_workbench_stage_metrics.py tests/test_b1k2026_stage_metrics.py tests/test_workbench_shared_controls.py` → **48 passed, 2 skipped**。
- `python3 -m compileall -q workbench/api/server.py workbench/artifacts/episode_diagnostics.py` 和 `git diff --check` 通过。
- Firefox 隔离回归 `tests/workbench_shared_browser.py`、`tests/evaluation_video_refresh_browser.py` 通过：共用结果/备注/标注、三 benchmark 范围切换、响应式视口和录像播放路径；写请求均被 mock。已有隔离诊断界面验证覆盖折叠惰性 fetch、切换回合/重试和逻辑组来源映射；其中图片是 fixture，不是历史图片。
- 另用 Firefox 打开真实 `http://127.0.0.1:8765/?page=results&benchmark=b1k2026` 并刷新：诊断区存在且默认关闭，刷新前后 `episode-diagnostics` 网络请求均为 **0**。
- 对真实 V0.1 录像 `Output/B1k2026/v0/v01/train001/step020000/eval/task040/eval014` 发 `Range: bytes=0-15`，8765 返回 **HTTP 206**、`Content-Range: bytes 0-15/4841289`。

## 发布状态与缺口

本机 8765 `/api/services` 健康；训练/推理/仿真列表没有活动态作业（只有既存暂停/终态记录）。但现网 `GET /api/episode-diagnostics?...` 返回 **404**：服务进程尚未载入新增路由。没有重载 8765，因为 `server.py` 含本地既有 V0.1 与恢复扩展；整体重载会同时发布本次之外的改动。当前源码和 UI 代码仅在本地工作区，未 Git 提交或现网发布。

下一步若要上线，需先对 `server.py` 的本地扩展做单独发布审阅，再按工作台常规发布流程安全重载并复测：现网真实 unit API、无数据回合、逻辑组来源、图片 hash 校验及切换/重试。真实 V0.1 manifest/PNG 尚未产生；它缺失前不宣称“真实有图回合”完成。
