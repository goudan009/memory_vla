# results-diagnostics-v2-deploy-20261208

类别：工程；主题：结果诊断精确补丁部署；方案：执行指定安装器并只读验收真实历史回合。

指定提交：`86f1eb108cb129b3b80f1dfd689a697e66646da2`。
安装器 SHA256：`71fa1141f130479606409f05fb6e40c9a724dae2780d4a8ab2daad6f9abed85d`。

`git fetch origin main` 已在现有 Git flock 中尝试，被只读 `.git/FETCH_HEAD` 拒绝；未 merge/reset/stash。指定提交已存在本地，提取的脚本与 `git show` 输出逐字节一致。实时远端 main 查询为 `93a94f277bca854789630e8968ef3a44a81d408f`（查询时快照）；本地 HEAD 保持 `3b69beb6d853c3fa5dc4d2327db6da033224d503`。

安装器用当前 viewer/backend SHA dry-run 通过，再原样 `--apply`；无锚点不匹配，未修改安装器，未在安装器变换之外改写业务代码。

| 文件 | 安装前 SHA256 | 安装后 SHA256 |
| --- | --- | --- |
| workbench/ui/result_viewer.html | 14004cc5d3ae4b6ea5d148e2024084bb6acb56b2262566ffb4d94c3348efa915 | 651ab60a278b3886dd5da15daf05f45f13f41ade6edf02cb0dd4510870d8a170 |
| workbench/artifacts/episode_diagnostics.py | b5385e433068db45f34902dbabc70d650637f70d0ff0796a2dc70428a634b0df | 5601f8bd40cd6bfb28b5e138c2c6959f7532d3770f520bb17eb50280c34a27d3 |
| workbench/artifacts/recorded_spatial.py | 新文件 | 881c2f823976a9a464d23de0c7514bf9c33ddcd7d6e07237911f61547dccffe0 |

## 执行与本地改动保留

实际安装器路径：`/nvme3/projects/memory_vla/scripts/install_results_diagnostics_v2.py`；Git blob 为 `2224b982a4a7c178234cd7181b47a0f8d5ce1d70`。安装时命令如下，先不带 `--apply` dry-run，通过后带 `--apply` 执行：

```sh
PATH=/home/1024201092WYH/.nvm/versions/node/v22.23.1/bin:$PATH python3 scripts/install_results_diagnostics_v2.py \
  --expect-viewer-sha 14004cc5d3ae4b6ea5d148e2024084bb6acb56b2262566ffb4d94c3348efa915 \
  --expect-backend-sha b5385e433068db45f34902dbabc70d650637f70d0ff0796a2dc70428a634b0df \
  --apply
```

只提取指定新文件，保留原有脏工作区，未 merge/reset/stash/add/commit/push。对两个原有文件反向移除安装器精确变换后，SHA 均还原为上表安装前值；重建证据为 [viewer-before.html](viewer-before.html)、[backend-before.py](backend-before.py)。新增空间模块与安装器内置内容逐字节一致，未覆盖其他 Agent 产物。

## 部署与作业保护

2026-12-08 20:38 左右，仅重载 `memory-vla-web-8765.service` 一次，HTTP API 主进程由 `3871927` 变为 `4033178`；`KillMode=process`，服务保持 `active/running`。未启动 GPU、未调用训练/推理/评估启停接口。

A100 活跃训练 `b1k2026__v0__v02__train001` 的 PID 保持 `4139830`，进程起始 tick `1506648857`、命令 SHA256 `fa11c79ab362acef9833f1e4319b6ee7b8065e281fbcb899f90982e1a00387ae` 在 API 重载前后完全一致。训练沿用冻结源码目录 `deployments/b1k2026_snapshots/c77517465c9831a699ee803ce34036a21304444803af59df7686e0fbfe027fc0/`，进度由首次核对的 1461 步继续至最终快照超过 1568 步。

前后记录数量为：训练 17、评估 102、A100 推理 67、本机推理 2，无新增记录，身份及状态未变。已完成评估 `28fe772f8f9d` 的历史 PID 字段从 `3880706` 变为 `0`，状态始终为 `complete`；如实保留此差异，不声称全部 PID 元数据完全相同。重载前没有活跃评估或推理，训练 PID 未变。

证据：[重载前快照](before-reload.json)、[最终快照及 SHA](after-reload.json)、[训练进程前](training-process-before.json)、[训练进程后](training-process-after.json)、[重载后训练详情](training-after.json)。

## 真实 API 与数值验收

两份真实回合经 `http://127.0.0.1:8765/api/episode-diagnostics` 返回 HTTP 200，线上 JSON 与本地补丁计算结果完整一致。检查了 checkpoint/trace SHA、实例与回合身份，并从原始 trace 独立重算距离、最近步、终态距离、袋子/底盘位移及实测速度，与 API 对齐。

| 样本 | 实际位置 / 回合 | 原始记录 | 右末端最近距离 / 步 | 右臂 J1 实测速度峰值 |
| --- | --- | --- | --- | --- |
| Train008 · 12k · 实例 8190 | `Output/B1k2026/v0/v00/train008/step012000/eval/task040/eval006`；`env01-ep8190-f1267-f1642-r001-a01` | 751 点 / 750 步 | 0.9998212613 m / 0 | 1.876004090 °/s |
| 含真实 grasp_kinematics 的实例 8187 | `Output/B1k2026/v0/v01/train001/step020000/eval/task040/eval017`；`ep8187-f1808-f2229-r001-a01` | 843 点 / 842 步 | 0.2245565249 m / 482 | 10.119698774 °/s |

第二回合右末端终态距离为 `0.3312718026 m`。空间距离含义是“实测末端到袋子原点”，页面明确注明不是成功示教抓取位姿误差。每回合显示 600 个采样点，保留原始记录总数说明。

Train008 checkpoint SHA256：`9ee7c3409820916d3594422fd1b97ab8fd3e3559e40c60bc1a5e8fdabf744e3c`；trace SHA256：`eacb74641ac104d43f70776c6f579fab14aa5f2f0b8ed37a19c1ec8c705d1287`。

含 grasp_kinematics 回合 checkpoint SHA256：`925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da`；trace SHA256：`892290447e926c2ec388cae264e20e213cf4eb7926243917eaaa2fc0832d5c71`。

证据：[数值核对](real-numeric-checks.json)、[线上 API 核对](live-api-checks.json)、[Train008 线上完整 JSON](dc1ec465e57c-live-api.json)、[grasp_kinematics 回合线上完整 JSON](28fe772f8f9d-live-api.json)。

## 自动检查与真实浏览器

安装器空间自测、内联 JavaScript Node 语法检查、Python AST 检查及两个修改文件的 `git diff --check` 通过。执行：

```sh
PYTHONPATH=.:scripts:train python3 -m pytest -q \
  tests/test_workbench_episode_diagnostics.py \
  tests/test_workbench_diagnostic_presentation.py \
  tests/test_b1k2026_spatial_diagnostics.py
```

结果：**14 passed in 1.95s**。

真实 Firefox 连接线上 8765，逐个选择上述两个真实回合，验证 L1 的距离、底盘坐标 XYZ、袋子/底盘位移共六条空间曲线；切换左右末端与动作质量，验证关节速度（°/s）、两根手指速度（mm/s）、数值与单位。位置曲线仍使用固定物理纵轴，速度曲线使用回合局部范围。无浏览器脚本错误，验收器记录的写请求为零。

Train008 缺失 L2 原生注意力与 L3 网络内部证据时显示明确原因，不以其他模型热图或控制日志替代；已实际点击核对并截图。窗口实际宽度 **500、1440、1920 px** 未出现横向溢出。尝试设置 390 px 时 Firefox 最小窗口实际返回 500 px，因此不宣称完成 390 px 验收。

浏览器证据：[live-browser.json](live-browser.json)。截图：

- [Train008 · L1 空间曲线](dc1ec465e57c-L1-spatial-right.png)
- [Train008 · 动作质量速度曲线](dc1ec465e57c-action-quality-velocity.png)
- [Train008 · L2 缺失说明](dc1ec465e57c-L2-missing.png)
- [Train008 · L3 缺失说明](dc1ec465e57c-L3-missing.png)
- [真实 grasp_kinematics · L1 空间曲线](28fe772f8f9d-L1-spatial-right.png)
- [真实 grasp_kinematics · 动作质量速度曲线](28fe772f8f9d-action-quality-velocity.png)

本次指定补丁执行、API 部署与上述范围内的真实数据/浏览器验收完成。Git fetch 受只读权限限制未完成，不代表云端提交已合入本地 HEAD；录像与目标 mask 留给云端另行审查。
