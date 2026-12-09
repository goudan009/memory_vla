# target-attention-ui-deploy-20261208

状态：DONE。类别：工程；主题：结果分析目标注意力 UI 接入；方案：执行指定安装器，复用 Eval017 已发布的真实数据，完成 HTTP/浏览器验收及 Train008 回归。未启动新 GPU 评估。

## 精确补丁与文件边界

源提交：`93a94f277bca854789630e8968ef3a44a81d408f`。

仅通过 `git show 93a94f277bca854789630e8968ef3a44a81d408f:scripts/install_target_attention_ui.py` 提取新安装器至 `/nvme3/projects/memory_vla/scripts/install_target_attention_ui.py`。本地脚本与 Git 输出逐字节一致；Git blob 为 `f5e4208da3afbc1578147cbb9a53496f9e27641e`，SHA256 为 `e546db77528ee8e176076e047a6f7e437ad3ba0ae0873edf29b75097897f1054`。

本次未 fetch/merge/reset/stash、未提交、未同步整个工作区，本地 HEAD 保持 `3b69beb6d853c3fa5dc4d2327db6da033224d503`。既有未提交修改及其他 Agent 产物保留。

先执行以下命令的无 `--apply` dry-run，输出 `source validation passed`；再带 `--apply` 执行，输出 `applied; live API/browser verification required`。所有锚点匹配，无自行修改源码或安装器。

```sh
PATH=/home/1024201092WYH/.nvm/versions/node/v22.23.1/bin:$PATH python3 scripts/install_target_attention_ui.py \
  --expect-viewer-sha 651ab60a278b3886dd5da15daf05f45f13f41ade6edf02cb0dd4510870d8a170 \
  --expect-backend-sha 5601f8bd40cd6bfb28b5e138c2c6959f7532d3770f520bb17eb50280c34a27d3 \
  --apply
```

| 实际文件（仓库根 `/nvme3/projects/memory_vla/`） | 安装前 SHA256 | 安装后 SHA256 |
| --- | --- | --- |
| `workbench/ui/result_viewer.html` | `651ab60a278b3886dd5da15daf05f45f13f41ade6edf02cb0dd4510870d8a170` | `26db129117d5ce1572b5f9520532bd858f5c03d40488444e6d6c9d0f1e06e7d1` |
| `workbench/artifacts/episode_diagnostics.py` | `5601f8bd40cd6bfb28b5e138c2c6959f7532d3770f520bb17eb50280c34a27d3` | `d7799ff64afbc89dca5de0e23b15005542c83b556a906d17792c7138d7b61fa2` |
| `workbench/artifacts/target_mask_publish.py` | `184548e1cacaa697f993f2a99a44655b8378c270ec458c443fda2a15a79af3be` | 未变；与源提交同文件 SHA 一致 |

两个业务文件的最终字节与安装器对安装前备份执行 `transform()` 的结果完全相等。[安装前 viewer](before-viewer.txt)、[安装前 backend](before-backend.txt) 及 [local-validation.json](local-validation.json) 留存证据。`recorded_spatial.py` 与 `workbench/api/server.py` 未修改，SHA 见 [final-verification.json](final-verification.json)。

## 安全重载与训练保护

2026-12-08 **20:54:30 CST** 仅执行一次 `systemctl --user restart memory-vla-web-8765.service`。HTTP 主进程从 `4033178` 变为 `4053004`，`KillMode=process`，状态 `active/running`。用户本轮明确授权安全重载 API；未重载或同步训练冻结源码。

重载前无活跃推理/评估，已有自动评估计划均为终态、existing 或人工 review，没有新增派发。重载前后训练 17 条、评估 102 条、A100 推理 67 条、本机推理 2 条，身份、PID、状态均一致。

A100 训练 `b1k2026__v0__v02__train001` 始终为原进程：PID `4139830`，起始 tick `1506648857`，命令 SHA256 `fa11c79ab362acef9833f1e4319b6ee7b8065e281fbcb899f90982e1a00387ae`。冻结源码为 `deployments/b1k2026_snapshots/c77517465c9831a699ee803ce34036a21304444803af59df7686e0fbfe027fc0/`；进度从重载前 1680 步，经重载后 1716 步，继续至最终核对 **1774 步**。未调用训练、推理或评估启停接口。

运行证据：[重载前](before-runtime.json)、[重载后](after-runtime.json)、[最终核对](final-verification.json)。

## Eval017 真实 HTTP 与数值

实际作业 `28fe772f8f9d`，实例 8187 / seed 43，回合 `ep8187-f1808-f2229-r001-a01`，目录：

`/nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001/step020000/eval/task040/eval017/`

checkpoint SHA256：`925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da`；trace SHA256：`892290447e926c2ec388cae264e20e213cf4eb7926243917eaaa2fc0832d5c71`。

真实请求：

`GET http://127.0.0.1:8765/api/episode-diagnostics?run=b1k2026%2F28fe772f8f9d&episode_key=native%3Aep8187-f1808-f2229-r001-a01`

返回 **HTTP 200**，`target_attention` 为 **10 组**，control ticks 为 `0,10,20,30,40,50,60,70,80,90`；`presentation=10`、`frames=240`、目标统计共 **180 行**、decoded chunk 共 **10 组 16×23**。线上完整 JSON 与本地补丁计算结果相等，原有字段与重载前相等，仅增加已发布的 `target_attention`。

全部 **240 张 PNG**（含 **30 张真值掩码**）经现有 image API 返回 HTTP 200，Content-Type、PNG 签名及 SHA256 与 manifest 一致。目标 sidecar SHA 与 manifest 绑定值一致；已有 publisher 的 `verify_only=True` 通过请求、观测、checkpoint、执行与 terminal 绑定校验。10 组 decoded chunk 与 `outputs/eng030-targetmask-eval017-20261208/connection-2c459a92e4b344c292116d46ae4d6e28/<request_id>/physical_chunks.npz` 的真实 `call0` 数组逐值相等。

例如 tick0，右末端融合 / 头部相机：目标像素 `2015`，目标权重 `0.024254595782913342`（页面 **2.43%**），均匀基准 `0.04508501985576416`，富集 `0.5379746057672495`（页面 **0.54×**），峰值命中 `0%`。目标不可见的行保持 null，页面显示“目标不可见（不计零）”。这些为早期结构检索注意力描述，不是原生 DiT 或因果结论。

证据：[HTTP/240 图片校验](http-validation.json)、[本地与原始 chunk 核对](local-validation.json)、[完整线上 Eval017 JSON](after-Eval017-api.json)。

## 真实 Firefox 验收与 Train008 回归

系统 Firefox 连接真实 8765，选择真实 Eval017 回合，完成：

- L2：10 个采样时刻的右末端融合目标权重、富集与不可见说明均匹配 API；上一/下一采样按钮、语义/融合、左右末端及原图切换正常，仍为三个相机卡片。展开同次观测掩码后，三个真实 `224×224` PNG 正常解码。
- L3：10 个采样时刻的真实 decoded chunk 曲线，以及全部 23 个控制通道均核对；图中 16 个横轴索引与真实 chunk 对齐，角度转换与轴值一致，越界原值保留。原有去噪步配对曲线与共享色标保留。页面明确区分模型解码输出与实测轨迹。
- 相机视图切换保留控制 tick、录像时间与 3D 视角。实际窗口宽度 `500/1440/1920 px`，L2/L3 均无横向溢出；未宣称测试 390 px。
- Train008 / 12k / 实例 8190：完整 API JSON 与本轮安装前完全相等；六条 L1 空间曲线、左右末端数据、右臂 J1 实测速度峰值 `1.88 °/s`、手指速度曲线，以及 L2/L3 缺失说明保持正常；未出现目标统计或虚构 chunk。

浏览器无脚本错误，验收期间记录的写请求为零。[完整浏览器验收](browser-validation.json)。

截图已生成并目视核对主要 L2/L3 页面：

- [Eval017 · L2 目标富集与同次真值掩码](Eval017-L2-target-enrichment-masks.png)
- [Eval017 · L2 tick90](Eval017-L2-tick90.png)
- [Eval017 · L3 真实右臂 J1 chunk](Eval017-L3-decoded-right-arm-J1.png)
- [Eval017 · L3 真实夹爪 chunk](Eval017-L3-decoded-gripper.png)
- [Train008 · L1 空间回归](Train008-L1-spatial-regression.png)
- [Train008 · 速度回归](Train008-velocity-regression.png)

## 其他检查与边界

安装器的全部内联 JavaScript `node --check` 与 Python AST 检查通过；修改文件 `git diff --check` 通过。CPU 回归命令：

```sh
PYTHONPATH=.:scripts:train python3 -m pytest -q \
  tests/test_workbench_episode_diagnostics.py \
  tests/test_workbench_diagnostic_presentation.py \
  tests/test_b1k2026_spatial_diagnostics.py
```

结果：**14 passed in 1.55s**。

本次只验收已有发布证据的读取、真实数值映射、图片传输/解码与界面交互；未重发 manifest、未重新运行模型、未追加仿真、未评判录像或真值掩码的科研语义。云端的 `sync_git deferred` 不构成本地合并成功，本轮不再尝试 Git 同步。
