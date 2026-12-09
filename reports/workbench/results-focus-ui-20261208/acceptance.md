# Results focus UI 修复补丁部署验收

请求：`results-focus-ui-repair-deploy-20261208`。类别：工程；主题：结果分析共用界面交互验收；方案：精确执行云端安装器、CPU/真实浏览器验证，不创建实验或 GPU 作业。

指定补丁已部署至 8765。安装器所有锚点通过，dry-run、apply 和内联脚本 Node 语法检查通过；HTTP 200 返回的 HTML 与磁盘文件逐字节相同。主浏览器验收 29 项通过，补充验收 3 项通过，其中 1 项明确为合成边界组件测试；真实 Firefox 截图共 32 张。真实越界样本覆盖仍有限，见下文。

## 精确来源与实际路径

- 提交：`2d2c266fa763da5d899e687b2e93e76f73289dea`。
- 安装器：`/nvme3/projects/memory_vla/scripts/install_results_focus_ui.py`；由 `git show <commit>:scripts/install_results_focus_ui.py` 核对，替换后字节完全一致。
- 安装器 SHA256：`e7b90f407765a7462649996959b355fb2f8358d41d69dcdc357f38b6c72d14a2`。
- 前端：`/nvme3/projects/memory_vla/workbench/ui/result_viewer.html`。
- 前端应用前 SHA256：`26db129117d5ce1572b5f9520532bd858f5c03d40488444e6d6c9d0f1e06e7d1`。
- 前端应用后 / HTTP HTML SHA256：`65b0c8f9a9a85c9a06eeee600a15e64cd836fab9bb1cd946f699ae9727cd097b`。
- 另从应用前备份重新调用云端 `transform()`，结果与当前 viewer 字节完全一致，没有自行改写业务源码。
- 本地 HEAD 保持 `3b69beb6d853c3fa5dc4d2327db6da033224d503`；没有 fetch、merge、reset、stash、commit 或分支操作。

实际命令（Node 位于本机已登记 PATH）：

```sh
PATH=/home/1024201092WYH/.nvm/versions/node/v22.23.1/bin:$PATH python3 scripts/install_results_focus_ui.py --expect-viewer-sha 26db129117d5ce1572b5f9520532bd858f5c03d40488444e6d6c9d0f1e06e7d1
PATH=/home/1024201092WYH/.nvm/versions/node/v22.23.1/bin:$PATH python3 scripts/install_results_focus_ui.py --expect-viewer-sha 26db129117d5ce1572b5f9520532bd858f5c03d40488444e6d6c9d0f1e06e7d1 --apply
```

## 真实数据与交互

| 范围 | 实测结果 |
| --- | --- |
| Train008 / step012000 / 实例8190 | 使用现有 `dc1ec465e57c` 的 `native:env01-ep8190-f1267-f1642-r001-a01`；浏览器数据与真实 API、部署前后 API 一致 |
| L1 入口与密度 | 只有“任务与定位 / 动作质量”两个入口；默认距离一张主图，抓持时间轴默认折叠且未预渲染；展开能读取真实时间轴 |
| XYZ | 同轴三条线、600 点/轴；从 SVG 坐标反算 API 数值，最大误差 `3.56e-14 cm`；指标切换后仍一张主图 |
| 最近点 | 左末端最近距离 `59.54 cm`，点击定位到 Step440，并跳转真实录像对应时间 |
| 动作质量 | 位置、实测速度、原始指令互斥；右臂 J1 实测速度峰值 `1.8760040899846204 °/s`；底盘、夹爪原始指令绘图坐标与 API 原值一致 |
| 录像联动 | 真实播放时 Step8→17，游标 x=51.8613→56.2053；曲线方向键能继续定位；真实曲线鼠标点击到 Step449，录像时间 `14.9666667/25 s` |
| 三维姿态 | 轴测 / 正视 / 侧视 / 俯视均实际点击；所选 `right_arm_joint1` 不变，Canvas 高亮笔画保持蓝色 `#3979c9`、宽9；放大、收起、展开、还原实际验证 |
| Train008 缺失说明 | L2 明确没有已发布视觉采样；L3 明确未发布网络内部证据，无伪造图表 |
| Eval017 | 现有 `28fe772f8f9d`、`native:ep8187-f1808-f2229-r001-a01`；API HTTP200，10组 target_attention、10 presentation、240 images；部署前后数据一致 |
| L2 目标表 | 10组采样逐组核对真实统计；Step0右臂融合头部目标权重 `2.4%`、富集 `0.54×`；不可见相机明确标注“不可见” |
| L2 掩码 | 默认折叠且没有预渲染掩码图；展开读取同一 Step0 的3张224×224真值掩码 |
| L3 | 网络修正 / 解码动作切换互斥；10组真实16×23解码数据，右臂J1的16点曲线逐组反算匹配；保持动作索引、非实测轨迹说明 |
| 布局 | 1440 / 1920 的任务、XYZ、位置、速度、原始指令、3D、L2、L3 实际截图；检查主图数量、边界与横向滚动，未发现页面溢出或图表重叠 |

## 边界与证据范围

- 两个真实回合的底盘/夹爪 applied physical 原始值均未超过 ±1；不能声称已验收真实越界回合。另用隔离的 DOM 组件、合成 `-2.5 / 2.25` 指令验证底盘与夹爪：两点按原值绘制、显示 `2/599` 越界和原始最大越界值，未写入真实回合、API 或产物。
- 视频和控制步依实际媒体时长按比例近似关联，未宣称逐帧认证。
- 两轮浏览器交互期间 `error` / `unhandledrejection` 捕获均0，写请求0。监听从页面初始 readiness 后开始，不作为首屏加载前全部 Console 消息的证明。
- 首轮验收脚本误将零基线当游标、按深度排序的全部骨架笔画当作高亮不变量；修正了验收脚本选择与断言后实测通过，没有因此改业务源码。

## 作业与共享文件保护

- 不重启、不重载8765进程：应用前后 MainPID 均为 `4053004`，服务保持 active/running，静态 HTML 直接生效。
- `b1k2026__v0__v02__train001` 应用前后均为 complete、2000步、历史PID4139830；没有停止或恢复该训练。
- 运行中的 A100 推理PID314190保留；未启动、停止、删除训练/推理/评估，没有GPU计算任务，没有新增Agent。
- 已知 backend/publisher/server 文件的应用前后 SHA 均未变。其余已有脏文件没有编辑；新增内容限于指定安装器、由该安装器改动的 viewer、验收报告及截图。验收驱动脚本位于 `/tmp/results_focus_browser.py`、`/tmp/results_focus_extra.py`。
- 常规 Git status 因只读 `.git/lfs/tmp` 的 LFS clean 过滤器失败；随后使用只读、禁用 LFS clean 的 status 查询成功，没有修改Git对象或清理锁。

## 可复核证据

- [部署、SHA、HTTP、作业对照](deployment-validation.json)
- [29项真实浏览器检查](browser-validation.json)
- [真实XYZ/鼠标定位及独立合成边界检查](targeted-validation.json)
- [应用前状态](before-runtime.json) / [应用后状态](after-runtime.json)
- [Train008真实API](after-Train008-api.json) / [Eval017真实API](after-Eval017-api.json)
- 1440：[L1](Train008-1440-L1-task.png)、[速度](Train008-1440-quality-velocity.png)、[3D放大](Train008-1440-3D-large.png)、[L2](Eval017-1440-L2-compact.png)、[L3解码](Eval017-1440-L3-chunk.png)。
- 1920：[XYZ](Train008-1920-L1-xyz.png)、[3D俯视](Train008-1920-3D-top.png)、[L2掩码](Eval017-1920-L2-masks.png)、[L3网络](Eval017-1920-L3-network.png)。

上述截图来自实际8765工作台与真实历史回合，没有使用模拟API替换数据。
