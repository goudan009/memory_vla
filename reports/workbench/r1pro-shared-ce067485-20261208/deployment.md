# 常驻3D姿态正式验收

类别：工程；主题：结果诊断交互；无训练、推理或仿真作业。

已正式部署精确云端 JS commit ce0674858b997e73551a645cdaf29124ccd973b0，blob 883075dfc2fc65e76bb06063d6abffa5f973ad58。
JS SHA256：9b8aeed227608d6c39532a545afa603237ee549a3b8850dc225b513f57d7fac9。
未修改云端业务逻辑。执行原 fe00ae5d 安装脚本，SHA256 ced5aa859000ae5d440149f8808fa50a3b8b4a086bdd489825b95d91248c9327；通过导入设置其 ROOT 指向正式仓库，脚本正文未改。

正式 viewer 部署前 SHA256：30bd8dfd8d1ff5cc77f45608e668187ee0615cf72de2d43838d811489dd23681。
正式 viewer 部署后及 HTTP 实际响应 SHA256：3d3bc9f674d20ba5125c574b381385c1373d73ea4f8afe0bc75a37c92599060a。
仅重载 memory-vla-web-8765.service，PID 2741380 → 2817366，active，HTTP200。
服务来源：/usr/bin/python3 evaluation/scripts/view_results.py --host127.0.0.1 --port8765 --no-browser；实际公共后端 workbench/api/server.py。
8767 未操作；正式应用前后观察到 PID2807680不变。会话名称未改。

部署前查询 local launch、local/a100 training、local/a100 inference、benchmark jobs，未发现活动记录或设备查询错误。
原有本地科研、MCP及诊断改动保留；核验非目标关键文件SHA不变，.git/index SHA256 b11df41db6a78749f655cb035cbf4535c94e4ad48af8e70804f36fa6d5b9cb9b 不变。没有提交、推送、分支、worktree或Agent创建。

隔离与正式均：Eval015/014/008 ×1440/1920，6/6通过。详细真实回合身份及截图原路径见 acceptance.json。
每项包含：唯一常驻canvas位于视频下方；默认任务执行可见；L1三页/L2/L3保留canvas和orbit；原生鼠标旋转/滚轮缩放；统一时间轴和真实视频播放变化；23维3/4/8/8；J4 action6→state9，跨回合固定±175°；目标/实测；J4真实轴逐坐标匹配独立FK；同采样步原始rad目标叠加（非原始模型预测），底盘速度不作位置，step0无目标；近120步双指关节中心轨迹逐坐标匹配独立FK；真实结构Query与残差分组高亮，无结构残差不伪造高亮；旧L2热图SHA不变。
三回合全部1800个q28采样状态的独立FK坐标均有限。浏览器绘图调用的坐标均有限。
缺q负例为仅测试浏览器内注入的新选择对象，经真实回合切换重置路径验证旧canvas断开、无新canvas并显示缺失说明；不是实际缺q回合，不修改服务器数据。未声称逐帧认证录像同步，原界面近似联动说明保留。
共享适配器回归33/33通过。三个lineage_target直达链接真实浏览器核验通过，见 lineage-links.json。

首个测试失败仅因Firefox将透明Canvas颜色规范化，测试使用原始HEX筛选漏计橙线；已只改测试颜色规范化断言，未修改业务源码。先前错误堆栈留在/tmp隔离目录。

回滚依据：/tmp/r1pro-shared-20261208/ce067485-evidence/formal-before.html 保存本轮前完整viewer及所有原有本地改动。仅在确认viewer仍为上述部署后SHA且无并发修改后，用该精确前镜像恢复viewer，再按无活动作业门禁仅重载8765；不要git reset/checkout。原验收版3D模块未修改。当前无需回滚。
原安装脚本仍在 /tmp/r1pro-shared-20261208/scripts/install_shared_pose.py；完整新增JS在 workbench/ui/r1pro_shared_pose.js。viewer-working.diff包含正式相对HEAD的既有改动及本补丁，不应盲目覆盖云端并发版本。

剩余阻塞：无本轮正式部署阻塞。后续GitHub同步由云端完成，本机未提交或推送。
