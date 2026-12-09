# 姿态目标、越界与文字精简部署回执

状态：PARTIAL。三个指定提交的目标 hunks 已融合，前端已在真实8765生效；文字精简及主要交互验证通过。未采样步仍沿用最近采样红标这一验收条件失败，保留云端源码并回传证据，不自行改写。

请求：`pose-target-limit-deploy-20261208-2240`、`viewer-copy-deploy-20261208-2255`。类别：工程；主题：共用结果分析姿态/限位/信息密度；只使用现有回合与CPU。

## 来源、实际路径与部署

| 项目 | 实际结果 |
| --- | --- |
| 后端来源 | `e0c7edce03af96e79f7ee434540c13f14b8fd8bc` |
| 前端功能来源 | `12aa656a3882a1501035e529d84f8c42ff70f224` |
| 前端文字精简来源 | `d558f62340a6fe4b6f28fe5485639844158e46fe` |
| 后端路径 | `/nvme3/projects/memory_vla/workbench/artifacts/recorded_spatial.py` |
| 后端SHA256 | `cc5c5783159df28f11ca64a4a5bfeb67b48736fa0c12192f27b0e856951a9c48`；与e0c7edc文件字节一致 |
| 前端路径 | `/nvme3/projects/memory_vla/workbench/ui/result_viewer.html` |
| 前端部署SHA256 | `49b6075ba5d45013346ff66bcfbfb96aa6d7985c7b3468b6453e02b79d663c26` |
| 8765 | HTTP200，返回HTML与磁盘文件字节一致；MainPID4125114未变，未reload/restart |

保留运行版viewer原有差异；融合全部适用目标hunks。仅跳过本地缺失的mapped-only函数中的两处文字hunk，没有恢复旧fallback。reset行为为 `selection.updateR1Pro=null;selection.updateMotionValue=null;selection.updateFocusPlot=null;`。新增安装器：0。业务源码编辑范围仅上述两个文件。

## 已实测

- 全部内联脚本 `node --check` 通过；Python诊断/展示测试11项通过（含此前9项），目标坐标专项CPU测试7项通过，Node适配器测试32项通过。
- `target_in_robot_frame()`的90° xyzw旋转与当前 `stage_native.grasp_kinematics()`采用的认证轴约定一致：世界 `[1,0,0]` 变换为约 `[0,-1,0]`。无四元数返回None；部分缺失只对应点为空，全部缺失不发布bag_base_m/target_region。拒绝无效四元数，保留trace哈希校验。
- Train008/step012000/8190真实API的600个目标局部点，由新后端代码对原始哈希绑定trace重新恢复后逐项完全相等。目标球心随时间变化，10cm半径对应Canvas投影严格匹配；目标区没有文字标签，目标区图例已移除，坐标轴和所选关节标签仍保留。
- 指标均为按钮组，无分析指标下拉；默认解释不显示，打开“数据说明”可查看坐标、近似联动、10cm示意范围等说明。真实越界警示不折叠。
- Train008右臂J4首次指令越界Step189、最大超限Step194；按钮定位到真实录像6.3s/6.4667s。最大超出限位量1.916518277°，显示1.9165°。Step189只列指令越界，Step194同时列实测位置越界；Step188的J4恢复正常。
- Step273同时标记左臂J2、右臂J4的指令越界，并单列右臂J4实测越界。Canvas索引为12、17，真实红色骨架绘制存在。
- 位置/速度切换、XYZ同轴三线、录像播放游标、四个3D视角、放大/收起/展开/还原通过。缺失目标的隔离组件检查不绘制球体；Train008缺失L2/L3说明仍可见。
- Eval017：实际API HTTP200，10组target_attention；10组目标表与原值逐组核对；折叠掩码展开后3张224×224同次真值图可用；L3网络修正/解码动作互斥，10组16点右臂J1真实decoded chunk反算匹配，非实测轨迹说明可从折叠说明读取。
- 真实Firefox1440/1920主要交互检查26项通过，26张正常截图、2张失败复现截图。运行时error/unhandledrejection捕获0、写请求0（监听从首屏readiness后开始）。

## 失败与限度

严格的“未采样步不沿用红色”未通过。真实Train008请求Step2：

```json
{
  "requested": 2,
  "exact": {"indices": [], "hasState": false, "hasAction": true},
  "canvas": {"limitIndices": "24", "limitGroups": "left_arm"},
  "warning": "实测位置越界：左臂 夹爪",
  "redButtons": []
}
```

根因位于viewer的 `paint()`：先 `nearestDiagnosticTick(ticks,s.tick)` 得到Step1，再用 `diagLimitAt(data,tick)` 判断红色。按钮使用原始s.tick=2，因此无红标；Canvas和警示使用Step1，因此仍红。界面有“Step1（偏移-1步）”，但未满足本次严格要求。未擅自把源码改成另一种语义。[失败原始证据](sparse-step-failure.json)、[1440失败截图](Train008-1440-sparse-step2-warning.png)、[1920失败截图](Train008-1920-sparse-step2-warning.png)。

另一个观测：真实Step1夹爪实测 `50.00000074505806 mm` 被严格比较为超过50mm上限，而界面四舍五入显示50mm，可能造成观感上的假警告。代码没有数值容差；这里只报告实际数值，没有自行加入容差。

真实两版本回合回归覆盖V0.0 Train008和V0.1 Eval017；没有为B1K-2025或LIBERO启动新回合，不能据此声称全部Benchmark真实回合验收。录像关联仍是按时长进度近似，不是逐帧认证。

## Git与作业保护

已通过只读Git协调任务复核：HEAD `c321911165098606abc0dfa79877b573c288a073`；本地origin/main `d558f62340a6fe4b6f28fe5485639844158e46fe`，落后3提交，暂存为空、无merge/rebase状态。目标差异 `git diff --check` 通过。viewer相对云端最终提交仅保留此前运行版差异（见diff），没有遗漏适用新hunk。

本次检查协作flock锁可获取；未执行add/commit/fetch/pull/merge/push/stash。`.git` 在本会话明确只读且 `os.access('.git',W_OK)=False`，没有能调用的现有sync_git/原Git管理MCP入口，因此没有推进HEAD，不宣称已安全同步。未创建分支/worktree。完整[Git状态](git-status.txt)、[保留的本地viewer差异](viewer-preserved-local.diff)、[部署目标差异](deployed-targets.diff)。

未reload/restart8765，未向训练/推理/评估发出控制请求，未修改活动评估执行源码或冻结快照。原评估d8829542a518在开始时running、验收结束时complete，PID4128772与启动时间2026-12-08 22:04:33保持相同；本会话未停止该评估。MainPID4125114始终active/running。没有新GPU任务。

## 证据入口

- [部署SHA、HTTP与作业状态](deployment-validation.json) / [完整运行快照](after-runtime.json)
- [浏览器明细](browser-validation.json) / [Train008真实API](Train008-api.json) / [Eval017真实API](Eval017-api.json)
- [1440无目标文字球体](Train008-1440-region-step0.png) / [1920随时间目标球体](Train008-1920-region-step440.png)
- [1440首次越界定位](Train008-1440-limit-first.png) / [1920数据说明展开](Train008-1920-notes-open.png)
- [1440 L2](Eval017-1440-L2.png) / [1920 L3解码](Eval017-1920-L3-chunk.png)

专项验收脚本仅在 `/tmp/test_pose_target_source.py`、`/tmp/pose_target_accept.py`、`/tmp/pose_target_sparse.py`，没有长期安装器。
