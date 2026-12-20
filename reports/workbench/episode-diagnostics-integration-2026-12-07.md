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


## 工程·23维固定纵轴与3D姿态正式部署（2026-12-07）

本节为后续部署回执，保留上文早期接入记录原状。类别：工程；主题：控制诊断结果展示；方案：原样应用已验收云端代码并在正式8765只读验收。不新增科研记录或GPU作业。

- 原云端脚本 `/tmp/r1pro_cloud_apply.py` SHA256：`248e70e0561bf1cbeaa58fbe26f793feb04d9dc2bb63504f87afbc0f81440d15`。正式原文件SHA与此前隔离验收输入一致，原脚本 dry-run → --apply；Python compile及全部inline JS node --check通过。部署三个文件与已验收候选逐字节相同；没有改写云端业务代码。
- 部署来源：本机main工作区，HEAD `3b69beb6d853c3fa5dc4d2327db6da033224d503` 加保留的既有差异及本节完整增量补丁；不是已提交的GitHub部署。未commit/push/stage/fetch/pull、未创建Agent/分支/worktree。
- 只重启 `memory-vla-web-8765.service`，`KillMode=process`，PID `2619992 → 2741380`；运行命令 `/usr/bin/python3 /nvme3/projects/memory_vla/evaluation/scripts/view_results.py --host 127.0.0.1 --port 8765 --no-browser`，canonical server `workbench/api/server.py`。MCP8767 PID `2710118` 不变；CloudCLI、GPU、独立推理/训练/评估进程未操作。重载前后API均无活动评估/训练/推理作业。
- 正式Firefox直接读取8765，未使用临时网关或替换API响应。Eval015/014/008 × 1440/1920 **6/6通过**：真实API200、q28/action23、底盘/躯干/左臂/右臂控制数3/4/8/8，J4 action6→state9，跨回合纵轴恒定约±175°；目标和实测角度、每指目标/两个实测手指mm，0–50mm固定范围；URDF骨架默认展开、时间轴改变姿态、原生鼠标拖动旋转、滚轮缩放、J4蓝色高亮。
- 真实URDF路径 `/nvme3/datasets/b1k2026-assets/data/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf`；SHA256 `b0d76760cbedfbcbe1ddc280380dd5f497bbca380313bc096d7239a2c50dae61`。为真实3D运动学骨架，不是完整mesh；历史stage按固定benchmark拓扑映射，非逐回合运行时joint-name回执。录像/控制步同步仍明确为近似，非逐帧标定。
- Eval008旧L2热图在两宽度实际解码、HTTP200，PNG SHA256仍为 `9adf24a884b6e0bd927538d3f1b3267dd0c5193d79271c6a1ce260de97b64740`。系统python3 CPU回归 `test_workbench_episode_diagnostics.py test_groot_episode_results.py test_groot_live_videos.py`：18 passed, 2 skipped；MCP venv无pytest，未安装/升级环境。目标tracked diff --check通过。
- 初次额外直达回合链接检查使用unit原始键，在合并逻辑批次Eval014未定位来源；只修正测试链接参数为现有组件要求的`job:unit`并带episode字段。随后三个精确链接均独立导航验证通过；未修改业务源码。
- 证据目录 `reports/workbench/r1pro-formal-20261207/`：`acceptance.json`、`lineage-links.json`、`deployment.json`、`postflight.json`；六张3D截图`JOB-1440.png`/`JOB-1920.png`，两张Eval008 `8da3174da770-WIDTH-L2.png`；部署前目标文件保存在固定版本：[部署前后端](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/workbench/r1pro-formal-20261207/backup/workbench/artifacts/episode_diagnostics.py)、[部署前页面](https://github.com/goudan009/memory_vla/blob/d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a/reports/workbench/r1pro-formal-20261207/backup/workbench/ui/result_viewer.html)，`preserved-before.diff`保存原有差异，`cloud-exact-integration.patch`包含完整新增module及UI/backend增量。HEAD/index与其他原有dirty文件SHA保持不变。

### 实际文件SHA256

- `workbench/artifacts/episode_diagnostics.py`：`9ae23b86932a8d75684151bd562c7d9f8d89c7bcee5f556915af279d2b5304a6`
- `workbench/ui/result_viewer.html`：`30bd8dfd8d1ff5cc77f45608e668187ee0615cf72de2d43838d811489dd23681`
- `workbench/artifacts/r1pro_control_pose.py`：`b6112caced58dc6ebd32d065ed48fafd2871afb59691766c6b068504644c99f8`

### 已独立导航验证的真实回合链接

- [Eval015 · source8187 · seed43](http://127.0.0.1:8765/?benchmark=b1k2026&page=results&lineage_target=%7B%22type%22%3A%22eval%22%2C%22benchmark%22%3A%22b1k2026%22%2C%22run%22%3A%223f8f7ed3da3f%22%2C%22episode%22%3A1%2C%22episode_key%22%3A%22ep8187-f1808-f2229-r001-a01%22%7D)；真实job `3f8f7ed3da3f`，`native:ep8187-f1808-f2229-r001-a01`。
- [Eval014 · source8185 · seed42](http://127.0.0.1:8765/?benchmark=b1k2026&page=results&lineage_target=%7B%22type%22%3A%22eval%22%2C%22benchmark%22%3A%22b1k2026%22%2C%22run%22%3A%22e4042735121f%22%2C%22episode%22%3A1%2C%22episode_key%22%3A%22e4042735121f%3Aep8185-f1622-f2173-r001-a01%22%7D)；真实job `e4042735121f`，`native:ep8185-f1622-f2173-r001-a01`。
- [Eval008 · source8187 · seed43](http://127.0.0.1:8765/?benchmark=b1k2026&page=results&lineage_target=%7B%22type%22%3A%22eval%22%2C%22benchmark%22%3A%22b1k2026%22%2C%22run%22%3A%228da3174da770%22%2C%22episode%22%3A1%2C%22episode_key%22%3A%228da3174da770%3Aep8187-f1808-f2229-r001-a01%22%7D)；真实job `8da3174da770`，`native:ep8187-f1808-f2229-r001-a01`。

### 云端同步及回滚

云端可调用已部署只读 `get_git_diff(paths=["reports/workbench/episode-diagnostics-integration-2026-12-07.md"], scope="working")` 取得本新增节及下方完整补丁，包含未跟踪新module的全部内容。该报告本身已被Git跟踪且部署前无本地差异，不用stage暴露新文件，不改MCP reader。UI/backend完整当前本地差异另可逐文件用reader读取，融合时保留既有改动；以下补丁仅相对于已验收的部署前本地文件，不是相对于旧HEAD。云端提交前按AGENTS要求重新核对main、Agent及目标差异，不能整文件覆盖并发修改。

回滚方法（未执行）：确认无活动作业、核对目标未被后续修改后，从上方固定版本链接核验并恢复两个部署前文件，将新增module移至本目录备份，再仅重载8765；或对下方增量补丁先`git apply --reverse --check`再按授权恢复。不得reset/stash/pull，不影响8767或科研作业。所有恢复需先保留回滚时的新差异。

### 完整原样集成补丁（供云端读取）

```diff
diff --git a/workbench/artifacts/episode_diagnostics.py b/workbench/artifacts/episode_diagnostics.py
--- a/workbench/artifacts/episode_diagnostics.py
+++ b/workbench/artifacts/episode_diagnostics.py
@@ -384,7 +384,7 @@
                 condition_timeline_status=timeline_status,notes=notes)
 
 
-def read(directory,row):
+def _read_without_r1pro_view(directory,row):
     if not row.get("unit_id") and str(row.get("key","")).startswith("native:"):
         return _full_episode(directory,row)
 
@@ -450,3 +450,8 @@
     if not body.startswith(b"\x89PNG\r\n\x1a\n") or hashlib.sha256(body).hexdigest()!=frame["sha256"]:
         raise ValueError("diagnostic PNG content mismatch")
     return body
+
+
+def read(directory,row):
+    from .r1pro_control_pose import attach
+    return attach(_read_without_r1pro_view(directory,row),row)
diff --git a/workbench/ui/result_viewer.html b/workbench/ui/result_viewer.html
--- a/workbench/ui/result_viewer.html
+++ b/workbench/ui/result_viewer.html
@@ -1319,6 +1319,14 @@
     #page-results #episode-diagnostic-body .diag-empty{background:transparent;border:1px dashed var(--wb-border,var(--line));padding:12px}
     #page-results #pane-media .result-fold{margin-top:4px}
     @media(max-width:1050px){#page-results #episode-analysis-grid:has(#episode-diagnostic-panel:not([hidden])){grid-template-columns:minmax(0,1fr)}}
+
+    #page-results .diag-r1-pose{border:0;box-shadow:none;background:var(--wb-subtle);border-radius:6px;padding:8px 10px}
+    #page-results .diag-r1-pose>summary{cursor:pointer;font-size:12px;font-weight:600;color:var(--ink)}
+    #page-results .diag-r1-pose canvas{display:block;width:100%;height:auto;max-height:340px;object-fit:contain;touch-action:none;cursor:grab}
+    #page-results .diag-r1-pose canvas:active{cursor:grabbing}
+    #page-results .diag-r1-values{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12px;font-variant-numeric:tabular-nums;color:var(--wb-accent);padding:5px 0}
+    #page-results .diag-r1-over{color:#b66c68;font-weight:600}
+
     /* Launch management: direct service controls, visible blockers, consistent compact navigation. */
     #page-launch .launch-sidebar>.section-head{padding:14px 14px 0}
     #page-launch .launch-nav{padding:10px 12px 8px}
@@ -4527,6 +4535,7 @@
           const x=43+Math.max(0,Math.min(1,tick/Number(cursor.dataset.curveEnd)))*369;
           cursor.setAttribute('x1',x);cursor.setAttribute('x2',x);
         }
+        s.updateR1Pro?.();
         return;
       }
       if(!p.paused&&!p.seeking&&now-(s.lastPlaybackDraw||0)<140)return;
@@ -4771,45 +4780,141 @@
       }else diagEmpty(body,'本回合缺少经验证的操作对象与参考位姿绑定；不能计算定位误差或纠错趋势。');
       return;
     }
-    if(!Array.isArray(c.applied_physical_action)&&!Array.isArray(c.joint_positions)){diagEmpty(body,'本回合未采集动作或关节时序，不能从录像反推。');return;}
-    const motionChoices=[['action','执行动作'],['position','关节位置'],['velocity','关节速度']].filter(([k])=>k==='action'?Array.isArray(c.applied_physical_action):k==='position'?Array.isArray(c.joint_positions):Array.isArray(c.joint_velocities));
-    if(!motionChoices.some(([k])=>k===s.jointView))s.jointView=motionChoices[0]?.[0];
-    diagSwitch(body,motionChoices,s.jointView,v=>{s.jointView=v;draw();},'动作质量数据');
-    if(s.jointView==='action'){
-      const groups=summary.physical_action_groups||{},valid=[...diagGroups,'native'].filter(k=>Array.isArray(groups[k]?.indices)&&groups[k].indices.length);
-      if(!valid.length||!Array.isArray(c.applied_physical_action)){diagEmpty(body,'执行动作曲线未发布');return;}
-      if(!valid.includes(s.actionGroup))s.actionGroup=valid[0];
-      const groupName=k=>diagNames[k]||(k==='native'?'原生执行通道':k);
-      diagSwitch(body,valid.map(k=>[k,groupName(k)]),s.actionGroup,v=>{s.actionGroup=v;s.actionChannel=0;draw();},'动作部件');
-      const ix=groups[s.actionGroup].indices;if(s.actionChannel>=ix.length)s.actionChannel=0;
-      if(ix.length<=8)diagSwitch(body,ix.map((v,i)=>[String(i),'通道 '+(i+1)]),String(s.actionChannel),v=>{s.actionChannel=Number(v);draw();},'部件动作通道');
-      else{
-        const select=diagnosticNode('select');select.setAttribute('aria-label','执行动作通道');
-        ix.forEach((v,i)=>{const option=diagnosticNode('option','通道 '+(i+1));option.value=String(i);select.append(option);});
-        select.value=String(s.actionChannel);select.onchange=()=>{s.actionChannel=Number(select.value);draw();};body.append(select);
+    diagR1Quality(body,data,s,draw);
+  }
+
+  // R1Pro: one view per actual policy control, no raw state index selector.
+  function diagR1Clip(x,a,b){return Math.max(a,Math.min(b,x));}
+  function diagR1Value(meta,a){
+    if(!diagFinite(a))return null;
+    if(meta.kind==='angle')return a*180/Math.PI;
+    if(meta.kind==='finger_target')return (diagR1Clip(a,-1,1)+1)*25;
+    return diagR1Clip(a,-1,1)*(meta.index<2?.75:1);
+  }
+  function diagR1Quality(body,data,s,draw){
+    const view=data.r1pro_control,c=data.curves||{};
+    if(!view?.controls?.length){diagEmpty(body,data.r1pro_control_error||'本回合未绑定23维 R1Pro 控制定义');return;}
+    const groups=[['base','底盘'],['torso','躯干'],['left_arm','左臂'],['right_arm','右臂']];
+    if(!groups.some(v=>v[0]===s.r1group))s.r1group='right_arm';
+    diagSwitch(body,groups,s.r1group,v=>{s.r1group=v;s.r1id=null;draw();},'控制部件');
+    const members=view.controls.filter(v=>v.group===s.r1group);
+    if(!members.some(v=>v.id===s.r1id))s.r1id=members[0].id;
+    diagSwitch(body,members.map(v=>[v.id,v.label]),s.r1id,v=>{s.r1id=v;draw();},'控制对象');
+    const m=members.find(v=>v.id===s.r1id);
+    const group=groups.find(v=>v[0]===m.group)[1];
+    const at=c.action_control_tick||[],qt=c.control_tick||[];
+    const q=view.state_available?c.joint_positions||[]:[];
+    const commanded=(c.applied_physical_action||[]).map(v=>diagR1Value(m,v[m.index]));
+    const measured=m.state_indices.map((j,i)=>({name:m.kind==='finger_target'?'实测手指 '+(i+1):'实测位置',color:i===0?'#8b9caf':'#a58da9',
+      ticks:qt,values:q.map(v=>diagFinite(v[j])?v[j]*(m.kind==='angle'?180/Math.PI:1000):null)})).filter(v=>v.values.length===v.ticks.length&&v.values.length);
+    const series=[{name:m.kind==='base_velocity'?'局部速度目标':m.kind==='finger_target'?'每指位置目标':'位置指令',color:'#477cb6',ticks:at,values:commanded},...measured];
+    const end=data.summary?.control_steps||Math.max(at.at(-1)||1,qt.at(-1)||1);
+    const title=group+' · '+m.label+'（'+m.unit+'）';
+    const el=diagChart(body,title),{add}=diagSvg(el,title,420,142);
+    const left=43,right=412,top=12,bottom=112,lo=m.lower,hi=m.upper;
+    const x=t=>left+diagR1Clip(t/end,0,1)*(right-left),y=v=>bottom-(diagR1Clip(v,lo,hi)-lo)/(hi-lo)*(bottom-top);
+    for(let i=0;i<=4;i++){
+      const v=lo+i*(hi-lo)/4,yy=y(v);
+      add('line',{x1:left,x2:right,y1:yy,y2:yy,stroke:'currentColor','stroke-opacity':i===0||i===4?.27:.09});
+      add('text',{x:left-5,y:yy+3,'text-anchor':'end','font-size':9,fill:'currentColor','fill-opacity':.7},Number(v.toPrecision(3)));
+    }
+    for(const line of series){
+      let d='',prev=false;
+      line.values.forEach((v,i)=>{if(diagFinite(v)&&diagFinite(line.ticks[i])){d+=(prev?' L':' M')+x(line.ticks[i])+' '+y(v);prev=true;}else prev=false;});
+      add('path',{d,fill:'none',stroke:line.color,'stroke-width':1.8});
+      line.values.forEach((v,i)=>{if(!diagFinite(v)||(v>=lo&&v<=hi))return;
+        const xx=x(line.ticks[i]),yy=v>hi?top:bottom;
+        const p=add('path',{d:'M'+(xx-2)+' '+(yy+(v>hi?5:-5))+' L'+xx+' '+yy+' L'+(xx+2)+' '+(yy+(v>hi?5:-5)),fill:'none',stroke:'#b66c68','stroke-width':1.3});
+        const t=document.createElementNS('http://www.w3.org/2000/svg','title');t.textContent='Step '+line.ticks[i]+' '+line.name+' '+v.toPrecision(5)+' '+m.unit;p.append(t);
+      });
+    }
+    const cursor=add('line',{x1:x(s.tick),x2:x(s.tick),y1:top,y2:bottom,stroke:'currentColor','stroke-opacity':.5,'stroke-dasharray':'3 3'});
+    for(const t of [...new Set([0,Math.round(end/2),end])])add('text',{x:x(t),y:130,'text-anchor':t===0?'start':t===end?'end':'middle','font-size':9,fill:'currentColor','fill-opacity':.7},t===end?t+' 步':t);
+    const key=diagnosticNode('div',null,'diag-key');for(const v of series){const span=diagnosticNode('span'),i=diagnosticNode('i');i.style.background=v.color;span.append(i,document.createTextNode(v.name));key.append(span);}
+    el.append(key);
+    const current=diagnosticNode('div',null,'diag-r1-values');el.append(current);
+    const limits=diagnosticNode('div','固定纵轴 '+Number(lo.toPrecision(4))+' ～ '+Number(hi.toPrecision(4))+' '+m.unit+'；越界点用红色边界标记，不改变纵轴。','diag-key');el.append(limits);
+    if(m.kind==='base_velocity')el.append(diagnosticNode('div','机器人局部坐标系控制目标；未绑定同坐标系的实测速度，不作错误对比。','diag-key'));
+    if(m.kind==='finger_target')el.append(diagnosticNode('div','夹爪为每指位置目标，不是实测开口宽度。','diag-key'));
+    let updatePose=null;
+    if(view.pose_model&&q.length){
+      const details=diagnosticNode('details',null,'diag-r1-pose');details.open=s.r1PoseOpen!==false;
+      details.append(diagnosticNode('summary','3D 机器人姿态'));
+      details.ontoggle=()=>{s.r1PoseOpen=details.open;if(details.open)updatePose?.();};
+      const canvas=diagnosticNode('canvas');canvas.width=640;canvas.height=410;canvas.setAttribute('aria-label','可旋转的 R1Pro 三维连杆姿态');details.append(canvas);
+      const caption=diagnosticNode('div',null,'diag-key');details.append(caption);
+      details.append(diagnosticNode('div','拖动旋转 · 滚轮缩放 · 蓝色为当前关节 · URDF 运动学骨架，非完整网格模型','diag-key'));body.append(details);
+      updatePose=diagR1Pose(canvas,caption,view.pose_model,qt,q,m,s);
+    }else if(view.state_available)diagEmpty(body,view.pose_error||'真实 URDF 姿态模型不可用');
+    else diagEmpty(body,'本回合没有已绑定的实测关节状态，无法重建3D姿态。');
+    if(view.note)body.append(diagnosticNode('div',view.note,'diag-key'));
+    s.updateR1Pro=()=>{
+      cursor.setAttribute('x1',x(s.tick));cursor.setAttribute('x2',x(s.tick));current.replaceChildren();
+      for(const v of series){
+        if(!v.ticks.length)continue;
+        const t=nearestDiagnosticTick(v.ticks,s.tick),idx=v.ticks.indexOf(t),val=v.values[idx];
+        if(!diagFinite(val))continue;
+        const line=diagnosticNode('span',v.name+' '+Number(val.toPrecision(5))+' '+m.unit+(val<lo||val>hi?' · 越界':'')+(t!==s.tick?' · Step '+t:''));
+        if(val<lo||val>hi)line.classList.add('diag-r1-over');current.append(line);
       }
-      diagLine(body,groupName(s.actionGroup)+' · 执行通道 '+(s.actionChannel+1)+'（原生控制单位）',c.action_control_tick,c.applied_physical_action.map(row=>row?.[ix[s.actionChannel]]),1,s.tick);
-      body.append(diagnosticNode('div',data.scope==='full_task'?'原生 metric 接收到的实际控制指令；未绑定预测 Chunk 和关节名称。':'记录为执行后控制步对应的控制指令；已过 TE，不是原始 Chunk 或实测关节角。','diag-question'));
-    }else{
-      const values=s.jointView==='position'?c.joint_positions:c.joint_velocities;
-      if(!Array.isArray(values)||!Array.isArray(values[0])||!values[0].length){diagEmpty(body,'实测关节曲线未发布');return;}
-      if(s.jointChannel>=values[0].length)s.jointChannel=0;
-      const select=diagnosticNode('select');select.setAttribute('aria-label','实测关节记录索引');
-      for(let j=0;j<values[0].length;j++){const option=diagnosticNode('option','记录索引 '+j);option.value=String(j);select.append(option);}
-      select.value=String(s.jointChannel);select.onchange=()=>{s.jointChannel=Number(select.value);draw();};body.append(select);
-      diagLine(body,(s.jointView==='position'?'实测关节位置':'实测关节速度')+' · 索引 '+s.jointChannel+'（原生单位）',c.control_tick,values.map(row=>row?.[s.jointChannel]),1,s.tick);
-      body.append(diagnosticNode('div','未绑定可靠的关节名称、类型和物理上下限；不将索引猜成机器人关节编号。','diag-question'));
-    }
-    diagMotionVariation(body,data,s,draw);
-    body.append(diagnosticNode('div','尚未绑定的原始预测、解码 Chunk、TE 前后、示教阈值及越限证据不作推断。','diag-question'));
-  }
+      updatePose?.();
+    };
+    s.updateR1Pro();
+  }
+  function diagR1Pose(canvas,caption,model,ticks,states,control,s){
+    const ctx=canvas.getContext('2d');if(!ctx)return ()=>{};
+    const orbit=s.r1orbit||(s.r1orbit={yaw:.65,pitch:.23,zoom:1});
+    const I=[1,0,0,0,1,0,0,0,1];
+    const mul=(a,b)=>Array.from({length:9},(_,i)=>{const r=Math.floor(i/3)*3,c=i%3;return a[r]*b[c]+a[r+1]*b[c+3]+a[r+2]*b[c+6];});
+    const mv=(a,v)=>[a[0]*v[0]+a[1]*v[1]+a[2]*v[2],a[3]*v[0]+a[4]*v[1]+a[5]*v[2],a[6]*v[0]+a[7]*v[1]+a[8]*v[2]];
+    const plus=(a,b)=>a.map((v,i)=>v+b[i]);
+    const rot=(a,t)=>{const [x,y,z]=a,c=Math.cos(t),k=1-c,n=Math.sin(t);return [c+x*x*k,x*y*k-z*n,x*z*k+y*n,y*x*k+z*n,c+y*y*k,y*z*k-x*n,z*x*k-y*n,z*y*k+x*n,c+z*z*k];};
+    const rpy=v=>mul(rot([0,0,1],v[2]),mul(rot([0,1,0],v[1]),rot([1,0,0],v[0])));
+    const edges=model.joints.map(j=>({...j,R:rpy(j.rpy)}));
+    const selected=new Set(control.state_indices);
+    function drawPose(){
+      const tick=nearestDiagnosticTick(ticks,s.tick),q=states[ticks.indexOf(tick)];
+      if(!Array.isArray(q)||q.length!==28)return;
+      caption.textContent='实测姿态 · Step '+tick+(tick!==s.tick?'（距当前 '+(tick-s.tick)+' 步）':'')+' · 底盘局部坐标';
+      const trans=new Map([[model.root,{p:[0,0,0],r:I}]]),lines=[],marks=[];
+      for(const j of edges){
+        const p=trans.get(j.parent);if(!p)continue;
+        const R=mul(p.r,j.R),pivot=plus(p.p,mv(p.r,j.xyz));
+        const value=j.index>=0?q[j.index]:0;
+        let r=R,pt=pivot;
+        if(j.kind==='revolute'||j.kind==='continuous')r=mul(R,rot(j.axis,value));
+        if(j.kind==='prismatic')pt=plus(pivot,mv(R,j.axis.map(v=>v*value)));
+        trans.set(j.child,{p:pt,r});
+        lines.push({a:p.p,b:pt,name:j.name,selected:selected.has(j.index)});
+        if(j.index>=0)marks.push({p:pivot,axis:mv(R,j.axis),active:selected.has(j.index),name:j.name});
+      }
+      const w=canvas.width,h=canvas.height,scale=205*orbit.zoom;
+      function project(p){const x=Math.cos(orbit.yaw)*p[0]-Math.sin(orbit.yaw)*p[1],y=Math.sin(orbit.yaw)*p[0]+Math.cos(orbit.yaw)*p[1],z=p[2]-.85;
+        return [w*.5+x*scale,h*.53-(z*Math.cos(orbit.pitch)-y*Math.sin(orbit.pitch))*scale,y*Math.cos(orbit.pitch)+z*Math.sin(orbit.pitch)];}
+      ctx.clearRect(0,0,w,h);ctx.lineCap='round';ctx.lineJoin='round';
+      const line=(a,b,color,width)=>{const p=project(a),q=project(b);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke();};
+      for(let i=-4;i<=4;i++){const t=i*.25;line([-1,t,0],[1,t,0],'#a7b8cc40',1);line([t,-1,0],[t,1,0],'#a7b8cc40',1);}
+      for(const [axis,color] of [[[.25,0,0],'#bd7777'],[[0,.25,0],'#8ba1be'],[[0,0,.25],'#527db2']])line([0,0,0],axis,color,2);
+      lines.sort((a,b)=>(project(a.a)[2]+project(a.b)[2])-(project(b.a)[2]+project(b.b)[2]));
+      for(const e of lines)line(e.a,e.b,e.selected?'#3979c9':'#8198b5',e.selected?9:6);
+      for(const j of marks){const p=project(j.p);ctx.beginPath();ctx.arc(p[0],p[1],j.active?6:3,0,Math.PI*2);ctx.fillStyle=j.active?'#3979c9':'#607e9f';ctx.fill();
+        if(j.active){line(j.p,plus(j.p,j.axis.map(v=>v*.16)),'#3979c9',3);ctx.font='12px sans-serif';ctx.fillStyle='#3979c9';ctx.fillText(j.name,p[0]+8,p[1]-8);}}
+    }
+    let drag=null;
+    canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};
+    canvas.onpointermove=e=>{if(!drag)return;orbit.yaw+=(e.clientX-drag[0])*.012;orbit.pitch=diagR1Clip(orbit.pitch+(e.clientY-drag[1])*.01,-1.3,1.3);drag=[e.clientX,e.clientY];drawPose();};
+    canvas.onpointerup=canvas.onpointercancel=()=>{drag=null;};
+    canvas.addEventListener('wheel',e=>{e.preventDefault();orbit.zoom=diagR1Clip(orbit.zoom*Math.exp(-e.deltaY*.001),.45,3);drawPose();},{passive:false});
+    drawPose();return drawPose;
+  }
+
   function renderEpisodeDiagnostic(data,selection){
     if(diagnosticSelection!==selection)return;
     selection.data=data;diagOverview(data);diagEvents(data);
 
     function draw(){
       if(diagnosticSelection!==selection)return;
-      const body=$('episode-diagnostic-body');body.replaceChildren();
+      const body=$('episode-diagnostic-body');body.replaceChildren();selection.updateR1Pro=null;
       document.querySelectorAll('[data-diag-tab]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.diagTab===selection.tab)));
       renderSharedDiagnosticTimeline(data,selection,draw);
       if(!data.available){diagEmpty(body,data.reason||'本回合未采集');return;}
diff --git a/workbench/artifacts/r1pro_control_pose.py b/workbench/artifacts/r1pro_control_pose.py
new file mode 100644
--- /dev/null
+++ b/workbench/artifacts/r1pro_control_pose.py
@@ -0,0 +1,128 @@
+"""Read-only R1Pro 23-control diagnostic view and URDF kinematic model.
+
+Fixed controller configuration: OmniGibson a8247a8 / GR00T ace36d9.
+Runtime DOF order and limits were verified in two v109 traces (2026-12-07).
+Historical native stage traces use the fixed benchmark topology, not a
+per-episode runtime joint metadata receipt. Keep this distinction explicit.
+"""
+from functools import lru_cache
+from pathlib import Path
+import hashlib
+import math
+import xml.etree.ElementTree as ET
+
+ASSET = Path("/nvme3/datasets/b1k2026-assets/data/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf")
+BASE = tuple("base_footprint_"+x+"_joint" for x in ("x","y","z","rx","ry","rz"))
+TORSO = tuple("torso_joint"+str(i) for i in range(1,5))
+ARMS = tuple(side+"_arm_joint"+str(i) for i in range(1,8) for side in ("left","right"))
+FINGERS = tuple(side+"_gripper_finger_joint"+str(i) for side in ("left","right") for i in (1,2))
+NAMES = BASE+TORSO+ARMS+FINGERS
+# Fixed reference limits from the actual runtime joint-map receipt.
+TL = [(-1.1345,1.8326),(-2.7925,2.5307),(-1.8326,1.5708),(-3.0543,3.0543)]
+AL = [(-4.4506,1.309),None,(-2.3561957,2.3561957),(-2.0943997,.3491),
+      (-2.3561957,2.3561957),(-1.0471981,1.0471981),(-1.5708,1.5708)]
+
+def layout():
+    result=[]
+    def append(key,group,label,unit,indices,lo,hi,kind):
+        result.append(dict(index=len(result),id=key,group=group,label=label,
+             unit=unit,state_indices=indices,lower=lo,upper=hi,kind=kind))
+    for i,label in enumerate(("前后速度","横移速度","转向角速度")):
+        scale=.75 if i<2 else 1.
+        append(("vx","vy","wz")[i],"base",label,"m/s" if i<2 else "rad/s",
+               [],-scale,scale,"base_velocity")
+    for i,n in enumerate(TORSO):
+        append(n,"torso","J"+str(i+1),"°",[NAMES.index(n)],
+               *[math.degrees(x) for x in TL[i]],"angle")
+    for side in ("left","right"):
+        group=side+"_arm"
+        for i in range(7):
+            n=group+"_joint"+str(i+1)
+            lim=AL[i] if i!=1 else ((-.1745,3.1416) if side=="left" else (-3.1416,.1745))
+            append(n,group,"J"+str(i+1),"°",[NAMES.index(n)],
+                   *[math.degrees(x) for x in lim],"angle")
+        ns=[NAMES.index(side+"_gripper_finger_joint"+str(i)) for i in (1,2)]
+        append(side+"_gripper",group,"夹爪","mm",ns,0.,50.,"finger_target")
+    assert len(result)==23
+    return result
+
+def _xyz(text, default):
+    v=[float(x) for x in (text or default).split()]
+    if len(v)!=3 or not all(math.isfinite(x) for x in v):
+        raise ValueError("invalid URDF vector")
+    return v
+
+@lru_cache(maxsize=2)
+def _pose_model(path, mtime_ns, size):
+    raw=Path(path).read_bytes()
+    root=ET.fromstring(raw)
+    joints={j.attrib["name"]:j for j in root.findall("joint")}
+    by_child={j.find("child").attrib["link"]:j for j in joints.values()}
+    needed=set()
+    for name in TORSO+ARMS+FINGERS:
+        if name not in joints:
+            raise ValueError("URDF missing "+name)
+        j=joints[name]
+        seen=set()
+        while j is not None:
+            n=j.attrib["name"]
+            if n in seen:raise ValueError("URDF cycle")
+            seen.add(n);needed.add(n)
+            j=by_child.get(j.find("parent").attrib["link"])
+    records=[]
+    for n in sorted(needed):
+        j=joints[n];kind=j.attrib["type"]
+        if kind not in ("fixed","revolute","continuous","prismatic"):
+            raise ValueError("unsupported moving joint "+n)
+        if kind!="fixed" and n not in NAMES:
+            raise ValueError("unmapped moving joint "+n)
+        origin=j.find("origin");axis=j.find("axis")
+        a=_xyz(axis.get("xyz") if axis is not None else None,"1 0 0")
+        if kind!="fixed":
+            norm=math.sqrt(sum(v*v for v in a))
+            if norm<1e-12:raise ValueError("invalid joint axis")
+            a=[v/norm for v in a]
+        records.append(dict(name=n,kind=kind,parent=j.find("parent").attrib["link"],
+            child=j.find("child").attrib["link"],
+            xyz=_xyz(origin.get("xyz") if origin is not None else None,"0 0 0"),
+            rpy=_xyz(origin.get("rpy") if origin is not None else None,"0 0 0"),
+            axis=a,index=NAMES.index(n) if n in NAMES and n not in BASE else -1))
+    roots={j["parent"] for j in records}-{j["child"] for j in records}
+    if len(roots)!=1:raise ValueError("unexpected URDF roots")
+    known=set(roots);ordered=[]
+    while records:
+        ready=[j for j in records if j["parent"] in known]
+        if not ready:raise ValueError("disconnected URDF")
+        for j in ready:
+            known.add(j["child"]);ordered.append(j);records.remove(j)
+    return dict(root=next(iter(roots)),joints=ordered,sha256=hashlib.sha256(raw).hexdigest(),
+                frame="robot_base_local",source="actual R1Pro URDF")
+
+def _matrix(v,n):
+    return isinstance(v,list) and bool(v) and all(isinstance(row,list) and len(row)==n
+        and all(type(x) in (int,float) and math.isfinite(x) for x in row) for row in v)
+
+def attach(data,row):
+    if not data.get("available"):return data
+    c=data.get("curves") or {};summary=data.get("summary") or {}
+    actions=c.get("applied_physical_action");q=c.get("joint_positions")
+    stage=bool(row.get("unit_id"))
+    full=data.get("scope")=="full_task" and bool((data.get("identity") or {}).get("motion_sha256"))
+    if not (stage or full) or not _matrix(actions,23):return data
+    mapping=summary.get("joint_mapping")
+    exact=isinstance(mapping,list) and [j.get("name") for j in mapping]==list(NAMES)
+    if mapping is not None and not exact:
+        data["r1pro_control_error"]="本回合实际关节顺序与固定 R1Pro 拓扑不一致，拒绝套用映射。"
+        return data
+    state_ok=_matrix(q,28) and (exact or stage)
+    result=dict(controls=layout(),state_names=list(NAMES) if state_ok else None,
+       provenance="runtime_joint_names" if exact else "fixed_r1pro_benchmark_topology",
+       state_available=state_ok,
+       note="历史阶段回合按已核实的固定 R1Pro 拓扑映射，不是逐回合运行时关节名称回执。" if stage and not exact else "")
+    if state_ok:
+        try:
+            stat=ASSET.stat();result["pose_model"]=_pose_model(str(ASSET),stat.st_mtime_ns,stat.st_size)
+        except (OSError,ValueError,KeyError,AttributeError,ET.ParseError) as exc:
+            result["pose_error"]="URDF 姿态不可用："+str(exc)
+    data["r1pro_control"]=result
+    return data
```
