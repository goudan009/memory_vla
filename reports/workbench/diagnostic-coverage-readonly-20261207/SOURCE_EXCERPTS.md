# 云端补丁参考：现有源码最小摘录

本文件只是现有源码摘录，未写或应用补丁。除特别标注949 SHA者，行号均来自本轮磁盘/实际8765 HTML版本。

## A. L1 空间数据没有接入

`workbench/artifacts/episode_diagnostics.py:387 read`，关键 :397：

```python
data=analyze(trace,control_hz=manifest.get("control_hz") if manifest else None)
```

该调用未提供 reference，也未读取既有几何 NPZ。:417–421 仅从成功参考分析结果复制几何字段：

```python
geometry=curves.get("grasp_reference")
if isinstance(geometry,list) and len(geometry)==n:
    sampled["grasp_distance_m"]=[geometry[i]["distance_m"] if geometry[i] is not None else None for i in indices]
```

`benchmarks/b1k2026/evaluation/behavior_diagnostics.py:90 reference_distances`，:97–100：

```python
if reference is None:
    return None
if reference.get("schema")!="task40-grasp-reference-v1" or reference.get("source")!="successful_train_demos":
    raise ValueError("unverified grasp reference schema/source")
```

`workbench/ui/result_viewer.html:4764 diagBehavior` 空间分支：

```javascript
if(s.behaviorView==='spatial'){
  if(diagLine(body,'到有效操作参考位姿的距离（cm）',c.control_tick,c.grasp_distance_m,100,s.tick)){
```

既有可复用真实测量：`benchmarks/b1k2026/evaluation/stage_native.py:11 grasp_kinematics`，:25–30：

```python
arms[str(arm)] = dict(eef_world_m=position, eef_minus_bag_world_m=error,
    eef_minus_bag_robot_m=[sum(rotation[j][i]*error[j] for j in range(3)) for i in range(3)],
    distance_to_bag_origin_m=math.sqrt(sum(v*v for v in error)),
    gripper_joint_positions=[joints[i] for i in indices])
return dict(reference='bag object origin, not a demonstrated grasp contact target',
            robot_axes='base frame: +x forward, +y left, +z up', arms=arms)
```

`Output/B1k2026/engineering/workbench-reliability/spatial-lambda-geometry.py:26–53` 是既有身份绑定/校准重建器；:41–43：

```python
xyz=np.array([r[0] for r in poses]);rot=np.array([r[1] for r in poses]);distance=np.linalg.norm(xyz,axis=1)
arrays.update({arm+'_object_from_grasp_xyz_m':xyz,arm+'_object_from_grasp_rotation':rot,
 arm+'_distance_to_bag_origin_m':distance,arm+'_eef_validation_error_m':np.array(errors)})
```

这些袋原点距离不能直接替代上面的成功参考距离。

## B. L2 结构化发布缺口，已有读入和旧图 fallback

`workbench/ui/result_viewer.html:4602 diagVisual`：

```javascript
const structured=data.presentation||[],legacy=(data.frames||[]).filter(f=>f.kind==='attention');
const ticks=[...new Set([...structured.map(f=>f.control_tick),...legacy.map(f=>f.control_tick)])].sort((a,b)=>a-b);
```

:4608 判定结构化项，:4618–4621 正式三相机成对渲染：

```javascript
for(const k of diagCameras){
  const pair=diagnosticNode('div',null,'diag-camera-pair');grid.append(pair);
  diagImage(pair,p.original[k],diagNames[k]+' · 原图',s);
  if(current)diagImage(pair,ids[k],s.mode==='semantic'?'语义注意力':'融合注意力',s);
}
```

:4628–4637 是旧合成图 fallback。目前10回合 `presentation=[]`，所以只走它，不能从此推断新版控件根本不存在。

`workbench/artifacts/diagnostic_presentation.py:47 render_capture` 从真实 capture/raw 生成图；:115 `publish_verified_capture` 是已有发布器；:134 需同tick认证图，:169–185 检查并发变化、保留原manifest、原子替换。只可在独立绑定与兼容验收后复用，本轮未执行。

## C. L3 现有数组写入端与缺失读取契约

`benchmarks/b1k2026/evaluation/spatial_ablation.py:133 install` 内 paired 请求分支，:174–182：

```python
ident=dict(identity,checkpoint_sha256=checkpoint_sha,observation_sha256=observation_sha(obs),
           protocol='v102-residual-paired-v1',kind='direct_websocket_diagnostic_request')
np.savez_compressed(root_pair/'raw_observation.npz',**obs)
arrays={}
for label,result in results.items():
    arrays[label+'_first_action']=result['action']
    for i,chunk in enumerate(result['chunks']):arrays[f'{label}_physical_chunk{i}']=chunk
    for i,noise in enumerate(result['noise']):arrays[f'{label}_initial_noise{i}']=noise
np.savez_compressed(root_pair/'physical_chunks.npz',**arrays)
```

该 identity 是独立请求，不能凭 source_episode_id 转为闭环决策。真实缺绑定字段和不同obsSHA见 `physical-pairs.json`。

`workbench/artifacts/diagnostic_presentation.py:87–93` 只生成归一化残差 RMS：

```python
for kind,key in (("raw_delta","flow_delta"),("effective_delta","flow_effective_delta"),("native_velocity","flow_base_velocity")):
    arr=np.asarray(cap[key],dtype=np.float64)
    # ... validate actual FM shape ...
    network[kind]={k:np.sqrt(np.mean(arr[...,lo:hi]**2,axis=(1,2,3))).tolist()
                   for k,(lo,hi) in GROUPS.items()}
```

`workbench/artifacts/episode_diagnostics.py:141 _presentation`，:186只接受以上三类矩阵，:197只返回 `control_tick, original, queries, network`，没有physicalpair契约。

`workbench/ui/result_viewer.html:4640 diagNetwork`：

```javascript
const frames=(data.presentation||[]).filter(f=>f.network);
if(!frames.length){
  const old=(data.frames||[]).filter(f=>f.kind==='residual');
  if(!old.length){diagEmpty(body,'本回合没有已绑定的模块诊断或物理动作配对证据');return;}
```

:4655 明确配对未绑定；:4656 高级矩阵默认收起；:4660–4662 只选/绘制归一化残差，未读 `physical_chunks`。

## D. 949c5057 的历史回归门控（以下行号属于该提交，非当前磁盘）

`git show 949c5057:workbench/ui/result_viewer.html`，`diagBehavior:4783–4788`：

```javascript
const jm=Array.isArray(summary.joint_mapping)?summary.joint_mapping:[];
const am=Array.isArray(summary.action_mapping)?summary.action_mapping:[];
const jointReady=jm.length>0&&jm.length===c.joint_positions?.[0]?.length;
const actionReady=am.length>0&&am.length===c.applied_physical_action?.[0]?.length;
const motionChoices=[['position','关节位置'],['velocity','关节速度'],['action','执行指令']].filter(([k])=>k==='action'?actionReady:k==='position'?jointReady:jointReady&&Array.isArray(c.joint_velocities));
if(!motionChoices.length){diagEmpty(body,'该回合的机器人关节名称与控制定义尚未绑定。保留原始数据，不显示无法识别的数字序号。');return;}
```

同文件 `diagMotionVariation:4726–4727`：

```javascript
const count=m.channel_count,end=data.summary?.control_steps,mapping=data.summary?.joint_mapping;
if(!Array.isArray(mapping)||mapping.length!==count)return;
```

`git show 949c5057:workbench/artifacts/episode_diagnostics.py`，`_full_episode:383–390`：

```python
if extra.get("common_motion"):
    try:
        curves,variation,layout,mapping=_read_common_motion(result_path.parent.parent,native,extra["common_motion"])
        summary["physical_joint_count"]=layout[1]
        if mapping is not None:summary["joint_mapping"]=mapping
        # Generic channel indices only: the raw command and measured joint
        # layout are separate unless verified metadata is published.
        summary["physical_action_groups"]={"native":dict(indices=list(range(layout[0])))}
```

mapping 仅来自完整任务 common_motion；阶段 `read:401` 仍没有绑定 joint_mapping/action_mapping。此处也未产出 action_mapping。先由云端修复真实绑定/历史兼容，再做候选部署验收；本轮不改这些门控、不伪造名称或单位。
