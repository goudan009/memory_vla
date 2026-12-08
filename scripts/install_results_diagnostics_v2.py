"""Cloud-authored narrow results diagnostics patch. Dry run by default.

Preserves dirty local worktree and existing approved result layout. No GPU,
replay, service restart, score changes, or invented grasp reference.
"""
import argparse
import ast
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MARK="results-diagnostics-v2-20261208"

BACKEND=r'''
"""Recover recorded spatial evidence only from the already bound terminal trace."""
import json
import math
import hashlib

def vector(v,n):
    if not isinstance(v,list) or len(v)!=n or any(type(x) not in (float,int) or not math.isfinite(x) for x in v):
        return None
    return v

def recover_spatial(trace,identity,ticks,steps):
    raw=trace.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=identity["trace_sha256"]:
        raise ValueError("spatial trace hash changed")
    rows=[json.loads(s) for s in raw.splitlines() if s.strip()]
    records=[r for r in rows if r.get("event") in ("restored","step")]
    if [r.get("control_tick") for r in records]!=list(range(steps+1)):
        raise ValueError("spatial trace ticks differ")
    if any(r.get("physical_state",{}).get("frame")!=i for i,r in enumerate(records)):
        raise ValueError("spatial state frame differs")
    if any(type(t) is not int or not 0<=t<=steps for t in ticks):
        raise ValueError("invalid spatial display tick")
    bag=[vector(r["physical_state"].get("object_poses",{}).get("bag",{}).get("position"),3) for r in records]
    base=[vector(r["physical_state"].get("robot_pose",{}).get("position"),3) for r in records]
    out={"reference":"recorded bag object origin; not a demonstrated grasp pose",
         "ticks":ticks,"arms":{}}
    for name,series in (("bag_world_m",bag),("base_world_m",base)):
        if series[0] is not None and any(v is not None for v in series):
            out[name]=[series[t] for t in ticks]
            out[name.replace("world_m","displacement_m")]=[
                math.dist(series[t],series[0]) if series[t] is not None else None for t in ticks]
    for arm in ("left","right"):
        samples=[]
        for i,r in enumerate(records):
            g=r.get("grasp_kinematics") or {}
            if g.get("reference")!="bag object origin, not a demonstrated grasp contact target" or g.get("robot_axes")!="base frame: +x forward, +y left, +z up":
                samples.append(None);continue
            a=(g.get("arms") or {}).get(arm) or {}
            p=vector(a.get("eef_world_m"),3)
            err=vector(a.get("eef_minus_bag_robot_m"),3)
            if p is None or err is None or bag[i] is None:
                samples.append(None);continue
            dist=math.dist(p,bag[i])
            if not math.isclose(math.sqrt(sum(v*v for v in err)),dist,abs_tol=1e-4,rel_tol=1e-4):
                samples.append(None);continue
            samples.append(dict(distance_m=dist,base_error_m=err,eef_world_m=p))
        good=[(i,v) for i,v in enumerate(samples) if v is not None]
        if not good:continue
        nearest=min(good,key=lambda x:x[1]["distance_m"])
        out["arms"][arm]=dict(
            distance_m=[samples[t]["distance_m"] if samples[t] else None for t in ticks],
            base_error_m=[samples[t]["base_error_m"] if samples[t] else None for t in ticks],
            eef_world_m=[samples[t]["eef_world_m"] if samples[t] else None for t in ticks],
            valid_samples=len(good),total_samples=len(samples),
            nearest_tick=nearest[0],min_distance_m=nearest[1]["distance_m"],
            final_distance_m=samples[-1]["distance_m"] if samples[-1] else None)
    return out

def attach_spatial(data,directory,row,terminal):
    if not data.get("available") or data.get("scope")=="full_task":return data
    try:
        binding=terminal(directory,row)
        if binding is None:return data
        trace,_,identity=binding
        if identity!=data.get("identity"):raise ValueError("episode identity changed")
        data["recorded_spatial"]=recover_spatial(trace,identity,data["curves"]["control_tick"],data["summary"]["control_steps"])
    except (ValueError,TypeError,KeyError,OSError,OverflowError) as exc:
        data["recorded_spatial_error"]=str(exc)
    return data
'''

JS=r'''
  // results-diagnostics-v2-20261208: actual recorded spatial evidence, no guessed TCP.
  function diagRecordedSpatial(body,data,s,draw){
    const p=data.recorded_spatial;
    if(!p||!Array.isArray(p.ticks)){
      diagEmpty(body,data.recorded_spatial_error?'历史空间记录未通过核验：'+data.recorded_spatial_error:'本回合没有可恢复的目标/末端时序；需要评估采集。');
      return;
    }
    const arms=Object.keys(p.arms||{}).filter(k=>['left','right'].includes(k));
    if(arms.length){
      if(!arms.includes(s.spatialArm))s.spatialArm=arms.includes('right')?'right':arms[0];
      diagSwitch(body,arms.map(k=>[k,k==='right'?'右末端':'左末端']),s.spatialArm,v=>{s.spatialArm=v;draw();},'末端选择');
      const a=p.arms[s.spatialArm];
      diagFactRow(body,[['最近',diagnosticNumber(a.min_distance_m,100)+' cm'],['最近步','Step '+a.nearest_tick],['终态',diagFinite(a.final_distance_m)?diagnosticNumber(a.final_distance_m,100)+' cm':null],['有效记录',a.valid_samples+'/'+a.total_samples]]);
      diagLine(body,'末端到袋子原点距离（cm）',p.ticks,a.distance_m,100,s.tick);
      const axes=['X 前/后','Y 左/右','Z 上/下'];
      for(let j=0;j<3;j++)diagLine(body,'底盘坐标 '+axes[j]+' 相对偏差（cm）',p.ticks,a.base_error_m.map(v=>v?.[j]),100,s.tick);
      body.append(diagnosticNode('div','偏差 = 实测末端 − 袋子原点；+Y 为机器人左侧。不是成功示教抓取位姿误差。','diag-question'));
    }else diagEmpty(body,'历史回合没有直接记录末端到目标的几何关系；下面只显示已记录的位移。');
    if(Array.isArray(p.bag_displacement_m))diagLine(body,'袋子相对初始位置的位移（cm）',p.ticks,p.bag_displacement_m,100,s.tick);
    if(Array.isArray(p.base_displacement_m))diagLine(body,'底盘相对初始位置的位移（cm）',p.ticks,p.base_displacement_m,100,s.tick);
  }
  function diagSelectedVelocity(body,data,s,meta){
    const c=data.curves||{},q=c.joint_velocities,t=c.control_tick;
    if(!Array.isArray(q)||!Array.isArray(t)||q.length!==t.length||!meta.state_indices?.length)return;
    if(!['angle','finger_target'].includes(meta.kind))return;
    const factor=meta.kind==='angle'?180/Math.PI:1000,unit=meta.kind==='angle'?'°/s':'mm/s';
    meta.state_indices.forEach((j,i)=>{
      const v=q.map(row=>row?.[j]);
      if(diagLine(body,(meta.kind==='finger_target'?'实测手指 '+(i+1):'实测关节')+' 速度（'+unit+'）',t,v,factor,s.tick)){
        const finite=v.filter(diagFinite).map(x=>x*factor);
        diagFactRow(body,[['峰值',Math.max(...finite.map(Math.abs)).toFixed(2)+' '+unit]]);
      }
    });
    body.append(diagnosticNode('div','速度采用回合局部范围，便于观察波动；上方位置/指令仍使用固定物理纵轴。','diag-key'));
  }
'''

def once(s,old,new):
    if s.count(old)!=1:raise ValueError("anchor mismatch: "+old[:140])
    return s.replace(old,new,1)

def transform(html,backend):
    if MARK in html:raise ValueError("patch already installed")
    html=once(html,"  function diagBehavior(body,data,s,draw){",JS+"\n  function diagBehavior(body,data,s,draw){")
    old="}else diagEmpty(body,'本回合缺少经验证的操作对象与参考位姿绑定；不能计算定位误差或纠错趋势。');"
    html=once(html,old,"}else diagRecordedSpatial(body,data,s,draw);")
    html=once(html,"    s.updateR1Pro();\n  }","    s.updateR1Pro();\n    diagSelectedVelocity(body,data,s,m);\n  }")
    html=once(html,"if(!ticks.length){diagEmpty(body,'视觉关注未采集');return;}",
       "if(!ticks.length){diagEmpty(body,'本回合没有已发布的视觉注意力采样。历史录像不包含网络权重；原生模型须另采原生注意力，不能用 V0.1 结构热图代替。');return;}")
    html=once(html,"if(!old.length){diagEmpty(body,'本回合没有已绑定的模块诊断或物理动作配对证据');return;}",
       "if(!old.length){diagEmpty(body,'本回合未发布网络内部证据。控制动作日志不等于动作专家输出；须采集与同次观测、同次推理绑定的证据。');return;}")
    backend=once(backend,"    return attach(_read_without_r1pro_view(directory,row),row)",
        "    from .recorded_spatial import attach_spatial\n    data=attach(_read_without_r1pro_view(directory,row),row)\n    return attach_spatial(data,directory,row,_terminal)")
    ast.parse(BACKEND);ast.parse(backend)
    return html,backend

def selftest():
    import types
    m=types.ModuleType("recorded_spatial_test");exec(BACKEND,m.__dict__)
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as td:
        p=Path(td)/"trace.jsonl"
        rows=[]
        for i in range(3):
            e=[0.,.2-i*.1,0.]
            rows.append(dict(event="restored" if i==0 else "step",control_tick=i,
                physical_state=dict(frame=i,robot_pose=dict(position=[0.,0.,0.]),object_poses=dict(bag=dict(position=[0.,0.,0.]))),
                grasp_kinematics=dict(reference="bag object origin, not a demonstrated grasp contact target",
                    robot_axes="base frame: +x forward, +y left, +z up",arms=dict(right=dict(eef_world_m=e,eef_minus_bag_robot_m=e)))))
        raw="\n".join(json.dumps(r) for r in rows).encode();p.write_bytes(raw)
        out=m.recover_spatial(p,dict(trace_sha256=hashlib.sha256(raw).hexdigest()),[0,2],2)
        assert out["arms"]["right"]["nearest_tick"]==2
        assert out["arms"]["right"]["valid_samples"]==3
        assert out["arms"]["right"]["distance_m"]==[.2,0.]
        try:m.recover_spatial(p,dict(trace_sha256="bad"),[0,2],2)
        except ValueError:pass
        else:raise AssertionError("hash mismatch accepted")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply",action="store_true")
    p.add_argument("--expect-viewer-sha",required=True)
    p.add_argument("--expect-backend-sha",required=True)
    a=p.parse_args();selftest()
    viewer=ROOT/"workbench/ui/result_viewer.html"
    backend=ROOT/"workbench/artifacts/episode_diagnostics.py"
    module=backend.with_name("recorded_spatial.py")
    original=[viewer.read_bytes(),backend.read_bytes()]
    if [hashlib.sha256(x).hexdigest() for x in original]!=[a.expect_viewer_sha,a.expect_backend_sha]:
        raise ValueError("local sources changed")
    if module.exists():raise ValueError("module already exists")
    html,py=transform(*(x.decode("utf-8") for x in original))
    with tempfile.TemporaryDirectory() as td:
        for i,js in enumerate(re.findall(r'<script(?:\s[^>]*)?>([\s\S]*?)</script>',html)):
            if not js.strip():continue
            f=Path(td)/f"{i}.js";f.write_text(js);subprocess.run(["node","--check",str(f)],check=True)
    print("spatial selftest and source validation passed")
    if a.apply:
        if [viewer.read_bytes(),backend.read_bytes()]!=original:raise ValueError("sources changed during validation")
        with module.open("x",encoding="utf-8") as f:f.write(BACKEND)
        backend.write_text(py,encoding="utf-8")
        viewer.write_text(html,encoding="utf-8")
        print("applied exact patch; live acceptance required")
    else:print("dry-run, no files changed")

if __name__=="__main__":main()
