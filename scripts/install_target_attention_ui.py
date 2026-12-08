"""Narrow UI/API attachment for target_mask_publish.py, after spatial v2.

No model calls. Require exact local anchors and input file hashes.
"""
import argparse, ast, hashlib, re, subprocess, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MARK="target-attention-ui-v1-20261208"
JS=r'''
  // target-attention-ui-v1-20261208
  function diagTargetSample(data,tick){
    return (data.target_attention||[]).find(v=>v.control_tick===tick);
  }
  function diagTargetEvidence(body,data,s,draw,tick){
    const sample=diagTargetSample(data,tick);
    if(!sample)return;
    const group=s.query,kind=s.mode==='semantic'?'semantic_weight':'fused_weight';
    const rows=sample.rows.filter(r=>r.group===group&&r.kind===kind&&r.head==='mean');
    if(!rows.length)return;
    const host=diagChart(body,'目标关注 · 实例真值');
    host.append(diagnosticNode('div','采样 Step '+tick+' · 共 '+data.target_attention.length+' 帧；仅早期采样，不代表整个回合。','diag-key'));
    for(const r of rows){
      const name=diagNames[r.camera]||r.camera;
      const row=diagnosticNode('div',null,'diag-target-row');
      const heading=diagnosticNode('div',null,'diag-inline-facts');
      heading.append(diagnosticNode('strong',name));
      if(!r.target_visible)heading.append(diagnosticNode('span','目标不可见（不计零）'));
      else if(!r.active||!diagFinite(r.target_mass))heading.append(diagnosticNode('span','注意力无有效值'));
      else {
        heading.append(diagnosticNode('span','目标权重 '+(r.target_mass*100).toFixed(2)+'%'));
        if(diagFinite(r.enrichment))heading.append(diagnosticNode('span','富集 '+r.enrichment.toFixed(2)+'×'));
        if(diagFinite(r.peak_hit))heading.append(diagnosticNode('span','峰值命中 '+(r.peak_hit*100).toFixed(0)+'%'));
      }
      row.append(heading);
      if(r.target_visible&&r.active&&diagFinite(r.enrichment)){
        const el=diagSvg(row,'目标富集度与均匀注意力基准',420,28),max=Math.max(2,r.enrichment),left=8,right=412,x=v=>left+(right-left)*v/max;
        el.add('rect',{x:left,y:4,width:right-left,height:8,rx:2,fill:'#dce4ef'});
        el.add('rect',{x:left,y:4,width:x(r.enrichment)-left,height:8,rx:2,fill:'#5384bc'});
        el.add('line',{x1:x(1),x2:x(1),y1:1,y2:15,stroke:'currentColor','stroke-width':1.5});
        el.add('text',{x:x(1),y:25,'text-anchor':'middle','font-size':9,fill:'currentColor'},'1× 均匀');
      }
      host.append(row);
    }
    const control=diagnosticNode('details',null,'diag-advanced');
    control.open=s.targetMasksOpen===true;control.addEventListener('toggle',()=>{if(control.isConnected)s.targetMasksOpen=control.open;});
    control.append(diagnosticNode('summary','查看同次观测目标掩码'));
    const grid=diagnosticNode('div',null,'diag-camera-grid');
    for(const k of diagCameras)if(sample.masks[k])diagImage(grid,sample.masks[k],(diagNames[k]||k)+' · 真值掩码',s);
    control.append(grid);host.append(control);
    host.append(diagnosticNode('div','目标权重为相机内归一化权重；富集度=目标权重/同相机均匀基准。不是因果归因，也不是原生 DiT。','diag-key'));
  }
  function diagPilotChunk(body,data,s,draw,tick){
    const sample=diagTargetSample(data,tick),view=data.r1pro_control;
    const chunk=sample?.decoded_chunk;
    if(!Array.isArray(chunk)||!chunk.length||!view?.controls?.length)return;
    const choices=view.controls.filter(m=>m.group===s.poseNetworkGroup||m.id===s.poseNetworkGroup);
    if(!choices.length)return;
    if(!choices.some(m=>m.id===s.pilotChunkId))s.pilotChunkId=choices[0].id;
    const host=diagChart(body,'真实解码 Action Chunk · Step '+tick);
    diagSwitch(host,choices.map(m=>[m.id,m.label]),s.pilotChunkId,v=>{s.pilotChunkId=v;draw();},'Chunk 控制对象');
    const m=choices.find(m=>m.id===s.pilotChunkId);
    const angle=m.kind==='angle',lo=angle?m.lower:-1,hi=angle?m.upper:1;
    const values=chunk.map(row=>angle?row[m.index]*180/Math.PI:row[m.index]);
    if(!values.every(diagFinite)||!diagFinite(lo)||!diagFinite(hi)||hi<=lo)return;
    const {add}=diagSvg(host,'真实解码控制序列',420,130),left=46,right=410,top=12,bottom=101;
    const x=i=>left+(values.length===1?.5:i/(values.length-1))*(right-left);
    const y=v=>bottom-(Math.max(lo,Math.min(hi,v))-lo)/(hi-lo)*(bottom-top);
    for(let i=0;i<5;i++){
      const v=lo+(hi-lo)*i/4,yy=y(v);
      add('line',{x1:left,x2:right,y1:yy,y2:yy,stroke:'currentColor','stroke-opacity':.12});
      add('text',{x:left-5,y:yy+3,'text-anchor':'end','font-size':9,fill:'currentColor'},Number(v.toPrecision(4)));
    }
    add('polyline',{points:values.map((v,i)=>x(i)+','+y(v)).join(' '),fill:'none',stroke:'#3979c9','stroke-width':1.8});
    values.forEach((v,i)=>{if(v<lo||v>hi){
      const c=add('circle',{cx:x(i),cy:y(v),r:2.8,fill:'#b66c68'});
      const title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent='Chunk '+i+': '+v; c.append(title);
    }});
    for(const i of [...new Set([0,Math.round((values.length-1)/2),values.length-1])])
      add('text',{x:x(i),y:116,'text-anchor':i===0?'start':i===values.length-1?'end':'middle','font-size':9,fill:'currentColor'},i);
    host.append(diagnosticNode('div',(angle?'角度（°）':'原始控制器归一化指令')+' · 横轴为 Chunk 内动作索引，不是仿真控制步；边界点保留原值。','diag-key'));
    host.append(diagnosticNode('div','同次原生调用的实际解码输出，非实测轨迹。尚无同观测同噪声的开关配对，不能判定修正导致的动作变化。','diag-key'));
  }
'''
def once(s,a,b):
    if s.count(a)!=1:raise ValueError("anchor mismatch: "+a[:150])
    return s.replace(a,b,1)
def transform(html,py):
    if MARK in html:raise ValueError("already installed")
    html=once(html,"  function diagVisual(body,data,s,draw){",JS+"\n  function diagVisual(body,data,s,draw){")
    html=once(html,"      const help=diagnosticNode('details',null,'diag-advanced');help.open=s.visualHelp===true;",
        "      diagTargetEvidence(body,data,s,draw,frameTick);\n      const help=diagnosticNode('details',null,'diag-advanced');help.open=s.visualHelp===true;")
    html=once(html,"目标掩码未发布。左右末端对应 link7。","目标区域统计只在同次实例掩码已绑定时显示。左右末端对应 link7。")
    html=once(html,"    const group=s.poseNetworkGroup,effective=p.network.effective_delta[group],base=p.network.native_velocity[group];",
        "    diagPilotChunk(body,data,s,draw,p.control_tick);\n    const group=s.poseNetworkGroup,effective=p.network.effective_delta[group],base=p.network.native_velocity[group];")
    py=once(py,"    return attach_spatial(data,directory,row,_terminal)",
        "    from .target_mask_publish import read_target\n    return read_target(attach_spatial(data,directory,row,_terminal),directory,row)")
    ast.parse(py)
    return html,py
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--apply",action="store_true")
    p.add_argument("--expect-viewer-sha",required=True)
    p.add_argument("--expect-backend-sha",required=True)
    a=p.parse_args()
    paths=[ROOT/"workbench/ui/result_viewer.html",ROOT/"workbench/artifacts/episode_diagnostics.py"]
    original=[v.read_bytes() for v in paths]
    if [hashlib.sha256(v).hexdigest() for v in original]!=[a.expect_viewer_sha,a.expect_backend_sha]:raise ValueError("source hashes changed")
    html,py=transform(*(v.decode("utf-8") for v in original))
    with tempfile.TemporaryDirectory() as td:
        for i,js in enumerate(re.findall(r'<script(?:\s[^>]*)?>([\s\S]*?)</script>',html)):
            if js.strip():
                f=Path(td)/f"{i}.js";f.write_text(js);subprocess.run(["node","--check",str(f)],check=True)
    print("source validation passed")
    if a.apply:
        if [v.read_bytes() for v in paths]!=original:raise ValueError("source changed during validation")
        for path,s in zip(paths,(html,py)):path.write_text(s,encoding="utf-8")
        print("applied; live API/browser verification required")
if __name__=="__main__":main()
