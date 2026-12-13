"""Render a fixed, provenance-preserving comparison from native evaluation receipts."""
from __future__ import annotations
import hashlib
import json
import re
from html import escape
from workbench.artifacts.research_reports import now

FIELDS=("task_id","evaluation_capture","evaluation_stage_ids","evaluation_condition",
        "evaluation_budget_steps","control_mode")
async def evaluation_snapshot(control,job_ids):
    if not isinstance(job_ids,list) or not 1<=len(job_ids)<=4 or len(set(job_ids))!=len(job_ids):
        raise ValueError("select 1–4 distinct evaluation job IDs")
    if any(not isinstance(x,str) or not re.fullmatch(r"[a-zA-Z0-9_-]{6,80}",x) for x in job_ids):
        raise ValueError("invalid job identity")
    rows=[]
    for jid in job_ids:
        r=await control.detail("evaluation",jid)
        j=r.get("job") if isinstance(r,dict) and r.get("ok") is True else None
        if not isinstance(j,dict) or j.get("id")!=jid or j.get("state") not in ("complete","completed"):
            raise ValueError("only exact completed evaluations can be frozen")
        m=j.get("metrics") or {}
        n,k=m.get("episodes_valid"),m.get("episodes_successful")
        if type(n) is not int or type(k) is not int or n<=0 or not 0<=k<=n:
            raise ValueError("missing valid native success metrics")
        episodes=j.get("episodes")
        if not isinstance(episodes,list): raise ValueError("missing episode records")
        valid=[e for e in episodes if e.get("valid") is True]
        seeds=[e.get("seed") for e in valid]
        if len(valid)!=n or any(type(s) is not int for s in seeds) or len(set(seeds))!=n:
            raise ValueError("episode counts or seeds are incomplete")
        if any(type(e.get("sequence_success")) is not bool for e in valid) or sum(e["sequence_success"] for e in valid)!=k:
            raise ValueError("episode success counts do not match summary")
        identity=j.get("checkpoint_sha256")
        if not isinstance(identity,str) or not re.fullmatch("[a-f0-9]{64}",identity):
            raise ValueError("unverified checkpoint identity")
        condition={f:j.get(f) for f in FIELDS}
        condition["protocol"]=m.get("protocol")
        condition["seeds"]=sorted(seeds)
        # Full task and stage scopes cannot be mixed.
        if len(job_ids)>1 and (not condition["protocol"] or not condition["task_id"] or
                               not condition["evaluation_capture"] or not condition["evaluation_budget_steps"]
                               or not condition["control_mode"]):
            raise ValueError("comparison protocol metadata is incomplete")
        checkpoint=str(j.get("checkpoint") or "")
        v=re.search(r"/v(\d)(\d+)/train(\d+)/step(\d+)",checkpoint,re.I)
        label=f"V{v[1]}.{v[2]} Train{v[3]} · {int(v[4])//1000}k" if v else str(j.get("name") or jid)[:55]
        rows.append({"job_id":jid,"checkpoint_sha256":identity,"label":label,
                     "purpose":str(j.get("evaluation_purpose") or "完整任务"),"success":k,"valid":n,
                     "condition":condition,"episodes":[{"seed":e["seed"],"success":e["sequence_success"],"steps":e.get("steps")} for e in valid]})
    if any(row["condition"]!=rows[0]["condition"] for row in rows[1:]):
        raise ValueError("comparison conditions differ (task/stage, capture, budget, mode, protocol or seeds)")
    snapshot={"type":"native_evaluation_snapshot","captured_at":now(),"rows":rows}
    snapshot["sha256"]=hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    return snapshot

def make_page(snapshot):
    rows=snapshot["rows"]
    title="闭环评估结果"
    purpose=escape(rows[0]["purpose"])
    parts=['<svg xmlns="http://www.w3.org/2000/svg" class="approved-svg" viewBox="0 0 480 270" width="1280" height="720" font-family="Microsoft YaHei,Noto Sans CJK SC,Arial,sans-serif">']
    def rect(x,y,w,h,fill,stroke="none"):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width=".65"/>')
    def text(x,y,t,fs=10,c="#214569",anchor="start",bold=False):
        parts.append(f'<text x="{x}" y="{y}" font-size="{fs}" fill="{c}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(str(t))}</text>')
    rect(0,0,480,270,"white")
    text(9,24,"实验结果",20,"#00468c",bold=True)
    text(471,23,"— "+rows[0]["purpose"]+" —",13,"#507f32","end",True)
    rect(8,31,464,1.2,"#00468c")
    rect(9,41,462,146,"white","#a6bbd5");rect(9,41,462,17,"#edf3fa")
    text(240,53,"真实闭环成功率 / 同条件配对",10,"#214569","middle",True)
    for i,row in enumerate(rows):
        y=75+i*26
        text(17,y+8,row["label"],9.5)
        rect(176,y,240,12,"#edf2f8")
        rect(176,y,240*row["success"]/row["valid"],12,"#537fac")
        text(460,y+10,f'{row["success"]}/{row["valid"]}',11,"#174b86","end",True)
    condition=rows[0]["condition"]
    text(17,181,f'协议: {condition["protocol"] or "未记录"} · 步数预算: {condition["evaluation_budget_steps"] or "未记录"}',8)
    rect(9,193,462,38,"#f6f8fc","#a6bbd5")
    text(17,205,"来源（固定快照，不随实验更新）",9.5,"#174b86",bold=True)
    text(17,218," / ".join(r["job_id"] for r in rows),9)
    rect(9,239,462,20,"#e3edf8")
    text(240,252,"阶段成功率与完整任务成功率不可混用",10.5,"#174b86","middle",True)
    parts.append("</svg>")
    notes="数据直接来自已完成的原生评估；快照哈希："+snapshot["sha256"]+"。仅比较一致协议、任务、阶段、种子和预算。"
    return '<section class="slide" data-title="'+title+'" data-notes="'+escape(notes,quote=True)+'">'+''.join(parts)+'</section>'

async def insert_snapshot(store,control,report_id,expected_revision,page,job_ids):
    snapshot=await evaluation_snapshot(control,job_ids)
    m=store.manifest(report_id)
    if m["latest"]!=expected_revision: raise ValueError("revision changed; reload before editing")
    refs=list(m["versions"][-1].get("references",[]))
    refs.append(dict(snapshot,page=page))
    return store.update(report_id,expected_revision,page,slide_html=make_page(snapshot),
                        reason="Insert native evaluation snapshot",references=refs)
