"""Reusable network drawing primitives. No model topology is assumed.

The graph is authored from verified model information: canvas, element coordinates,
labels, states and edges. The renderer does not invent dimensions or connections.
"""
from __future__ import annotations
import math
import re
from html import escape

PALETTE={"vision":"#DCEAF5","language":"#FCE8D0","memory":"#E2F1D8",
         "neutral":"#F2F2F2","attention":"#DCEAF5","gate":"#FFF0C9",
         "action":"#D9E4F3","formula":"#FFFFFF","white":"#FFFFFF"}
INK="#001F5F"
STATES={"trainable":"#DF7B24","frozen":"#8794A5","new":"#DF7B24"}
KINDS=("module","attention","gate","token","tokens","stack","tensor","matrix",
       "sum","multiply","concat","norm","text","formula","group","legend","position","observation","robot")
PORTS={"left":(0,.5),"right":(1,.5),"top":(.5,0),"bottom":(.5,1)}
EDGE_STYLES={"forward":("#63798F",""),"retrieval":("#3979AE","6 4"),
             "update":("#459350","6 4"),"backward":("#C34A39","6 4"),
             "residual":("#82909C",""),"plain":("#63798F","")}

def catalog():
    return {"revision":2,"elements":list(KINDS),"edge_styles":list(EDGE_STYLES),
            "roles":list(PALETTE),"states":list(STATES),"ports":list(PORTS),
            "graph_schema":{"canvas":[1200,600],
              "elements":[{"id":"unique_id","kind":"module","box":[0,0,100,50],"label":"module name",
                           "role":"vision","state":"frozen","detail":"optional dimension","count":4}],
              "edges":[{"from":"unique_id","to":"other_id","from_port":"right","to_port":"left",
                        "style":"forward","via":[],"label":"optional","from_anchor":[1,.5],"to_anchor":[0,.5]}]},
            "notes":"Coordinates are authored; no topology or unknown tensor dimension is inferred."}

def num(v,lo=0,hi=10000):
    if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:
        raise ValueError("invalid drawing coordinate")
    return float(v)
def txt(v,limit=180):
    if not isinstance(v,str) or len(v)>limit:raise ValueError("invalid drawing label")
    return v
def safe_id(v):
    if not isinstance(v,str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,79}",v):
        raise ValueError("invalid element id")
    return v
def f(v):return f"{v:.5f}".rstrip("0").rstrip(".") or "0"
def rect(x,y,w,h,fill="white",stroke="#6F8EAD",sw=1.4,rx=3,dash=False):
    return f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{rx}"'+(' stroke-dasharray="6 4"' if dash else '')+'/>'
def text(x,y,value,fs,anchor="middle",color=INK,bold=False,mathfont=False):
    return f'<text x="{f(x)}" y="{f(y)}" font-size="{f(fs)}" text-anchor="{anchor}" fill="{color}" font-weight="{700 if bold else 400}"'+(' font-family="Cambria Math,STIX Two Math,serif"' if mathfont else '')+'>'+escape(value)+'</text>'
def font(value,w,h,maximum=24):
    return max(.5,min(maximum,h*.6,w/max(1,len(value))/.95))
def shell(w,h,parts):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {f(w)} {f(h)}" font-family="Microsoft YaHei,Noto Sans CJK SC,Arial,sans-serif">'+''.join(parts)+'</svg>'
def arrow(points,style="forward",label=""):
    if style not in EDGE_STYLES:raise ValueError("invalid edge style")
    c,dash=EDGE_STYLES[style]
    pts=[points[0]]
    for p in points[1:]:
        if p!=pts[-1]:pts.append(p)
    if len(pts)<2:raise ValueError("zero length edge")
    a,b=pts[-2:];dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
    ux,uy=dx/length,dy/length;size=min(9,length*.7)
    s='<polyline points="'+' '.join(f(x)+','+f(y) for x,y in pts)+f'" fill="none" stroke="{c}" stroke-width="1.9" stroke-linejoin="round"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>'
    if style!="plain":
        x,y=b;u=(x-size*ux+size*.45*uy,y-size*uy-size*.45*ux);v=(x-size*ux-size*.45*uy,y-size*uy+size*.45*ux)
        s+='<polygon points="'+' '.join(f(p[0])+','+f(p[1]) for p in (b,u,v))+f'" fill="{c}"/>'
    if label:
        a,b=max(zip(pts,pts[1:]),key=lambda p:math.dist(*p))
        s+=text((a[0]+b[0])/2,(a[1]+b[1])/2-5,label,13,color=c)
    return s

def graph_svg(spec):
    if not isinstance(spec,dict):raise ValueError("graph must be an object")
    w,h=spec.get("canvas",[1200,600]);w=num(w,40);h=num(h,40)
    elements=spec.get("elements",[]);edges=spec.get("edges",[])
    if not isinstance(elements,list) or not 1<=len(elements)<=200 or not isinstance(edges,list) or len(edges)>400:
        raise ValueError("invalid graph size")
    nodes={};groups=[];foreground=[]
    for e in elements:
        if not isinstance(e,dict):raise ValueError("invalid graph element")
        ident=safe_id(e.get("id"));kind=e.get("kind","module")
        if ident in nodes or kind not in KINDS:raise ValueError("duplicate ID or unknown element kind")
        x,y,bw,bh=e["box"];x=num(x);y=num(y);bw=num(bw,8);bh=num(bh,8)
        if x+bw>w or y+bh>h:raise ValueError("element exceeds canvas: "+ident)
        nodes[ident]=(x,y,bw,bh)
        label=txt(e.get("label",""));detail=txt(e.get("detail",""))
        role=e.get("role","neutral");state=e.get("state")
        if role not in PALETTE or (state is not None and state not in STATES):
            raise ValueError("invalid visual role/state")
        fill=PALETTE[role];color=STATES.get(state,"#6F8EAD")
        s=[];cx=x+bw/2;cy=y+bh/2
        if kind=="group":
            s.append(rect(x,y,bw,bh,"none",color,1.4,5,True))
            if label:s.append(text(x+9,y+17,label,font(label,bw-18,25,18),"start",bold=True))
        elif kind in ("module","attention","gate","norm","concat"):
            s.append(rect(x,y,bw,bh,fill,color,2 if state else 1.4,4,state=="frozen"))
            if state=="new" and bw>16 and bh>16:s.append(rect(x+3,y+3,bw-6,bh-6,"none",color,.8,3))
            if kind=="gate" and not label:label="σ"
            if kind=="attention" and not label:label="Attention"
            if kind=="norm" and not label:label="Add & Norm"
            if kind=="concat" and not label:label="Concat"
            lines=label.split("\n")
            fs=min(font(line,bw-10,(bh if not detail else bh*.58)/len(lines)) for line in lines)
            for i,line in enumerate(lines):s.append(text(cx,cy+fs*.33-(bh*.15 if detail else 0)+(i-(len(lines)-1)/2)*fs*1.12,line,fs,bold=True))
            if detail:s.append(text(cx,y+bh*.83,detail,font(detail,bw-10,bh*.42,16),color="#4E647B"))
        elif kind=="position":
            s.append(f'<polygon points="{f(x)},{f(cy)} {f(cx)},{f(y)} {f(x+bw)},{f(cy)} {f(cx)},{f(y+bh)}" fill="{fill}" stroke="{color}" stroke-width="1.5"/>')
            if label:s.append(text(cx,cy+bh*.18,label,font(label,bw*.7,bh*.8)))
        elif kind=="observation":
            for i in range(3):
                xx=x+i*bw/3;ww=bw/3-2
                s.append(rect(xx,y,ww,bh*.76,"#E9EAE5","#A6B6C4",.7,1))
                s.append(rect(xx+3,y+bh*.36,ww-6,bh*.36,"#CDD5C8","none",0,0))
                s.append(f'<polyline points="{f(xx+ww*.72)},{f(y+bh*.10)} {f(xx+ww*.49)},{f(y+bh*.28)} {f(xx+ww*.63)},{f(y+bh*.47)} {f(xx+ww*.36)},{f(y+bh*.60)}" fill="none" stroke="#668397" stroke-width="4" stroke-linecap="round"/>')
                s.append(rect(xx+ww*.20,y+bh*.55,ww*.14,bh*.10,"#C1A378","none",0,1))
            s.append(text(cx,y+bh*.96,label or "RGB (示意)",font(label or "RGB (示意)",bw,bh*.25,15)))
        elif kind=="robot":
            pts=[(x+bw*.42,y+bh*.90),(x+bw*.42,y+bh*.72),(x+bw*.66,y+bh*.47),(x+bw*.35,y+bh*.28),(x+bw*.62,y+bh*.12)]
            s.append(rect(x+bw*.16,y+bh*.91,bw*.66,bh*.08,"#909DA8","none",0,1))
            s.append('<polyline points="'+' '.join(f(u)+','+f(v) for u,v in pts)+'" fill="none" stroke="#A3B3C0" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>')
            for u,v in pts[1:-1]:s.append(f'<circle cx="{f(u)}" cy="{f(v)}" r="4" fill="#EDF1F4" stroke="#6F8EAD"/>')
        elif kind in ("sum","multiply"):
            rr=min(bw,bh)*.43
            s.append(f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{f(rr)}" fill="white" stroke="{color}" stroke-width="1.7"/>')
            s.append(text(cx,cy+rr*.39,label or ("+" if kind=="sum" else "×"),rr*1.3,mathfont=True))
        elif kind in ("token","tokens","stack","tensor","matrix"):
            count=e.get("count",1 if kind=="token" else 4)
            if type(count) is not int or not 1<=count<=16:raise ValueError("invalid token count")
            draw_h=bh*(.70 if label or detail else 1)
            if kind=="stack":
                step=min(bw,bh)*.10;size_w=bw-step*(count-1);size_h=draw_h-step*(count-1)
                if min(size_w,size_h)<3:raise ValueError("stack too dense")
                for i in reversed(range(count)):
                    s.append(rect(x+i*step,y+i*step,size_w,size_h,fill,color,.9,2))
            elif kind in ("matrix","tensor"):
                cols=e.get("cols",count);rows=e.get("rows",3)
                if type(cols) is not int or type(rows) is not int or not 1<=cols<=16 or not 1<=rows<=12:
                    raise ValueError("invalid matrix visual grid")
                cw=bw/cols;ch=draw_h/rows
                for j in range(rows):
                    for i in range(cols):s.append(rect(x+i*cw,y+j*ch,cw,ch,fill,color,.65,0))
                if kind=="tensor" and bw>12 and draw_h>12:
                    s.append(f'<polygon points="{f(x+bw)},{f(y)} {f(x+bw-8)},{f(y-5 if y>=5 else y)} {f(x+bw-8)},{f(y)}" fill="{color}"/>')
            else:
                tw=(bw-(count-1)*3)/count
                if tw<2:raise ValueError("tokens too dense")
                for i in range(count):
                    roles=e.get("token_roles")
                    if roles is not None and (not isinstance(roles,list) or len(roles)!=count or any(r not in PALETTE for r in roles)):
                        raise ValueError("invalid token roles")
                    s.append(rect(x+i*(tw+3),y,tw,draw_h,PALETTE[roles[i]] if roles else fill,color,1,2))
            if label or detail:
                v=label+(" · " if label and detail else "")+detail
                s.append(text(cx,y+bh*.94,v,font(v,bw,bh*.30,15),color="#4E647B"))
        else:
            v=label or detail
            s.append(text(cx,cy+font(v,bw,bh)*.3,v,font(v,bw,bh),mathfont=kind=="formula",bold=kind=="legend"))
        target=groups if kind=="group" else foreground
        target.append(f'<g id="node-{ident}">'+''.join(s)+'</g>')
    wires=[]
    def port(node,p,anchor=None):
        if p not in PORTS:raise ValueError("unknown edge port")
        x,y,bw,bh=nodes[node];u,v=PORTS[p] if anchor is None else (num(anchor[0],0,1),num(anchor[1],0,1));return (x+bw*u,y+bh*v)
    for e in edges:
        if not isinstance(e,dict) or e.get("from") not in nodes or e.get("to") not in nodes:
            raise ValueError("edge endpoint is not a declared element")
        a=port(e["from"],e.get("from_port","right"),e.get("from_anchor"));b=port(e["to"],e.get("to_port","left"),e.get("to_anchor"))
        via=e.get("via",[])
        if not isinstance(via,list) or len(via)>20:raise ValueError("invalid edge route")
        points=[a]+[(num(x,0,w),num(y,0,h)) for x,y in via]+[b]
        wires.append(arrow(points,e.get("style","forward"),txt(e.get("label",""),80)))
    return shell(w,h,groups+wires+foreground)

def weights_svg(spec):
    if not isinstance(spec,dict):raise ValueError("weights must be an object")
    sections=[]
    for key,title,color in (("trainable","更新权重",STATES["trainable"]),("frozen","冻结权重",INK),("new","新增模块",STATES["new"])):
        values=spec.get(key,[])
        if not isinstance(values,list) or len(values)>24:raise ValueError("invalid weights list")
        if values:sections.append((title,color,[txt(v,60) for v in values]))
    if not sections:raise ValueError("empty weight annotation")
    w=max(260,max(len(v) for _,_,vs in sections for v in vs)*22+44)
    h=16+sum(40+30*len(vs)+12 for _,_,vs in sections)
    parts=[rect(1,1,w-2,h-2,"white","#A6BBD5",1.4,5)]
    y=15
    for title,color,values in sections:
        parts.append(text(w/2,y+21,title,23, color=color,bold=True));y+=40
        for v in values:
            parts.append(text(15,y+18,"• "+v,font(v,w-38,30,19),"start",color));y+=30
        y+=12
    return shell(w,h,parts)

def flow_svg(spec):
    """Explicit stages, optional formula labels, forward/backward flow."""
    if not isinstance(spec,dict):raise ValueError("flow must be an object")
    steps=spec.get("steps");direction=spec.get("direction","forward")
    if not isinstance(steps,list) or not 1<=len(steps)<=10 or direction not in ("forward","backward","both"):
        raise ValueError("invalid flow specification")
    w=max(420,220*len(steps));h=150 if direction=="both" else 116
    gap=20;cell=(w-2*gap-gap*(len(steps)-1))/len(steps)
    parts=[]
    for i,e in enumerate(steps):
        if not isinstance(e,dict):raise ValueError("invalid flow step")
        title=txt(e.get("title",""),70);formula=txt(e.get("formula",""),150);x=gap+i*(cell+gap)
        parts.append(rect(x,9,cell,95,"white","#A6BBD5",1.2,5))
        parts.append(rect(x,9,cell,27,"#DCEAF5","none",0,3))
        parts.append(text(x+cell/2,28,title,font(title,cell-8,27,18),bold=True))
        if formula:parts.append(text(x+cell/2,75,formula,font(formula,cell-10,58,22),mathfont=True))
        if i<len(steps)-1:
            a=(x+cell,57);b=(x+cell+gap,57)
            parts.append(arrow([b,a] if direction=="backward" else [a,b],"backward" if direction=="backward" else "forward"))
    if direction=="both":
        parts.append(arrow([(w-gap-12,109),(w-gap-12,128),(gap+12,128),(gap+12,109)],"backward"))
        parts.append(text(w/2,145,txt(spec.get("backward_label","反向传播"),70),14,color="#C34A39"))
    return shell(w,h,parts)


def component_example():
    """Illustrative assembly, deliberately not a claim about a trained model."""
    graph={"canvas":[1100,375],"elements":[],"edges":[]}
    def node(id,kind,box,label="",role="neutral",**extra):
        graph["elements"].append(dict(id=id,kind=kind,box=box,label=label,role=role,**extra))
    def link(a,b,**extra):graph["edges"].append(dict({"from":a,"to":b},**extra))
    node("input","tokens",[20,96,135,45],"视觉 Token","vision",count=5)
    node("encoder","module",[191,91,158,54],"Vision Encoder","vision",state="frozen")
    node("memory","group",[383,9,260,111],"Memory Bank","memory")
    node("mem_p","stack",[403,39,85,63],"Perception","memory",count=3)
    node("mem_c","tokens",[513,39,111,63],"Cognition","memory",count=4)
    node("attention","attention",[397,166,231,50],"Cross-Attention","attention",state="trainable")
    node("gate","gate",[681,91,115,54],"Gate σ","gate",state="new")
    node("mul","multiply",[839,101,35,35])
    node("sum","sum",[907,101,35,35])
    node("expert_group","group",[966,20,128,339],"Action Expert","action")
    node("attention2","attention",[979,62,102,44],"Attention","vision")
    node("norm","norm",[979,133,102,43],"Add & Norm")
    node("ffn","module",[979,200,102,43],"FFN",state="trainable")
    node("out","tokens",[979,281,102,51],"Action Token","action",count=4)
    node("state","matrix",[20,244,135,67],"State","neutral",rows=3,cols=5)
    node("query","module",[191,249,158,54],"Query","memory",state="trainable")
    node("original","tokens",[681,276,115,38],"原始特征","vision",count=4)
    link("input","encoder")
    link("encoder","attention",via=[[371,118],[371,191]])
    link("mem_p","attention",from_port="bottom",to_port="top",style="retrieval",via=[[445,140],[512,140]])
    link("state","query")
    link("query","attention",via=[[370,276],[370,191]])
    link("attention","gate",via=[[657,191],[657,118]])
    link("gate","mul")
    link("mul","sum")
    link("original","sum",from_port="right",to_port="bottom",via=[[924,295]],style="residual")
    link("sum","attention2",via=[[951,118],[951,84]])
    link("attention2","norm",from_port="bottom",to_port="top")
    link("norm","ffn",from_port="bottom",to_port="top")
    link("ffn","out",from_port="bottom",to_port="top")
    return {"title":"研究方法","subtitle":"网络组件拼装示例",
            "intro_text":"根据已确认的网络结构选择模块、Token、门控与连接关系，并按需展示参数更新范围及计算流程。",
            "summary":"模块与连接由实际网络定义，页面布局根据可见元素自动调整",
            "graph":graph,"weights":{"trainable":["Cross-Attention","Query","FFN"],"frozen":["Vision Encoder"],"new":["Gate"]},
            "flow":{"direction":"both","steps":[{"title":"特征输入","formula":"x"},{"title":"门控","formula":"g = σ(z)"},{"title":"特征融合","formula":"y = g⊙h + x"},{"title":"计算损失","formula":"L(y, y*)"}]},
            "notes":"组件组合示例，仅展示绘图能力，不代表当前MemoryVLA实际网络。"}
