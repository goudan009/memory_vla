"""Adaptive native SVG layout, using actual slide points rather than arbitrary scaling."""
import math,re,xml.etree.ElementTree as ET
from html import escape
S="http://www.w3.org/2000/svg"
ET.register_namespace("",S)
def tag(e):return e.tag.rsplit("}",1)[-1]
def fmt(v):return f"{v:.4f}".rstrip("0").rstrip(".") or "0"
def width(s,pt):
    return pt*sum(1.02 if ord(c)>0x2e80 else .32 if c in " ilI.,:;!" else .82 if c in "MW@%" else .57 for c in s)
def even_fit(cap,preferred,floor=8):
    return max(floor,min(preferred,2*math.floor(cap/2)))
def label(x,y,s,pt,anchor="middle",color="#001F5F",bold=False):
    return f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{pt}" text-anchor="{anchor}" fill="{color}" font-weight="{700 if bold else 400}">{escape(s)}</text>'
def rect(x,y,w,h,fill,stroke="none",sw=.8,rx=0):
    return f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
def svg(w,h,body):
    return f'<svg xmlns="{S}" viewBox="0 0 {fmt(w)} {fmt(h)}" font-family="Microsoft YaHei,Noto Sans CJK SC,Arial,sans-serif">{body}</svg>'
def lines_for(s,pt,w):
    out=[]
    for para in s.split("\n"):
        words=re.findall(r"[A-Za-z0-9]+(?:[-&][A-Za-z0-9]+)*|\s+|.",para);line=""
        for word in words:
            if line and width(line+word,pt)>w:
                out.append(line.rstrip());line=word.lstrip()
            else:line+=word if line else word.lstrip()
        if line:out.append(line.rstrip())
    return out

def graph_panel(source,spec,w,h):
    root=ET.fromstring(source);_,_,vw,vh=map(float,root.get("viewBox").split());sx=w/vw;sy=h/vh
    nodes={e["id"]:e for e in spec["elements"]};labels=[];geometry=[];extras=[]
    for element in root:
        ident=element.get("id","")
        if not ident.startswith("node-") or ident[5:] not in nodes:
            if tag(element)=="text":
                extras.append(label(float(element.get("x","0"))*sx,float(element.get("y","0"))*sy,element.text or "",10,color=element.get("fill","#001F5F")))
            else:geometry.append(ET.tostring(element,encoding="unicode"))
            continue
        n=nodes[ident[5:]];kind=n.get("kind","module");x,y,bw,bh=n["box"];x*=sx;y*=sy;bw*=sx;bh*=sy
        ts=[c for c in element if tag(c)=="text" and c.text]
        for c in list(element):
            if tag(c)=="text":element.remove(c)
        geometry.append(ET.tostring(element,encoding="unicode"))
        if not ts:continue
        if kind in ("sum","multiply","position"):
            extras.append(label(x+bw/2,y+bh/2+min(bw,bh)*.19,ts[0].text,even_fit(min(bw,bh)*.7,16,6)));continue
        main=kind in ("module","attention","gate","norm","concat")
        if main:
            text=n.get("label") or ts[0].text
            detail=n.get("detail","");box=(x+3,y+1,bw-6,bh-2-(bh*.28 if detail else 0))
            labels.append((text,box,"main","middle",True,2))
            if detail:labels.append((detail,(x+2,y+bh*.70,bw-4,bh*.30),"aux","middle",False,1))
        elif kind=="group":
            labels.append((ts[0].text,(x+5,y+1,bw-10,min(25*sy,bh*.55)),"aux","start",True,1))
        elif kind in ("observation","tokens","token","stack","tensor","matrix"):
            labels.append((ts[0].text,(x,y+bh*.74,bw,bh*.26),"aux","middle",False,1))
        else:
            labels.append((ts[0].text,(x,y,bw,bh),"aux","middle",False,2))
    def fits(item,pt):
        text,(_,_,bw,bh),_,_,_,maxlines=item
        ls=lines_for(text,pt,bw)
        return bool(ls) and len(ls)<=maxlines and len(ls)*pt*1.04<=bh+1 and max(width(l,pt) for l in ls)<=bw+1
    sizes={}
    for role,preferred in [("main",20),("aux",16)]:
        items=[item for item in labels if item[2]==role]
        sizes[role]=next((pt for pt in range(preferred,7,-2) if all(fits(item,pt) for item in items)),8)
    texts=[];warnings=[]
    for item in labels:
        s,(x,y,bw,bh),role,anchor,bold,maxlines=item;pt=sizes[role];ls=lines_for(s,pt,bw)
        if len(ls)>maxlines or len(ls)*pt*1.04>bh+1:
            warnings.append(s);ls=s.split("\n")[:maxlines]
        if not ls:continue
        for j,l in enumerate(ls):
            yy=y+bh/2+(j-(len(ls)-1)/2)*pt*1.08+pt*.34
            out=label(x if anchor=="start" else x+bw/2,yy,l,pt,anchor,bold=bold)
            if width(l,pt)>bw:
                warnings.append(s)
                out=out.replace("<text ",f'<text textLength="{fmt(max(1,bw))}" lengthAdjust="spacingAndGlyphs" ',1)
            texts.append(out)
    content=f'<g transform="scale({fmt(sx)} {fmt(sy)})">'+''.join(geometry)+'</g>'+''.join(extras+texts)
    return svg(w,h,content),{"module_pt":sizes["main"],"aux_pt":sizes["aux"],"compressed_labels":warnings}

def weights_panel(spec,w,h):
    sections=[(n,c,spec.get(k,[])) for k,n,c in [("trainable","更新权重","#DF7B24"),("frozen","冻结权重","#001F5F"),("new","新增模块","#DF7B24")] if spec.get(k)]
    total=sum(len(v) for _,_,v in sections);n=len(sections)
    title=next((p for p in range(18,7,-2) if width("更新权重",p)<=w-10),8)
    item=next((p for p in range(16,7,-2) if all(width("• "+v,p)<=w-12 for _,_,vs in sections for v in vs) and n*(title*1.2+6)+total*p*1.25+12<=h),8)
    required=n*(title*1.2+6)+total*item*1.25+12
    if required>h or any(width("• "+v,item)>w-12 for _,_,vs in sections for v in vs):
        raise ValueError("weight annotation too dense")
    gap=max(4,min(18,(h-required)/max(1,n*2)))
    y=6+max(0,(h-required-gap*n)/2);out=[rect(1,1,w-2,h-2,"white","#A6BBD5",.8,3)]
    for name,c,values in sections:
        out.append(label(w/2,y+title,name,title,color=c,bold=True));y+=title*1.2+4
        for v in values:out.append(label(7,y+item*.9,"• "+v,item,"start",c));y+=item*1.25
        y+=gap
    return svg(w,h,''.join(out)),{"title_pt":title,"list_pt":item}

def formula_panel(source,spec,w,h):
    root=ET.fromstring(source);equations=[g for g in root if g.get("data-eq-w") is not None]
    steps=spec["steps"]
    if len(equations)!=sum(len(s["equations"]) for s in steps):raise ValueError("missing equation box metadata")
    groups=[];i=0
    for step in steps:
        count=len(step["equations"]);group=[]
        for g in equations[i:i+count]:
            group.append((float(g.get("data-eq-w")),float(g.get("data-eq-a")),float(g.get("data-eq-b")),''.join(ET.tostring(c,encoding="unicode") for c in g)))
        groups.append(group);i+=count
    direction=spec.get("direction","forward");footer=16 if direction=="both" else 0;gap=12;pad=1;available=w-2*pad-gap*(len(steps)-1);card_h=h-footer
    chosen=None
    for ep in range(20,7,-2):
        tp=min(16,ep);xp=min(14,ep);req=[];valid=True
        for step,group in zip(steps,groups):
            ex=step.get("explanations",[]);title_w=width(step["title"],tp)+tp*1.4+15
            req.append(max(title_w,max(b[0] for b in group)*ep/30+12,max([width(s,xp)+12 for s in ex]+[0])))
            needed=tp*1.35+8+sum((a+b)*ep/30 for _,a,b,_ in group)+2*(len(group)-1)+len(ex)*xp*1.2+5
            if needed>card_h:valid=False
        if valid and sum(req)<=available:chosen=(ep,tp,xp,req);break
    if chosen is None:raise ValueError("formula panel too dense: increase lower region or split derivation")
    ep,tp,xp,req=chosen;remain=available-sum(req);total=sum(req);widths=[v+remain*v/total for v in req];out=[];x=pad
    for i,(step,group,cw) in enumerate(zip(steps,groups,widths)):
        header=tp*1.35+4
        out.append(rect(x,1,cw,card_h-2,"white","#A6BBD5",.8,4))
        out.append(rect(x+1,2,cw-2,header,"#DCEAF5","none",0,3))
        out.append(f'<circle cx="{fmt(x+tp*.7+3)}" cy="{fmt(2+header/2)}" r="{fmt(tp*.56)}" fill="#477BB6"/>')
        out.append(label(x+tp*.7+3,2+header/2+tp*.34,str(i+1),tp,color="white",bold=True))
        out.append(label(x+tp*1.4+7,2+header/2+tp*.34,step["title"],tp,"start",bold=True))
        ex=step.get("explanations",[]);scale=ep/30
        eq_height=sum((a+b)*scale for _,a,b,_ in group)+2*(len(group)-1)
        ex_height=len(ex)*xp*1.2;content_height=eq_height+ex_height+(5 if ex else 0)
        y=2+header+max(3,(card_h-header-4-content_height)/2)
        for ww,a,b,markup in group:
            out.append(f'<g transform="translate({fmt(x+(cw-ww*scale)/2)} {fmt(y+a*scale)}) scale({fmt(scale)})">{markup}</g>')
            y+=(a+b)*scale+2
        if ex:
            y+=2
            for t in ex:out.append(label(x+6,y+xp*.83,t,xp,"start",color="#344B62"));y+=xp*1.2
        if i<len(steps)-1 and direction!="none":
            xx=x+cw+2;yy=card_h/2;end=xx+gap-4;start=xx
            if direction=="backward":start,end=end,start
            sign=1 if end>start else -1;c="#C34A39" if direction=="backward" else "#63798F"
            out.append(f'<path d="M {start} {yy} H {end}" stroke="{c}" stroke-width="1.1"/><polygon points="{end},{yy} {end-sign*4},{yy-2.5} {end-sign*4},{yy+2.5}" fill="{c}"/>')
        x+=cw+gap
    if direction=="both":
        y=h-13;out.append(f'<path d="M {w-6} {y} H 6" fill="none" stroke="#C34A39" stroke-dasharray="4 2"/><polygon points="6,{y} 12,{y-3} 12,{y+3}" fill="#C34A39"/>')
        out.append(label(w/2,h-2,spec.get("backward_label","反向传播"),10,color="#C34A39"))
    return svg(w,h,''.join(out)),{"formula_pt":ep,"heading_pt":tp,"explanation_pt":xp}
