"""Approved HTML masters; never clone slide bodies or hidden Office objects."""
from __future__ import annotations
import base64
import hashlib
import math
import struct
from html import escape
from pathlib import Path
from workbench.artifacts.research_pptx import open_package

FONT="Microsoft YaHei,Noto Sans CJK SC,Arial,sans-serif"
SPEC={
 "cover":{"id":"cover","revision":1,"status":"approved","title":"封面","inputs":["title","presenter","date"],"style":{"title_color":"#C00000","title_pt":44,"detail_pt":24,"canvas":[480,270]}},
 "agenda":{"id":"agenda","revision":2,"status":"approved","title":"汇报目录 / 章节过渡","inputs":["chapters","active","directory_page"],"style":{"background":"#FFFFFF","header_color":"#00468C","number_bg":"#A6A6A6","topic_bg":"#F2F2F2","topic_border":"#BFBFBF","active_color":"#C00000","inactive_number":"#FFFFFF","inactive_topic":"#4472C4","canvas":[480,270],"items_per_page":7}},
 "body":{"id":"body","revision":4,"status":"approved","title":"正文通用母版","inputs":["title","subtitle","intro_text","text_pt","border","summary","summary_style","body_svg","notes"],"style":{"canvas":[480,270],"background":"#FFFFFF","title_color":"#00468C","title_pt":36,"subtitle_color":"#507F32","subtitle_pt_equivalent":28,"header_line_y":32.066,"content_bounds":[8,38,464,224],"intro_color":"#001F5F","intro_max_lines":3,"text_pt_options":[20,22,24],"text_pt_default":22,"line_height":1.25,"summary_terminal_period":False,"border":"selectable","border_styles":["none","dashed","solid"],"border_default":"dashed","summary_styles":{"green":{"background":"#E2F1D8","foreground":"#001F5F"},"navy":{"background":"#001F5F","foreground":"#FFFFFF"}},"layout":"free_dynamic"}},
 "architecture":{"id":"architecture","revision":6,"status":"approved","title":"网络架构与方法原理","inherits":"body@4","inputs":["title","subtitle","intro_text","text_pt","border","summary","summary_style","graph","weights","flow","formula_steps","diagram_svg","annotation_svg","principles_svg","show_intro","show_summary","show_annotation","show_principles","annotation_fraction","principles_fraction","notes"],"style":{"layout":"adaptive_main_diagram_optional_side_and_bottom","diagram_priority":True,"main_diagram_required":True,"typography":"shared_even_physical_point_tiers","responsive_structured_panels":True,"optional_regions":["intro","summary","annotation","principles"],"formula_component_catalog":"research_math_elements.catalog","component_catalog":"research_diagram_elements.catalog","auto_fit":True,"example_source":"research_memoryvla_reference.memoryvla_reference","example_scope":"旧版OpenVLA基座MemoryVLA，2026-11-16原始PPT第4页自主绘制；非当前模型","example_native_vector":True,"default_annotation_fraction":"auto","default_principles_fraction":"auto","gap":4,"palette":{"vision":"#DCEAF5","language":"#FCE8D0","memory":"#E2F1D8","neutral":"#F2F2F2","stroke":"#001F5F","modified":"#FF8C32"},"rules":["复用已确认正文V3排版及V4可选边框","架构、箭头、模块及公式按真实方法动态绘制","模块内部层级与数据流清晰，维度仅在已知时标注","用边框和图例区分新增/训练/冻结模块，不依赖颜色单独表达","网络拓扑必须按源材料自主绘制为独立SVG元素；禁止使用整张原始网络图截图冒充新图；真实输入帧和机器人照片可作为明确标注的素材","不强制分栏数量或模块数量"]}},
 "derivation":{"id":"derivation","revision":2,"status":"pending_review","title":"数学公式与理论推导","inherits":"body@4","inputs":["title","subtitle","steps","symbols","diagram_svg","flow","intro_text","summary","text_pt","border","summary_style","show_intro","show_summary","show_symbols","show_diagram","show_flow","equation_font_pt","symbol_position","arrow_style","notes"],"style":{"main_derivation_required":True,"layout":"vertical_step_equation_arrow","step_pattern":"one concise explanation + one equation + downward arrow","step_count":[2,8],"formula_font":"STIX Math, Times-compatible serif vector paths","text_font":"Times New Roman","formula_sizes":[16,18,20,22,24],"step_title_pt":16,"step_description_pt":12,"arrow_label_pt":10,"symbol_definitions":"compact bottom strip by default, optional right rail","optional_regions":["intro","summary","symbols","diagram","flow"],"overflow":"reject_and_split_page","example":"research_derivation.fk_example","example_scope":"位置型 FK-Loss；从关节误差、正运动学、一阶线性化、二次型损失推导至关节与网络参数梯度"}}
}
SPEC.update({
 "summary_plan":{"id":"summary_plan","revision":1,"status":"pending_review","title":"研究总结与下一步计划","inherits":"body@4","inputs":["groups","title","subtitle","intro_text","summary","text_pt","border","summary_style","notes"],"style":{"layout":"one_to_three_summary_sections","heading_pt":22,"item_pt":18,"overflow":"reject_and_split_page"}},
 "ending":{"id":"ending","revision":1,"status":"pending_review","title":"汇报结束页","inherits":"cover@1","inputs":["message","subtitle","notes"],"style":{"title_pt":44,"subtitle_pt":28,"canvas":[480,270],"reuse_reference_logos":True}}
})

def manifest(root):
    path=Path(root)/"reference.pptx"
    from workbench.artifacts.research_diagram_elements import catalog
    from workbench.artifacts.research_math_elements import catalog as math_catalog
    return {"templates":SPEC,"diagram_components":catalog(),"math_components":math_catalog(),"reference_available":path.is_file(),
            "reference_sha256":hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
            "source":"11月16日原始PPT的真实标识；页面主体由HTML动态生成"}

def label(value,field,maxlen=200):
    if not isinstance(value,str) or not value.strip() or len(value)>maxlen:
        raise ValueError("invalid "+field)
    return escape(value.strip(),quote=True)

def assets(root):
    path=Path(root)/"reference.pptx"
    if not path.is_file(): raise ValueError("请先导入11月16日原始PPT作为标识来源")
    with open_package(path.read_bytes()) as z:
        # Exact three media parts in the confirmed reference. Never copy slide XML.
        result={}
        for k,n in [("seal","image1.png"),("lab","image2.png"),("university","image3.png")]:
            b=z.read("ppt/media/"+n)
            if b[:8]!=b"\x89PNG\r\n\x1a\n" or len(b)>2*1024*1024: raise ValueError("invalid reference logo")
            w,h=struct.unpack(">II",b[16:24])
            if not 0<w<=10000 or not 0<h<=10000: raise ValueError("invalid reference logo dimensions")
            result[k]=(w,h,base64.b64encode(b).decode("ascii"))
        return result

def logo(a,x,y,w,h,crop=(0,0,0,0)):
    iw,ih,b=a
    l,t,r,d=crop
    # Crop only the known reference image, including its original white margins.
    vx,vy=iw*l,ih*t;vw,vh=iw*(1-l-r),ih*(1-t-d)
    sx,sy=w/vw,h/vh
    cid="logo-clip-"+str(x).replace(".","-")+"-"+str(y).replace(".","-")
    return (f'<defs><clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}"/></clipPath></defs>'
            f'<image x="{x-vx*sx}" y="{y-vy*sy}" width="{iw*sx}" height="{ih*sy}" preserveAspectRatio="none" clip-path="url(#{cid})" href="data:image/png;base64,{b}"/>')

def rect(x,y,w,h,fill,stroke="none",sw=.5):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'

def text(x,y,t,size,color,anchor="start"):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="700" fill="{color}">{t}</text>'

def wrap(title,body,notes=""):
    return (f'<section class="slide approved" data-title="{title}" data-notes="{escape(notes,quote=True)}">'
            f'<svg xmlns="http://www.w3.org/2000/svg" class="approved-svg" width="1280" height="720" viewBox="0 0 480 270" font-family="{FONT}">'
            +rect(0,0,480,270,"white")+body+"</svg></section>")

def cover(root,*,title,presenter,date):
    t=label(title,"title",60);p=label(presenter,"presenter",32);d=label(date,"date",40)
    a=assets(root)
    body=('<defs><linearGradient id="cover-blue-fade"><stop offset="0" stop-color="#00468C"/>'
          '<stop offset="1" stop-color="#F3F6FA"/></linearGradient><linearGradient id="cover-blue-reverse">'
          '<stop offset="0" stop-color="#F3F6FA"/><stop offset="1" stop-color="#00468C"/></linearGradient></defs>'
          +rect(0,26.25,336.12,1.8,"url(#cover-blue-fade)")
          +rect(0,253.26,147.69,1.8,"url(#cover-blue-fade)")
          +rect(332.31,253.26,147.69,1.8,"url(#cover-blue-reverse)")
          +logo(a["lab"],165.69,241.35,147.69,23.82,(.09122,.38084,.06195,.42602))
          +logo(a["university"],351.23,1.96,135.41,52.19,(-.00002,0,-.05476,0))
          +text(240,102,t,min(23,420/max(1,len(title))),"#C00000","middle")
          +text(178,188,"汇报人："+p,min(12.8,285/max(1,len(presenter)+4)),"#171717")
          +text(178,210,"时间："+d,min(12.8,285/max(1,len(date)+3)),"#000000"))
    return {"html":wrap("封面",body),"template":"cover","template_revision":1}

def chinese(i):
    nums="零一二三四五六七八九"
    if i<10:return nums[i]
    if i<20:return "十"+(nums[i%10] if i%10 else "")
    if i<100:return nums[i//10]+"十"+(nums[i%10] if i%10 else "")
    return str(i)

def agenda(root,*,chapters,active=None,directory_page=None):
    if not isinstance(chapters,list) or not 1<=len(chapters)<=100:
        raise ValueError("chapters must be a nonempty list (maximum 100 for safety)")
    names=[label(v,"chapter",90) for v in chapters]
    if active is not None and (type(active) is not int or not 1<=active<=len(names)):
        raise ValueError("active is a 1-based chapter number, or null")
    # Seven is a readability threshold, not a fixed number of chapters.
    per=7
    total=math.ceil(len(names)/per)
    p=directory_page if directory_page is not None else ((active-1)//per+1 if active else 1)
    if type(p) is not int or not 1<=p<=total:raise ValueError("directory_page out of range")
    first=(p-1)*per
    group=names[first:first+per]
    n=len(group)
    # Reference uses five rows, 26.25 high with ~13 gap and 63.75 top.
    gap=13 if n<=5 else 8
    h=min(26.25,(186-gap*(n-1))/n)
    height=n*h+(n-1)*gap
    y0=155.5-height/2
    body=rect(0,31.6,480,.9,"#00468C")+text(10,22,"汇报目录",18,"#00468C")
    body+=logo(assets(root)["seal"],449.4,3.32,25.38,25.69,(.24723,.13569,.24514,.13765))
    for i,name in enumerate(group):
        index=first+i+1
        y=y0+i*(h+gap)
        selected=index==active
        c="#C00000" if selected else "#4472C4"
        body+=rect(105,y,34.5,h,"#A6A6A6")
        body+=rect(147.75,y,198.75,h,"#F2F2F2","#BFBFBF")
        fs=min(16.3,h*.67,185/max(1,len(chapters[index-1])))
        body+=text(122.25,y+h*.69,chinese(index),min(17,h*.68),"#C00000" if selected else "#FFFFFF","middle")
        body+=text(247.125,y+h*.69,name,fs,c,"middle")
    if total>1:body+=text(470,261,f"{p}/{total}",8,"#718399","end")
    return {"html":wrap("汇报目录",body),"template":"agenda","template_revision":2,
            "directory_page":p,"directory_pages":total,"active":active,"chapter_count":len(names)}

def body(root,*,title,subtitle=None,body_svg=None,notes="",intro_text=None,text_pt=22,border=True,summary=None,summary_style="green",intro_lines=None):
    """Optional lead-in, dashed content frame and summary. Content bounds adapt to text."""
    import unicodedata
    import xml.etree.ElementTree as ET
    from workbench.artifacts.research_pptx import checked_svg,S,XL
    t=label(title,"title",60)
    def units(value):
        return sum(1 if unicodedata.east_asian_width(c) in ("F","W","A") else .65 for c in value)
    subtitle=subtitle.strip() if isinstance(subtitle,str) else subtitle
    sub=label(subtitle,"subtitle",90) if subtitle else ""
    left_width=225 if sub else 430
    header=text(8,21.8,t,min(18,left_width/max(1,units(title))),"#00468C")
    if sub:
        header+=text(435,23.2,"— "+sub+" —",min(14,195/max(1,units(subtitle)+3)),"#507F32","end")
    header+=rect(0,31.5,480,1.13,"#00468C")
    header+=logo(assets(root)["seal"],449.401,3.323,25.38,25.694,(.24723,.13569,.24514,.13765))
    # One continuous paragraph. Legacy callers may pass a list, but it is
    # joined before wrapping; list length is not used as the visible line count.
    if intro_lines is not None:
        if intro_text is not None or not isinstance(intro_lines,list) or any(not isinstance(v,str) for v in intro_lines):
            raise ValueError("use intro_text, or legacy intro_lines, not both")
        intro_text=" ".join(intro_lines)
    if type(text_pt) is not int or text_pt not in (20,22,24):
        raise ValueError("text_pt must be 20, 22 or 24")
    if type(border) is bool: border="dashed" if border else "none"
    if not isinstance(border,str) or border not in ("none","dashed","solid"):
        raise ValueError("border must be none, dashed or solid")
    if summary_style not in ("green","navy"): raise ValueError("invalid summary_style")
    # 480 SVG units span 960 pt on a 13.333 x 7.5 inch slide.
    fs=text_pt/2
    lh=fs*1.25
    def wrap_paragraph(value,field,width,max_lines=3):
        if value is None or value=="":return []
        if not isinstance(value,str) or len(value)>1000: raise ValueError("invalid "+field)
        import re
        value=re.sub(r"\s+"," ",value).strip()
        if not value:return []
        # Conservative deterministic metrics: CJK 1em; Latin use a
        # generous width estimate. Preserve short Latin words and avoid
        # starting a line with common closing CJK punctuation.
        def advance(c):
            if unicodedata.combining(c):return 0
            if c.isspace():return .34
            if unicodedata.east_asian_width(c) in ("F","W","A"):return 1.05
            if c in "ilI.,:;!|'":return .38
            if c in "MW@%":return 1.0
            return .72
        def measure(v):return sum(advance(c) for c in v)*fs
        tokens=re.findall(r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*| +|.",value)
        expanded=[]
        for token in tokens:
            expanded.extend(list(token) if measure(token)>width else [token])
        lines=[];current=""
        for token in expanded:
            if not current and token.isspace():continue
            if current and measure(current+token)>width:
                if token in "，。；：！？、）】》」』" and len(current)>1:
                    tail=current[-1]
                    if unicodedata.east_asian_width(tail) in ("F","W","A"):
                        current=current[:-1]
                        lines.append(current.rstrip())
                        current=tail+token
                        continue
                lines.append(current.rstrip())
                current=token.lstrip()
            else:current+=token
        if current:lines.append(current.rstrip())
        if len(lines)>max_lines:
            raise ValueError(f"{field} automatically wraps to {len(lines)} lines; maximum {max_lines}; shorten text or choose 20/22 pt")
        return lines
    intro=wrap_paragraph(intro_text,"intro_text",456)
    for i,line in enumerate(intro):
        header+=text(10,38+(lh-fs)/2+fs*.85+i*lh,escape(line),fs,"#001F5F")
    top=38+math.ceil(len(intro)*lh+4) if intro else 38
    bottom=262
    summary_lines=[]
    if summary is not None:
        if not isinstance(summary,str):raise ValueError("invalid summary")
        import re
        # Strip only terminal sentence periods; retain internal punctuation.
        summary=re.sub(r"[。．.]+\s*$","",summary.strip()).rstrip()
        summary_lines=wrap_paragraph(summary,"summary",448)
    if summary_lines:
        h=math.ceil(8+lh*len(summary_lines))
        y=262-h
        bg,fg=("#E2F1D8","#001F5F") if summary_style=="green" else ("#001F5F","#FFFFFF")
        header+=rect(8,y,464,h,bg)
        for i,line in enumerate(summary_lines):
            header+=text(240,y+(h-lh*len(summary_lines))/2+(lh-fs)/2+fs*.85+i*lh,escape(line),fs,fg,"middle")
        bottom=y-4
    height=bottom-top
    if body_svg:
        if not isinstance(body_svg,str) or len(body_svg.encode("utf-8"))>12*1024*1024:
            raise ValueError("body SVG too large")
        node=checked_svg(body_svg)
        if node.get("viewBox") not in ("0 0 464 224",f"0 0 464 {height}"):
            raise ValueError(f"body SVG must have viewBox 0 0 464 {height} (or legacy 224)")
        if set(node.attrib)-{"viewBox","width","height","font-family"}:
            raise ValueError("unsupported body SVG root attributes")
        # Keep all authored content below the header, within the content bounds.
        for child in node.iter():
            if child.get("id","").startswith(("logo-clip-","master-body-")):
                raise ValueError("reserved master SVG id")
        ET.register_namespace("",S);ET.register_namespace("xlink",XL)
        source_height=int(node.get("viewBox").split()[-1])
        scale=min(1,height/source_height)
        x=8+(464-464*scale)/2
        transform=f"translate({x:g} {top:g})"+(f" scale({scale:.8f})" if scale!=1 else "")
        group=ET.Element(f"{{{S}}}g",{"transform":transform,"clip-path":"url(#master-body-clip)"})
        if node.get("font-family"): group.set("font-family",node.get("font-family"))
        for child in node: group.append(child)
        header+=f'<defs><clipPath id="master-body-clip"><rect x="0" y="0" width="464" height="{source_height}"/></clipPath></defs>'+ET.tostring(group,encoding="unicode")
    if border!="none":
        dash=' stroke-dasharray="3 2"' if border=="dashed" else ""
        header+=f'<rect x="8" y="{top}" width="464" height="{height}" fill="none" stroke="#8AA9C5" stroke-width=".65"{dash}/>'
    if not isinstance(notes,str) or len(notes)>30000:raise ValueError("invalid notes")
    return {"html":wrap(t,header,notes),"template":"body","template_revision":4,"content_bounds":[8,top,464,height],"text_pt":text_pt,"line_height":1.25,"intro_line_count":len(intro),"summary_line_count":len(summary_lines)}

def architecture(root,*,title,diagram_svg=None,subtitle=None,intro_text=None,text_pt=22,
                 border=True,summary=None,summary_style="green",annotation_svg=None,
                 principles_svg=None,annotation_fraction=None,principles_fraction=None,notes="",
                 graph=None,weights=None,flow=None,formula_steps=None,show_intro=True,show_summary=True,
                 show_diagram=True,show_annotation=True,show_principles=True):
    """Main network is required; all other regions may be omitted. Native structured
    graphs and mathematics are preferred, with authored SVG for specialized diagrams."""
    import xml.etree.ElementTree as ET
    import re
    from workbench.artifacts.research_pptx import checked_svg,S,XL
    from workbench.artifacts.research_diagram_elements import graph_svg,weights_svg,flow_svg
    from workbench.artifacts.research_math_elements import math_steps_svg
    flags=(show_intro,show_summary,show_diagram,show_annotation,show_principles)
    if any(type(v) is not bool for v in flags):raise ValueError("show flags must be boolean")
    for v,lo,hi in ((annotation_fraction,.15,.40),(principles_fraction,.20,.50)):
        if v is not None and (type(v) not in (float,int) or not math.isfinite(v) or not lo<=v<=hi):
            raise ValueError("invalid architecture layout fraction")
    def select(enabled,svg,spec,renderer):
        if not enabled:return None
        if svg is not None and spec is not None:raise ValueError("use structured data or SVG, not both")
        return renderer(spec) if spec is not None else svg
    if not show_diagram:raise ValueError("architecture requires a visible main network diagram")
    diagram_svg=select(True,diagram_svg,graph,graph_svg)
    if not diagram_svg:raise ValueError("architecture requires graph or diagram_svg")
    annotation_svg=select(show_annotation,annotation_svg,weights,weights_svg)
    # Normalize legacy forward/backward flow into the same mathematical renderer.
    if show_principles and flow is not None and formula_steps is None and principles_svg is None:
        if not isinstance(flow,dict) or not isinstance(flow.get("steps"),list):
            raise ValueError("invalid flow")
        formula_steps={"direction":flow.get("direction","forward"),
                       "backward_label":flow.get("backward_label","反向传播"),
                       "steps":[{"title":step.get("title",""),"equations":[step.get("formula","")]} for step in flow["steps"]]}
        flow=None
    if show_principles and formula_steps is not None:
        if flow is not None or principles_svg is not None:raise ValueError("choose formula_steps, flow or principles_svg")
        principles_svg=math_steps_svg(formula_steps)
    else:principles_svg=select(show_principles,principles_svg,flow,flow_svg)
    options=dict(title=title,subtitle=subtitle,intro_text=intro_text if show_intro else None,text_pt=text_pt,
                 border=border,summary=summary if show_summary else None,summary_style=summary_style,notes=notes)
    base=body(root,**options)
    _,_,w,h=base["content_bounds"]
    margin=3;gap=4
    inner_w=w-2*margin;inner_h=h-2*margin
    sources={k:v for k,v in (("diagram",diagram_svg),("annotation",annotation_svg),("principles",principles_svg)) if v}
    if not sources:
        base.update(template="architecture",template_revision=6,regions={},master_revision=4,fit={})
        return base
    if inner_h<70:raise ValueError("not enough space; shorten lead-in or summary")
    def dimensions(source):
        node=checked_svg(source)
        try:vx,vy,vw,vh=map(float,node.get("viewBox","").replace(","," ").split())
        except ValueError:raise ValueError("invalid SVG viewBox") from None
        if not all(math.isfinite(v) and abs(v)<=100000 for v in (vx,vy,vw,vh)) or min(vw,vh)<=0:
            raise ValueError("invalid SVG viewBox")
        return vw,vh
    sizes={k:dimensions(v) for k,v in sources.items()}
    has_side="annotation" in sources and "diagram" in sources
    has_lower="principles" in sources and len(sources)>1
    side_options=[annotation_fraction] if annotation_fraction is not None else [.16,.20,.24,.30,.36,.40]
    lower_options=[principles_fraction] if principles_fraction is not None else [.20,.25,.31,.38,.44,.50]
    if not has_side:side_options=[0]
    if not has_lower:lower_options=[0]
    def layout(sf,lf):
        lower=round(inner_h*lf) if has_lower else 0
        upper=inner_h-lower-(gap if lower else 0)
        side=round(inner_w*sf) if has_side else 0
        main=inner_w-side-(gap if side else 0)
        slots={}
        if "diagram" in sources:slots["diagram"]=(margin,margin,main,upper)
        if "annotation" in sources:
            slots["annotation"]=(margin+main+gap,margin,side,upper) if has_side else (margin,margin,inner_w,upper)
        if "principles" in sources:
            slots["principles"]=(margin,margin+upper+gap,inner_w,lower) if has_lower else (margin,margin,inner_w,inner_h)
        return slots
    def score(slots):
        total=0
        for role,(_,_,pw,ph) in slots.items():
            vw,vh=sizes[role]
            used=min(pw/vw,ph/vh)**2*vw*vh
            total+=used*(1.5 if role=="diagram" else 1)
        return total
    # Search actual point-size tiers in each candidate region. Structured
    # panels reflow their elements instead of inheriting arbitrary SVG scales.
    from workbench.artifacts.research_adaptive_layout import graph_panel,weights_panel,formula_panel
    if has_side and annotation_fraction is None:side_options=[.16,.18,.20,.22,.26,.30,.36,.40]
    if has_lower and principles_fraction is None:lower_options=[.30,.34,.38,.42,.46,.50]
    best=None
    for sf in side_options:
        for lf in lower_options:
            candidate=layout(sf,lf)
            if candidate["diagram"][3]<60:continue
            panels=dict(sources);typography={}
            try:
                for role,(_,_,pw,ph) in candidate.items():
                    if role=="diagram" and graph is not None:
                        panels[role],typography[role]=graph_panel(sources[role],graph,2*pw,2*ph)
                    elif role=="annotation" and weights is not None:
                        panels[role],typography[role]=weights_panel(weights,2*pw,2*ph)
                    elif role=="principles" and formula_steps is not None:
                        panels[role],typography[role]=formula_panel(sources[role],formula_steps,2*pw,2*ph)
            except ValueError:
                continue
            gm=typography.get("diagram",{});am=typography.get("annotation",{});fm=typography.get("principles",{})
            _,_,mw,mh=candidate["diagram"]
            value=(gm.get("module_pt",0)*1.8+gm.get("aux_pt",0)*.65
                   -.35*len(gm.get("compressed_labels",[]))+am.get("list_pt",0)*.5
                   +fm.get("formula_pt",0)*3.8+.00005*mw*mh)
            if gm and fm:
                value+=4*min(gm["module_pt"],fm["formula_pt"])
                if fm["formula_pt"]<12:value-=25
                if gm["module_pt"]<12:value-=18
            if not typography:value=score(candidate)
            if best is None or value>best[0]:best=(value,candidate,panels,typography)
    if best is None:raise ValueError("structured panels too dense; shorten labels or split derivation")
    _,slots,sources,typography=best
    sizes={k:dimensions(v) for k,v in sources.items()}
    ET.register_namespace("",S);ET.register_namespace("xlink",XL)
    scene=ET.Element(f"{{{S}}}svg",{"viewBox":f"0 0 {w} {h}"})
    regions={}
    def add(role,source,x,y,pw,ph):
        if not isinstance(source,str) or not source.strip():raise ValueError("missing "+role+" SVG")
        node=checked_svg(source)
        if set(node.attrib)-{"viewBox","width","height","font-family"}:
            raise ValueError("unsupported "+role+" root attributes")
        try:
            vx,vy,vw,vh=map(float,node.get("viewBox","").replace(","," ").split())
        except ValueError:raise ValueError("invalid "+role+" viewBox") from None
        if not all(math.isfinite(v) and abs(v)<=100000 for v in (vx,vy,vw,vh)) or vw<=0 or vh<=0:
            raise ValueError("invalid "+role+" viewBox")
        # IDs can repeat between authored panels; namespace each panel's references.
        ids={}
        for e in node.iter():
            old=e.get("id")
            if old:
                if old in ids or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*",old):
                    raise ValueError("duplicate or invalid SVG ID")
                ids[old]="arch-"+role+"-"+old
        for e in node.iter():
            for k,v in list(e.attrib.items()):
                if k=="id":e.set(k,ids[v])
                elif k.endswith("href") and v.startswith("#"):
                    if v[1:] not in ids:raise ValueError("unresolved SVG reference")
                    e.set(k,"#"+ids[v[1:]])
                elif "url(" in v:
                    m=re.fullmatch(r"url\(\s*#([\w.-]+)\s*\)",v)
                    if not m or m[1] not in ids:raise ValueError("unresolved SVG reference")
                    e.set(k,"url(#"+ids[m[1]]+")")
        # Maintain aspect ratio. Content uses authored coordinates, not a fixed module count.
        scale=min(pw/vw,ph/vh)
        tx=x+(pw-vw*scale)/2-vx*scale
        ty=y+(ph-vh*scale)/2-vy*scale
        group=ET.SubElement(scene,f"{{{S}}}g",{"transform":f"translate({tx:.6f} {ty:.6f}) scale({scale:.8f})"})
        if node.get("font-family"):group.set("font-family",node.get("font-family"))
        for child in node:group.append(child)
        regions[role]=[x,y,pw,ph]
    for role,slot in slots.items():add(role,sources[role],*slot)
    result=body(root,body_svg=ET.tostring(scene,encoding="unicode"),**options)
    fit={}
    for role,(_,_,pw,ph) in slots.items():
        vw,vh=sizes[role];scale=min(pw/vw,ph/vh)
        fit[role]={"scale":scale,"occupied_fraction":round(scale**2*vw*vh/(pw*ph),3)}
    result.update(template="architecture",template_revision=6,regions=regions,master_revision=4,fit=fit,typography=typography)
    return result

def render(root,template,parameters):
    if not isinstance(parameters,dict):raise ValueError("parameters must be an object")
    if template=="cover":return cover(root,**parameters)
    if template=="agenda":return agenda(root,**parameters)
    if template=="body":return body(root,**parameters)
    if template=="architecture":return architecture(root,**parameters)
    if template=="derivation":
        from workbench.artifacts.research_derivation import derivation
        return derivation(root,**parameters)
    if template in ("summary_plan","ending"):
        from workbench.artifacts.research_closing import summary_plan, ending
        return (summary_plan if template=="summary_plan" else ending)(root,**parameters)
    raise ValueError("unknown HTML template")

def apply(store,report_id,expected_revision,page,template,parameters):
    result=render(store.root,template,parameters)
    m=store.manifest(report_id)
    if m["latest"]!=expected_revision:raise ValueError("revision changed; reload before editing")
    refs=list(m["versions"][-1].get("references",[]))
    refs=[r for r in refs if not (isinstance(r,dict) and r.get("type")=="html_template" and r.get("page")==page)]
    # The rendered HTML already preserves the full SVG bytes. Keep provenance
    # compact, so embedded images and detailed figures do not overflow metadata.
    provenance={}
    for key,value in parameters.items():
        if key.endswith("_svg") and isinstance(value,str):
            data=value.encode("utf-8")
            provenance[key]={"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data)}
        else:provenance[key]=value
    refs.append({"type":"html_template","page":page,"template":template,"revision":result["template_revision"],"parameters":provenance})
    return store.update(report_id,expected_revision,page,slide_html=result["html"],references=refs,
                        reason="Apply HTML template "+template)
