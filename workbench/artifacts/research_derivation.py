"""04-B: vertical, step-by-step mathematical derivation.
One concise explanation + one equation per row; downward arrows show the reasoning.
Symbols, physical diagrams and computation flow are optional supporting regions.
"""
from __future__ import annotations
import math
import xml.etree.ElementTree as ET
from workbench.artifacts.research_adaptive_layout import rect,label,svg,width,lines_for
from workbench.artifacts.research_math_elements import math_box
from workbench.artifacts.research_pptx import checked_svg

FORMULA_SIZES=(24,22,20,18,16)
STEP_TITLE_PT=18
STEP_DESCRIPTION_PT=14
SYMBOL_PT=16
SYMBOL_DESCRIPTION_PT=14
ARROW_LABEL_PT=14

def _equation(expr,pt):
    if isinstance(expr,str):
        return math_box({"tex":expr},pt)
    return math_box(expr,pt)

def _placed(box,x,y):
    return f'<g transform="translate({x:.4f} {y+box.above:.4f})">{box.svg}</g>'

def _normalise_steps(steps):
    if not isinstance(steps,list) or not 2<=len(steps)<=8:
        raise ValueError("steps must contain 2–8 ordered derivation steps")
    out=[]
    for i,item in enumerate(steps):
        if not isinstance(item,dict):raise ValueError("invalid derivation step")
        title=item.get("label",item.get("title"))
        expr=item.get("equation")
        if expr is None:
            eqs=item.get("equations")
            if isinstance(eqs,list) and len(eqs)==1:expr=eqs[0]
            elif isinstance(eqs,list) and len(eqs)>1:
                raise ValueError("use one main equation per step; split independent equations into separate steps")
        description=item.get("description",item.get("explanation",""))
        arrow_text=item.get("arrow_text","")
        if not isinstance(title,str) or not title.strip() or len(title)>80:raise ValueError("each step needs a short label")
        if not isinstance(description,str) or len(description)>160:raise ValueError("invalid step description")
        if not isinstance(arrow_text,str) or len(arrow_text)>30:raise ValueError("invalid arrow_text")
        if expr is None:raise ValueError("each step needs one equation")
        out.append({"label":title.strip(),"description":description.strip(),"equation":expr,"arrow_text":arrow_text.strip()})
    return out

def _wrap(text,pt,max_width,max_lines=2):
    if not text:return []
    lines=lines_for(text,pt,max_width)
    if len(lines)>max_lines or any(width(line,pt)>max_width for line in lines):
        raise ValueError("step text too long; shorten its explanation")
    return lines

def _symbol_panel(symbols,w,h,columns=None):
    if not symbols:return ""
    if not isinstance(symbols,list) or not 1<=len(symbols)<=12:
        raise ValueError("symbols must contain 1–12 definitions")
    cols=columns or (4 if len(symbols)>=4 else len(symbols))
    rows=math.ceil(len(symbols)/cols)
    head=21;row_h=(h-head-4)/rows
    if row_h<27:raise ValueError("symbol definitions need more vertical space")
    parts=[rect(0,0,w,h,"#F7F9FC","#A6BBD5",.8),label(9,15,"符号定义",16,"start",bold=True)]
    cell_w=w/cols
    for i,item in enumerate(symbols):
        if not isinstance(item,dict):raise ValueError("invalid symbol definition")
        expr=item.get("symbol");desc=item.get("description")
        if not isinstance(desc,str) or not desc.strip() or len(desc)>80:raise ValueError("invalid symbol description")
        b=_equation(expr,SYMBOL_PT)
        x=(i%cols)*cell_w;y=head+(i//cols)*row_h
        desc_x=x+max(48,min(82,b.width+13))
        desc_lines=_wrap(desc,SYMBOL_DESCRIPTION_PT,cell_w-(desc_x-x)-7,2)
        if b.width>desc_x-x-10:raise ValueError("symbol expression too wide")
        if len(desc_lines)*SYMBOL_DESCRIPTION_PT*1.15>row_h-3:raise ValueError("symbol definition too dense")
        parts.append(_placed(b,x+5,y+(row_h-(b.above+b.below))/2))
        for j,line in enumerate(desc_lines):
            parts.append(label(desc_x,y+SYMBOL_DESCRIPTION_PT+3+j*SYMBOL_DESCRIPTION_PT*1.15,
                               line,SYMBOL_DESCRIPTION_PT,"start",color="#344B62"))
        if i%cols!=cols-1 and i<len(symbols)-1:
            xx=(i%cols+1)*cell_w
            parts.append(f'<path d="M{xx} {y+3} V{y+row_h-3}" stroke="#D7E1EA" stroke-width=".8"/>')
    return "".join(parts)

def _diagram_panel(source,w,h):
    node=checked_svg(source)
    try:vx,vy,vw,vh=map(float,node.get("viewBox","").replace(","," ").split())
    except ValueError:raise ValueError("invalid diagram viewBox") from None
    if not all(math.isfinite(v) and abs(v)<=100000 for v in (vx,vy,vw,vh)) or vw<=0 or vh<=0:
        raise ValueError("invalid diagram dimensions")
    scale=min((w-12)/vw,(h-25)/vh)
    if scale<=0:raise ValueError("diagram region too small")
    tx=(w-vw*scale)/2-vx*scale;ty=21+(h-25-vh*scale)/2-vy*scale
    parts=[rect(0,0,w,h,"white","#A6BBD5",.8),label(8,15,"物理意义示意",16,"start",bold=True)]
    parts.append(f'<g transform="translate({tx:.5f} {ty:.5f}) scale({scale:.7f})">')
    parts.extend(ET.tostring(c,encoding="unicode") for c in node)
    parts.append("</g>")
    return "".join(parts)

def _flow_panel(flow,w,h):
    if not isinstance(flow,dict) or not isinstance(flow.get("steps"),list) or not 2<=len(flow["steps"])<=6:
        raise ValueError("flow needs 2–6 computation nodes")
    direction=flow.get("direction","forward")
    if direction not in ("forward","both"):raise ValueError("invalid flow direction")
    items=flow["steps"];gap=18;cw=(w-gap*(len(items)-1))/len(items)
    parts=[label(8,14,flow.get("title","计算链路"),16,"start",bold=True)]
    for i,item in enumerate(items):
        if not isinstance(item,dict) or not isinstance(item.get("label"),str):raise ValueError("invalid flow node")
        x=i*(cw+gap);t=item["label"]
        if width(t,14)>cw-12:raise ValueError("flow node label too long")
        parts.append(rect(x,22,cw,h-26,"#F7F9FC","#A6BBD5",.8))
        parts.append(label(x+cw/2,22+(h-26)/2+5,t,14,"middle",color="#001F5F",bold=True))
        if i<len(items)-1:
            y=h/2+8;start=x+cw+2;end=x+cw+gap-3
            parts.append(f'<path d="M{start} {y} H{end}" stroke="#63798F" stroke-width="1.2"/>')
            parts.append(f'<polygon points="{end},{y} {end-5},{y-3} {end-5},{y+3}" fill="#63798F"/>')
    if direction=="both":
        y=h-3
        parts.append(f'<path d="M{w-5} {y} H5" stroke="#C34A39" stroke-dasharray="4 3"/>')
        parts.append(f'<polygon points="5,{y} 11,{y-3} 11,{y+3}" fill="#C34A39"/>')
    return "".join(parts)

def layout_panel(w,h,steps,symbols=None,diagram_svg=None,flow=None,
                 equation_font_pt=None,symbol_position="bottom",arrow_style="simple"):
    """Return a vertical derivation SVG at 2x coordinates and measured layout metadata."""
    steps=_normalise_steps(steps)
    if symbol_position not in ("bottom","right"):raise ValueError("symbol_position must be bottom or right")
    if arrow_style not in ("simple","emphasis"):raise ValueError("invalid arrow_style")
    if equation_font_pt is not None and (type(equation_font_pt) is not int or equation_font_pt not in FORMULA_SIZES):
        raise ValueError("equation_font_pt must be 16/18/20/22/24 or null for auto")
    if symbols is not None and (not isinstance(symbols,list) or len(symbols)>12):raise ValueError("invalid symbols")
    if diagram_svg is not None:checked_svg(diagram_svg)
    if flow is not None and (not isinstance(flow,dict) or not isinstance(flow.get("steps"),list)):raise ValueError("invalid flow")
    gap=8
    side_w=round(w*.235) if diagram_svg is not None or (symbols and symbol_position=="right") else 0
    main_w=w-side_w-(gap if side_w else 0)
    flow_h=66 if flow else 0
    symbol_h=0
    if symbols and symbol_position=="bottom":
        symbol_h=21+math.ceil(len(symbols)/4)*34+4
    elif symbols and symbol_position=="right":
        # Symbols share the right rail with the optional diagram.
        symbol_h=21+math.ceil(len(symbols)/2)*34+4
    side_parts=[]
    bottom_symbol_h=symbol_h if symbols and symbol_position=="bottom" else 0
    flow_h=66 if flow else 0
    main_h=h-(bottom_symbol_h+gap if bottom_symbol_h else 0)-(flow_h+gap if flow_h else 0)
    side_content_h=h-(flow_h+gap if flow_h else 0)
    if diagram_svg is not None:
        diagram_h=side_content_h*.66 if symbols and symbol_position=="right" else main_h
        if diagram_h<45:raise ValueError("diagram too small beside derivation")
        side_parts.append((0,0,diagram_w:=side_w,diagram_h,_diagram_panel(diagram_svg,diagram_w,diagram_h)))
    if symbols and symbol_position=="right":
        sy=(side_parts[0][3]+gap) if side_parts else 0
        sh=side_content_h-sy
        side_parts.append((0,sy,side_w,sh,_symbol_panel(symbols,side_w,sh,columns=1)))
    elif symbols and symbol_position=="bottom":
        pass
    if main_h<100:raise ValueError("not enough space for vertical derivation; split the derivation or hide optional regions")
    # A fixed text/formula split makes the reading order obvious and consistent.
    step_text_w=round(main_w*.315)
    formula_x=step_text_w+16
    formula_w=main_w-formula_x-10
    if formula_w<220:raise ValueError("formula column too narrow; hide the diagram or move symbols to the bottom")
    candidates=(equation_font_pt,) if equation_font_pt else FORMULA_SIZES
    best=None
    for pt in candidates:
        measured=[]
        try:
            for i,step in enumerate(steps):
                b=_equation(step["equation"],pt)
                if b.width>formula_w-16:raise ValueError("formula too wide")
                title_lines=_wrap(step["label"],STEP_TITLE_PT,step_text_w-22,2)
                desc_lines=_wrap(step["description"],STEP_DESCRIPTION_PT,step_text_w-22,2)
                left_h=len(title_lines)*STEP_TITLE_PT*1.12+(5 if desc_lines else 0)+len(desc_lines)*STEP_DESCRIPTION_PT*1.2
                row_h=max(38,b.above+b.below+10,left_h+4)
                measured.append((b,title_lines,desc_lines,row_h))
            arrow_gaps=[16 if step["arrow_text"] else 12 for step in steps[:-1]]
            needed=sum(x[3] for x in measured)+sum(arrow_gaps)
            if needed<=main_h-8:
                best=(pt,measured,arrow_gaps,needed);break
        except ValueError:
            continue
    if best is None:raise ValueError("derivation too dense or formula too wide; shorten explanations, hide optional regions or split the page")
    pt,measured,arrow_gaps,needed=best
    extra=max(0,(main_h-8-needed)/len(steps))
    parts=[];regions={};y=4
    # Vertical guide and numbered rows; no independent formula cards.
    guide_x=13
    for i,(step,(b,title_lines,desc_lines,row_h)) in enumerate(zip(steps,measured)):
        row_h+=extra
        cy=y+row_h/2
        parts.append(f'<circle cx="{guide_x}" cy="{cy}" r="9" fill="#477BB6"/>')
        parts.append(label(guide_x,cy+4,str(i+1),12,"middle",color="#FFFFFF",bold=True))
        tx=35
        for j,line in enumerate(title_lines):
            parts.append(label(tx,y+STEP_TITLE_PT+2+j*STEP_TITLE_PT*1.12,line,STEP_TITLE_PT,"start",color="#001F5F",bold=True))
        dy=y+len(title_lines)*STEP_TITLE_PT*1.12+STEP_TITLE_PT+4
        for j,line in enumerate(desc_lines):
            parts.append(label(tx,dy+j*STEP_DESCRIPTION_PT*1.2,line,STEP_DESCRIPTION_PT,"start",color="#344B62"))
        baseline=y+(row_h-(b.above+b.below))/2+b.above
        parts.append(_placed(b,formula_x+(formula_w-b.width)/2,baseline-b.above))
        regions[f"step_{i+1}"]=[0,y,main_w,row_h]
        y+=row_h
        if i<len(steps)-1:
            ag=arrow_gaps[i];mid=y+ag/2
            end=y+ag-2
            color="#477BB6" if arrow_style=="simple" else "#001F5F"
            sw=1.4 if arrow_style=="simple" else 2.2
            parts.append(f'<path d="M{guide_x} {y+1} V{end-4}" stroke="{color}" stroke-width="{sw}" fill="none"/>')
            parts.append(f'<polygon points="{guide_x},{end} {guide_x-4},{end-6} {guide_x+4},{end-6}" fill="{color}"/>')
            txt=step["arrow_text"]
            if txt:
                if width(txt,ARROW_LABEL_PT)>step_text_w-48:raise ValueError("arrow_text too long; use a shorter transition phrase")
                parts.append(label(tx,mid+ARROW_LABEL_PT*.36,txt,ARROW_LABEL_PT,"start",color="#507F32"))
            y+=ag
    if symbol_h and symbol_position=="bottom":
        sy=main_h+gap
        parts.append(f'<g transform="translate(0 {sy})">{_symbol_panel(symbols,w,symbol_h)}</g>')
        regions["symbols"]=[0,sy,w,symbol_h]
    if side_w:
        for sx,sy,sw,sh,markup in side_parts:
            parts.append(f'<g transform="translate({main_w+gap+sx} {sy})">{markup}</g>')
        if diagram_svg is not None:regions["diagram"]=[main_w+gap,0,side_w,side_parts[0][3]]
        if symbols and symbol_position=="right":regions["symbols"]=[main_w+gap,side_parts[-1][1],side_w,side_parts[-1][3]]
    if flow:
        fy=h-flow_h
        parts.append(f'<g transform="translate(0 {fy})">{_flow_panel(flow,w,flow_h)}</g>')
        regions["flow"]=[0,fy,w,flow_h]
    return svg(w,h,"".join(parts)),{"formula_pt":pt,"step_title_pt":STEP_TITLE_PT,
        "step_description_pt":STEP_DESCRIPTION_PT,"symbol_pt":SYMBOL_PT,
        "symbol_description_pt":SYMBOL_DESCRIPTION_PT,"arrow_label_pt":ARROW_LABEL_PT,
        "reading_order":"top_to_bottom","layout":"one_explanation_one_equation_per_step","arrow_labels_between_steps":True,
        "regions":regions,"step_count":len(steps),"symbol_position":symbol_position,
        "diagram_position":"right" if diagram_svg else "none","flow_height":flow_h}

def derivation(root,*,title,steps,subtitle=None,intro_text=None,summary=None,text_pt=22,
               border="dashed",summary_style="green",symbols=None,diagram_svg=None,flow=None,
               show_intro=True,show_summary=True,show_symbols=True,show_diagram=False,show_flow=False,
               equation_font_pt=None,symbol_position="bottom",arrow_style="simple",notes=""):
    from workbench.artifacts.research_html_templates import body
    if any(type(v) is not bool for v in (show_intro,show_summary,show_symbols,show_diagram,show_flow)):
        raise ValueError("display flags must be boolean")
    opts=dict(title=title,subtitle=subtitle,intro_text=intro_text if show_intro else None,
              summary=summary if show_summary else None,text_pt=text_pt,border=border,
              summary_style=summary_style,notes=notes)
    base=body(root,**opts);_,_,w,h=base["content_bounds"]
    panel,meta=layout_panel(2*(w-6),2*(h-6),steps,
        symbols if show_symbols else None,diagram_svg if show_diagram else None,
        flow if show_flow else None,equation_font_pt,symbol_position,arrow_style)
    node=ET.fromstring(panel)
    content=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 464 {h}"><g transform="translate(3 3) scale(.5)">'+''.join(ET.tostring(c,encoding="unicode") for c in node)+"</g></svg>"
    result=body(root,body_svg=content,**opts)
    result.update(template="derivation",template_revision=2,master_revision=4,
                  typography=meta["formula_pt"],layout=meta)
    return result

def fk_example():
    """Position-only FK loss derivation, including the chain-rule gradient."""
    return {
      "title":"研究方法","subtitle":"FK-Loss：从关节误差到梯度更新",
      "intro_text":"将预测关节误差映射到末端位置空间，并通过雅可比矩阵把末端误差梯度传回动作网络。",
      "summary":"FK-Loss 以正运动学构造末端位置约束，梯度经 Jᵀ 传回预测关节角并继续更新动作网络",
      "steps":[
        {"label":"第一步：定义关节误差","description":"计算预测关节角与参考关节角之间的差值","equation":r"\Delta\boldsymbol{q}=\hat{\boldsymbol{q}}-\boldsymbol{q}^{*}","arrow_text":"映射到末端空间"},
        {"label":"第二步：计算末端位置误差","description":"通过正运动学函数，将两组关节构型映射到末端位置","equation":r"\Delta\boldsymbol{p}=f(\hat{\boldsymbol{q}})-f(\boldsymbol{q}^{*})","arrow_text":"在参考构型附近展开"},
        {"label":"第三步：进行一阶泰勒近似","description":"在参考构型 q* 处，用位置雅可比近似末端误差","equation":r"\Delta\boldsymbol{p}\approx\boldsymbol{J}(\boldsymbol{q}^{*})\Delta\boldsymbol{q}","arrow_text":"构造末端位置损失"},
        {"label":"第四步：得到 FK-Loss 二次型","description":"将一阶近似代入末端位置误差平方损失","equation":r"\mathcal{L}_{\mathrm{FK}}=\|\Delta\boldsymbol{p}\|_2^2\approx\Delta\boldsymbol{q}^{\mathrm{T}}\boldsymbol{J}^{\mathrm{T}}\boldsymbol{J}\Delta\boldsymbol{q}","arrow_text":"对预测关节角求导"},
        {"label":"第五步：计算关节空间梯度","description":"末端位置误差经雅可比转置传回预测关节角","equation":r"\nabla_{\hat{\boldsymbol{q}}}\mathcal{L}_{\mathrm{FK}}=2\boldsymbol{J}(\hat{\boldsymbol{q}})^{\mathrm{T}}\Delta\boldsymbol{p}","arrow_text":"继续传回网络参数"},
        {"label":"第六步：更新动作网络参数","description":"再乘以动作输出对网络参数的导数，形成参数梯度","equation":r"\nabla_{\boldsymbol{\theta}}\mathcal{L}_{\mathrm{FK}}=\left(\frac{\partial\hat{\boldsymbol{q}}}{\partial\boldsymbol{\theta}}\right)^{\mathrm{T}}\nabla_{\hat{\boldsymbol{q}}}\mathcal{L}_{\mathrm{FK}}",
      ],
      "symbols":[
        {"symbol":r"\hat{\boldsymbol{q}}","description":"预测关节角"},
        {"symbol":r"\boldsymbol{q}^{*}","description":"参考关节角"},
        {"symbol":r"\Delta\boldsymbol{q}","description":"关节角误差"},
        {"symbol":r"f(\boldsymbol{q})","description":"正运动学映射"},
        {"symbol":r"\Delta\boldsymbol{p}","description":"末端位置误差"},
        {"symbol":r"\boldsymbol{J}","description":"位置雅可比矩阵"},
        {"symbol":r"\mathcal{L}_{\mathrm{FK}}","description":"末端位置损失"}
      ],
      "diagram_svg":None,
      "notes":"推导针对位置型 FK-Loss。J(q) 为所约束末端位置对关节角的雅可比；若约束多个末端，应堆叠位置误差与对应雅可比。精确梯度为 2J(qhat)^T Δp；用 J(q*)Δq 代入后得到局部近似梯度。自动微分再将该梯度传回动作网络参数。该公式不单独保证全局收敛或解决所有闭环漂移。"
    }

def catalog():
    return {"template":"04-B","revision":2,"status":"pending_review",
      "layout":"vertical_step_equation_arrow",
      "required":["steps"],
      "step_fields":["label","description","equation","arrow_text"],
      "optional":["intro_text","summary","symbols","diagram_svg","flow","show_intro","show_summary","show_symbols","show_diagram","show_flow","equation_font_pt","symbol_position","arrow_style","notes"],
      "font_policy":{"formula":"STIX TeX paths","body":"Times New Roman","formula_sizes":list(FORMULA_SIZES),
                     "step_title_pt":STEP_TITLE_PT,"step_description_pt":STEP_DESCRIPTION_PT,
                     "symbol_pt":SYMBOL_PT,"symbol_description_pt":SYMBOL_DESCRIPTION_PT},
      "rules":["One concise explanation and one main equation per step","Read top to bottom","Downward arrow text describes the transition to the next step","Symbols are supporting definitions, not independent formula cards","Reject overflow and suggest splitting rather than shrinking below 16 pt"]}
