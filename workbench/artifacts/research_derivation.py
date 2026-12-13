"""04-B: formula-first derivation, optional geometry, symbols and computation flow."""
import math
import xml.etree.ElementTree as ET
from html import escape
from workbench.artifacts.research_adaptive_layout import rect,label,svg,width,lines_for
from workbench.artifacts.research_math_elements import math_box
from workbench.artifacts.research_pptx import checked_svg

def equation(expr,pt):
    return math_box({"tex":expr} if isinstance(expr,str) else expr,pt)

def placed(b,x,y):
    return f'<g transform="translate({x:.4f} {y+b.above:.4f})">{b.svg}</g>'

def heading(x,y,w,title):
    return rect(x,y,w,27,"#DCEAF5")+label(x+9,y+19,title,18,"start",bold=True)

def prepare(steps,pt,w):
    out=[]
    xp=16 if pt<=20 else 18
    for step in steps:
        title=step["title"];eq=[equation(e,pt) for e in step["equations"]]
        if width(title,18)>w-48 or any(e.width>w-24 for e in eq):raise ValueError("derivation too wide")
        lines=[]
        for v in step.get("explanations",[]):lines+=lines_for(v,xp,w-24)
        if any(width(s,xp)>w-24 for s in lines):raise ValueError("explanation too wide")
        need=27+12+sum(e.above+e.below for e in eq)+6*max(0,len(eq)-1)+len(lines)*xp*1.25+(6 if lines else 0)+8
        out.append((title,eq,lines,xp,need))
    return out

def side_panel(symbols,diagram,w,h,pt):
    parts=[];y=0
    if diagram:
        node=checked_svg(diagram)
        vx,vy,vw,vh=map(float,node.get("viewBox","").split())
        if not all(math.isfinite(v) for v in (vx,vy,vw,vh)) or min(vw,vh)<=0:raise ValueError("invalid diagram viewBox")
        box_h=h if not symbols else min(h*.56,h-90)
        if box_h<55:raise ValueError("diagram too small")
        parts+=[rect(0,0,w,box_h,"white","#A6BBD5"),heading(0,0,w,"物理意义（示意）")]
        scale=min((w-12)/vw,(box_h-35)/vh)
        if scale<=0:raise ValueError("diagram too small")
        tx=(w-vw*scale)/2-vx*scale;ty=30+(box_h-35-vh*scale)/2-vy*scale
        parts.append(f'<g transform="translate({tx} {ty}) scale({scale})">'+''.join(ET.tostring(c,encoding="unicode") for c in node)+"</g>")
        y=box_h+6
    if symbols:
        parts+=[rect(0,y,w,h-y,"white","#A6BBD5"),heading(0,y,w,"符号与物理含义")]
        sy=y+35;xp=16
        data=[(equation(s["symbol"],pt),s["description"]) for s in symbols]
        col=max(b.width for b,_ in data)+15
        for b,desc in data:
            lines=lines_for(desc,xp,w-col-16)
            if not lines or any(width(l,xp)>w-col-16 for l in lines):raise ValueError("symbol description too wide")
            hh=max(b.above+b.below,len(lines)*xp*1.25)+8
            if sy+hh>h-2:raise ValueError("symbol panel too dense")
            parts.append(placed(b,7,sy+(hh-b.above-b.below)/2))
            for i,l in enumerate(lines):parts.append(label(col,sy+xp+(i*xp*1.25),l,xp,"start",color="#344B62"))
            sy+=hh
    return "".join(parts)

def flow_panel(flow,w,h,pt):
    cells=flow["steps"];n=len(cells);gap=16;cw=(w-gap*(n-1))/n;both=flow.get("direction","forward")=="both"
    row_h=h-(18 if both else 0);parts=[]
    for i,c in enumerate(cells):
        x=i*(cw+gap);b=equation(c["formula"],pt)
        if width(c["title"],16)>cw-8 or b.width>cw-10 or b.above+b.below>row_h-32:raise ValueError("flow too dense")
        parts+=[rect(x,0,cw,row_h,"white","#A6BBD5"),rect(x,0,cw,24,"#DCEAF5"),label(x+cw/2,17,c["title"],16,bold=True),placed(b,x+(cw-b.width)/2,26+(row_h-26-b.above-b.below)/2)]
        if i<n-1:
            xx=x+cw;yy=row_h/2
            parts.append(f'<path d="M{xx+2} {yy} H{xx+gap-3}" stroke="#63798F" fill="none"/><polygon points="{xx+gap-3},{yy} {xx+gap-8},{yy-3} {xx+gap-8},{yy+3}" fill="#63798F"/>')
    if both:
        yy=h-12
        parts.append(f'<path d="M{w-5} {yy} H5" stroke="#C34A39" stroke-dasharray="5 3"/><polygon points="5,{yy} 11,{yy-3} 11,{yy+3}" fill="#C34A39"/>')
        parts.append(rect(w/2-66,h-18,132,18,"white")+label(w/2,h-3,"反向梯度传播",14,color="#C34A39"))
    return "".join(parts)

def layout_panel(w,h,steps,symbols=None,diagram_svg=None,flow=None):
    if not isinstance(steps,list) or not 1<=len(steps)<=6:raise ValueError("provide 1–6 derivation steps")
    for step in steps:
        if not isinstance(step,dict) or not isinstance(step.get("title"),str) or not isinstance(step.get("equations"),list) or not 1<=len(step["equations"])<=5:raise ValueError("invalid derivation step")
        if not isinstance(step.get("explanations",[]),list) or any(not isinstance(v,str) for v in step.get("explanations",[])):raise ValueError("invalid explanation")
    if symbols and (not isinstance(symbols,list) or len(symbols)>8):raise ValueError("invalid symbols")
    if flow and (not isinstance(flow,dict) or not isinstance(flow.get("steps"),list) or not 1<=len(flow["steps"])<=6 or flow.get("direction","forward") not in ("forward","both")):raise ValueError("invalid flow")
    gap=8;best=None
    for pt in (24,22,20,18,16):
        for sf in ([.30,.34,.38,.42] if symbols or diagram_svg else [0]):
            for fh in ([80,100,120] if flow else [0]):
                sw=round(w*sf);mw=w-sw-(gap if sw else 0);mh=h-fh-(gap if fh else 0)
                for cols in (1,2,3):
                    if cols>len(steps) or (sw and cols>2):continue
                    cw=(mw-gap*(cols-1))/cols
                    try:
                        boxes=prepare(steps,pt,cw)
                        rows=[boxes[i:i+cols] for i in range(0,len(boxes),cols)]
                        required=[max(b[-1] for b in row) for row in rows]
                        if sum(required)+gap*(len(rows)-1)>mh:continue
                        side=side_panel(symbols,diagram_svg,sw,mh,pt) if sw else ""
                        bottom=flow_panel(flow,w,fh,pt) if fh else ""
                    except ValueError:continue
                    # Prefer readable larger mathematics and vertical sequence, no empty last slot.
                    score=pt*100-3*(cols-1)-3*(cols*len(rows)-len(steps))-.002*sum(required)
                    if best is None or score>best[0]:best=(score,pt,sw,mw,mh,fh,cols,cw,rows,required,side,bottom)
        if best:break
    if best is None:raise ValueError("derivation too dense: shorten explanation or split into two pages")
    _,pt,sw,mw,mh,fh,cols,cw,rows,required,side,bottom=best
    extra=(mh-sum(required)-gap*(len(rows)-1))/len(rows)
    out=[];y=0;i=0
    for row,base in zip(rows,required):
        hh=base+extra
        # last row may have fewer cards: keep a coherent full-width final step.
        last_width=(mw-gap*(len(row)-1))/len(row)
        for j,(title,eq,lines,xp,need) in enumerate(row):
            if last_width>cw+1:title,eq,lines,xp,need=prepare([steps[i]],pt,last_width)[0]
            i+=1;x=j*(last_width+gap);out+=[rect(x,y,last_width,hh,"white","#A6BBD5"),heading(x,y,last_width,f"{i:02d}  {title}")]
            inner=sum(b.above+b.below for b in eq)+6*max(0,len(eq)-1)+len(lines)*xp*1.25+(6 if lines else 0)
            yy=y+27+(hh-27-inner)/2
            for b in eq:
                out.append(placed(b,x+(last_width-b.width)/2,yy));yy+=b.above+b.below+6
            for l in lines:
                out.append(label(x+12,yy+xp*.82,l,xp,"start",color="#344B62"));yy+=xp*1.25
        y+=hh+gap
    if sw:out.append(f'<g transform="translate({mw+gap} 0)">{side}</g>')
    if fh:out.append(f'<g transform="translate(0 {mh+gap})">{bottom}</g>')
    return svg(w,h,"".join(out)),{"formula_pt":pt,"heading_pt":18,"explanation_pt":16 if pt<=20 else 18,"columns":cols,"side_width":sw,"flow_height":fh}

def derivation(root,*,title,steps,subtitle=None,intro_text=None,summary=None,text_pt=22,border="dashed",summary_style="green",symbols=None,diagram_svg=None,flow=None,show_intro=True,show_summary=True,show_symbols=True,show_diagram=True,show_flow=True,notes=""):
    from workbench.artifacts.research_html_templates import body
    if any(type(v) is not bool for v in (show_intro,show_summary,show_symbols,show_diagram,show_flow)):raise ValueError("invalid display flag")
    opts=dict(title=title,subtitle=subtitle,intro_text=intro_text if show_intro else None,summary=summary if show_summary else None,text_pt=text_pt,border=border,summary_style=summary_style,notes=notes)
    b=body(root,**opts);_,_,w,h=b["content_bounds"]
    panel,meta=layout_panel(2*(w-6),2*(h-6),steps,symbols if show_symbols else None,diagram_svg if show_diagram else None,flow if show_flow else None)
    node=ET.fromstring(panel);content=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"><g transform="translate(3 3) scale(.5)">'+''.join(ET.tostring(c,encoding="unicode") for c in node)+"</g></svg>"
    result=body(root,body_svg=content,**opts)
    result.update(template="derivation",template_revision=1,master_revision=4,typography=meta)
    return result


def fk_example():
    """Reference derivation: position-only FK, local linearization at q*."""
    return dict(title="研究方法",subtitle="全身正运动学约束",
        intro_text="从关节空间误差出发，利用正运动学与一阶泰勒展开建立关节误差到末端位置误差的映射。",
        summary="FK-Loss 通过运动学雅可比隐式调整不同关节误差对末端位置的影响",
        steps=[
          {"title":"关节空间误差","equations":[r"\Delta\mathbf{q}=\hat{\mathbf{q}}-\mathbf{q}^{*}",r"\mathcal{L}_{q}=\Delta\mathbf{q}^{\mathrm{T}}\Delta\mathbf{q}"],"explanations":["等权关节误差未体现对末端影响的差异。"]},
          {"title":"正运动学与局部线性化","equations":[r"\Delta\mathbf{p}=f(\hat{\mathbf{q}})-f(\mathbf{q}^{*})",r"\Delta\mathbf{p}\approx\mathbf{J}(\mathbf{q}^{*})\Delta\mathbf{q}"],"explanations":["在参考构型处进行一阶泰勒展开。"]},
          {"title":"构造末端位置约束","equations":[r"\mathcal{L}_{\mathrm{FK}}=\|\Delta\mathbf{p}\|_2^2",r"\mathcal{L}_{\mathrm{FK}}\approx\Delta\mathbf{q}^{\mathrm{T}}\mathbf{J}^{\mathrm{T}}\mathbf{J}\Delta\mathbf{q}"],"explanations":["等效度量由机器人构型和运动学决定。"]}],
        symbols=[{"symbol":r"\mathbf{q}^{*}","description":"参考关节构型"},{"symbol":r"\hat{\mathbf{q}}","description":"预测关节构型"},{"symbol":r"\mathbf{J}","description":"位置雅可比矩阵"}],
        diagram_svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 148"><path d="M38 128 H270 M38 128 V12" fill="none" stroke="#9BAFC1"/><path d="M38 128 L120 61 L228 80" stroke="#507BA6" stroke-width="8" fill="none" stroke-linecap="round" stroke-linejoin="round"/><path d="M38 128 L113 44 L222 36" stroke="#C88141" stroke-width="6" stroke-dasharray="9 5" fill="none" stroke-linecap="round"/><circle cx="38" cy="128" r="6" fill="#6C8094"/><circle cx="120" cy="61" r="5" fill="white" stroke="#507BA6"/><circle cx="113" cy="44" r="5" fill="white" stroke="#C88141"/><circle cx="228" cy="80" r="5" fill="#507BA6"/><circle cx="222" cy="36" r="5" fill="#C88141"/><path d="M228 80 L222 36 M222 36 l-4 9 m4 -9 l6 8" fill="none" stroke="#B54B43" stroke-width="2"/><text x="236" y="60" font-size="16" fill="#B54B43" font-family="Times New Roman,serif" font-style="italic">Δp</text><text x="182" y="112" font-size="16" fill="#507BA6">参考构型</text><text x="156" y="22" font-size="16" fill="#B16A36">预测构型</text></svg>',
        notes="理论推导示例；f 可堆叠左右末端位置，J 为对应位置雅可比。二连杆图为示意，非真实机器人轨迹。局部近似不等同于全局误差保证；具体动作解码与损失权重需核对实现。")
