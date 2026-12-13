"""Structured, editable SVG mathematics and numbered derivation cards.
No image dependencies, external services or invented equations.
"""
from html import escape
import math
from workbench.artifacts.research_diagram_elements import rect,text,arrow,shell,font,txt
from dataclasses import dataclass

@dataclass
class MathBox:
    width:float
    above:float
    below:float
    svg:str
def shift(box,x,y):
    return f'<g transform="translate({x:.4f} {y:.4f})">{box.svg}</g>'
def math_box(expr,fs=24,depth=0):
    if depth>12:raise ValueError("formula nesting exceeds limit")
    if isinstance(expr,str):
        if len(expr)>250:raise ValueError("formula text too long")
        # Deterministic font metrics: ensure measured box and actual glyph
        # advance agree, without needing a font service on the backend.
        import unicodedata
        def advance(c):
            if unicodedata.combining(c):return 0
            if c in " .,:;!il":return .30
            if c in "()[]{}":return .36
            if c in "MWℳ∑√":return .86
            if c.isupper():return .71
            if c.isdigit():return .52
            if c.isalpha():return .53
            return .65
        w=max(sum(advance(c) for c in expr)*fs,fs*.12)
        italic=len(expr)==1 and expr.isalpha() or (len(expr)==2 and unicodedata.combining(expr[-1]))
        mark=f' font-style="italic"' if italic else ""
        # SVG collapses ordinary leading/trailing spaces unless xml:space is set.
        # Preserve them in each separately positioned mathematical atom.
        glyph=f'<text x="0" y="0" font-family="Cambria Math,STIX Two Math,Georgia,serif" font-size="{fs}" fill="#171717" textLength="{w}" lengthAdjust="spacingAndGlyphs" xml:space="preserve"{mark}>{escape(expr)}</text>' if expr else ""
        return MathBox(w,fs*.84,fs*.24,glyph)
    if not isinstance(expr,dict) or len(expr)!=1:raise ValueError("invalid formula expression")
    k,v=next(iter(expr.items()))
    def sub(e,size=fs):return math_box(e,size,depth+1)
    if k=="row":
        if not isinstance(v,list) or not 1<=len(v)<=40:raise ValueError("invalid row")
        boxes=[sub(e) for e in v];x=0;parts=[]
        for b in boxes:parts.append(shift(b,x,0));x+=b.width
        return MathBox(x,max(b.above for b in boxes),max(b.below for b in boxes),"".join(parts))
    if k in ("sub","sup","scripts"):
        if not isinstance(v,list) or len(v)!=(3 if k=="scripts" else 2):raise ValueError("invalid scripts")
        b=sub(v[0]);lo=sub(v[1],fs*.66) if k in ("sub","scripts") else None
        hi=sub(v[-1],fs*.66) if k in ("sup","scripts") else None
        parts=[b.svg];a=b.above;d=b.below;w=b.width
        if lo:
            y=fs*.25+lo.above*.32;parts.append(shift(lo,b.width+fs*.04,y));d=max(d,y+lo.below);w=max(w,b.width+lo.width+fs*.04)
        if hi:
            y=-fs*.61;parts.append(shift(hi,b.width+fs*.04,y));a=max(a,hi.above-y);w=max(w,b.width+hi.width+fs*.04)
        return MathBox(w,a,d,"".join(parts))
    if k=="parens":
        inner=sub(v)
        # Stretch parentheses around a stacked fraction, not just the baseline.
        width=fs*.38;w=inner.width+2*width+fs*.12
        a=max(inner.above,fs*.84);d=max(inner.below,fs*.24)
        top=-a;bot=d;middle=(top+bot)/2
        left=f'<path d="M {width} {top} Q 0 {middle} {width} {bot}" fill="none" stroke="#171717" stroke-width="{fs*.055}"/>'
        right=f'<path d="M {w-width} {top} Q {w} {middle} {w-width} {bot}" fill="none" stroke="#171717" stroke-width="{fs*.055}"/>'
        return MathBox(w,a,d,left+shift(inner,width+fs*.06,0)+right)
    if k=="frac":
        if not isinstance(v,list) or len(v)!=2:raise ValueError("invalid fraction")
        n,d=[sub(e,fs*.88) for e in v];w=max(n.width,d.width)+fs*.28;bar=-fs*.24
        yn=bar-fs*.12-n.below;yd=bar+fs*.12+d.above
        return MathBox(w,n.above-yn,yd+d.below,shift(n,(w-n.width)/2,yn)+f'<line x1="0" y1="{bar}" x2="{w}" y2="{bar}" stroke="#171717" stroke-width="1.1"/>'+shift(d,(w-d.width)/2,yd))
    if k=="sqrt":
        b=sub(v,fs*.95);w=b.width+fs*.65
        return MathBox(w,b.above+fs*.15,b.below,text(0,0,"√",fs,"start","#171717",mathfont=True)+shift(b,fs*.6,0)+f'<line x1="{fs*.6}" y1="{-b.above-fs*.07}" x2="{w}" y2="{-b.above-fs*.07}" stroke="#171717" stroke-width="1"/>')
    if k=="matrix":
        if not isinstance(v,list) or not 1<=len(v)<=8 or any(not isinstance(r,list) or not 1<=len(r)<=8 for r in v) or len({len(r) for r in v})!=1:raise ValueError("invalid matrix")
        rows=[[sub(e,fs*.80) for e in r] for r in v]
        widths=[max(r[i].width for r in rows)+fs*.25 for i in range(len(rows[0]))]
        heights=[max(b.above+b.below for b in r)+fs*.2 for r in rows];height=sum(heights);w=sum(widths)+fs*.65;y=-height/2
        pieces=[f'<path d="M {fs*.22} {-height/2} H 0 V {height/2} H {fs*.22} M {w-fs*.22} {-height/2} H {w} V {height/2} H {w-fs*.22}" fill="none" stroke="#171717" stroke-width="1.3"/>']
        for r,hh in zip(rows,heights):
            x=fs*.32
            for b,ww in zip(r,widths):pieces.append(shift(b,x+(ww-b.width)/2,y+hh/2+(b.above-b.below)/2));x+=ww
            y+=hh
        return MathBox(w,height/2,height/2,"".join(pieces))
    raise ValueError("unknown math element: "+k)

def math_steps_svg(spec):
    if not isinstance(spec,dict):raise ValueError("formula steps must be an object")
    steps=spec.get("steps");direction=spec.get("direction","forward")
    if not isinstance(steps,list) or not 1<=len(steps)<=8 or direction not in ("forward","backward","both","none"):
        raise ValueError("invalid derivation")
    w=1600;gap=28;pad=2;header=47;card_h=230;h=card_h+34 if direction=="both" else card_h
    fractions=spec.get("widths",[1]*len(steps))
    if not isinstance(fractions,list) or len(fractions)!=len(steps) or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in fractions):raise ValueError("invalid card widths")
    widths=[(w-2*pad-gap*(len(steps)-1))*x/sum(fractions) for x in fractions]
    parts=[];x=pad
    for i,(step,cw) in enumerate(zip(steps,widths)):
        if not isinstance(step,dict):raise ValueError("invalid formula step")
        title=txt(step.get("title",""),60);equations=step.get("equations",[])
        explanations=step.get("explanations",[])
        if not isinstance(equations,list) or not 1<=len(equations)<=5 or not isinstance(explanations,list) or len(explanations)>3:raise ValueError("invalid formula card content")
        expl=[txt(e,100) for e in explanations]
        parts.append(rect(x,2,cw,card_h-4,"white","#A6BBD5",1.6,10))
        parts.append(rect(x+1,3,cw-2,header,"#DCEAF5","none",0,8))
        parts.append(f'<circle cx="{x+25}" cy="26" r="17" fill="#477BB6"/>')
        parts.append(text(x+25,33,str(i+1),22,color="white",bold=True))
        parts.append(text(x+49,33,title,font(title,cw-57,34,23),"start",bold=True))
        y0=header+12;y1=card_h-12-22*len(expl)
        boxes=[math_box(e,30) for e in equations]
        total=sum(b.above+b.below for b in boxes)+10*(len(boxes)-1)
        scale=min(1,(cw-22)/max(b.width for b in boxes),(y1-y0)/total)
        if scale<=0:raise ValueError("formula card too dense")
        y=y0+(y1-y0-total*scale)/2
        for b in boxes:
            left=x+(cw-b.width*scale)/2;baseline=y+b.above*scale
            parts.append(f'<g data-eq-w="{b.width}" data-eq-a="{b.above}" data-eq-b="{b.below}" transform="translate({left:.4f} {baseline:.4f}) scale({scale:.6f})">{b.svg}</g>')
            y+=(b.above+b.below+10)*scale
        for j,e in enumerate(expl):
            parts.append(text(x+12,card_h-12-22*(len(expl)-1-j),e,font(e,cw-24,26,19),"start",color="#344B62"))
        if i<len(steps)-1 and direction!="none":
            a=(x+cw+4,card_h/2);b=(x+cw+gap-4,card_h/2)
            parts.append(arrow([b,a] if direction=="backward" else [a,b],"backward" if direction=="backward" else "forward"))
        x+=cw+gap
    if direction=="both":
        parts.append(arrow([(w-20,card_h+4),(w-20,card_h+17),(20,card_h+17),(20,card_h+4)],"backward"))
        parts.append(text(w/2,card_h+32,txt(spec.get("backward_label","反向传播"),70),18,color="#C34A39"))
    return shell(w,h,parts)
def catalog():
    return {"revision":2,"expressions":["text","row","sub","sup","scripts","frac","sqrt","matrix","parens"],
            "card_fields":["title","equations","explanations"],"flow_directions":["none","forward","backward","both"],
            "example":{"steps":[{"title":"运动学误差","equations":[{"row":["δp = ",{"frac":["∂f","∂q"]}," δq"]}],"explanations":["J 为运动学雅可比矩阵"]}]}}
