"""Offline TeX math typesetting with measured STIX (Times-style) glyph outlines.
No shell, TeX process, network, external font service or approximate text stretching.
"""
from functools import lru_cache
from html import escape
import re

FONT_POLICY={"math_family":"STIX","math_style":"Times New Roman-compatible serif",
             "roman_glyph_style":"Times-compatible STIXGeneral","engine":"matplotlib.mathtext",
             "output":"svg_paths","variable_style":"italic","operator_style":"upright",
             "external_font_dependency":False}

SYMBOLS={"ℳ":r"\mathcal{M}","ℒ":r"\mathcal{L}","δ":r"\delta ","Δ":r"\Delta ",
         "∂":r"\partial ","σ":r"\sigma ","τ":r"\tau ","θ":r"\theta ",
         "ε":r"\epsilon ","λ":r"\lambda ","∈":r"\in ","⊙":r"\odot ",
         "←":r"\leftarrow ","→":r"\rightarrow ","−":"-","≈":r"\approx ",
         "×":r"\times ","‖":r"\Vert ","√":r"\sqrt{}","∞":r"\infty ",
         "∑":r"\sum ","∇":r"\nabla ","ᵀ":r"^{\mathsf T}","²":"^{2}","³":"^{3}",
         "ₜ":"_{t}","ᵢ":"_{i}","⁺":"^{+}","₀":"_{0}","₁":"_{1}"}
OPERATORS={"softmax","MLP","TE","DiffusionDiT","sin","cos","tan","arg","max","min","log","exp","wk","FK","FM"}

def leaf(s):
    if len(s)>250:raise ValueError("formula text too long")
    out=[]
    for x in re.findall(r"[A-Za-z]+|.\u0303|.\u0302|.",s):
        if x in OPERATORS:out.append(r"\mathrm{"+x+"}")
        elif x.endswith("\u0303"):out.append(r"\tilde{"+x[:-1]+"}")
        elif x.endswith("\u0302"):out.append(r"\hat{"+x[:-1]+"}")
        elif x in SYMBOLS:out.append(SYMBOLS[x])
        elif x in "{}":out.append("\\"+x)
        elif x==" ":out.append(" ")
        elif x in ("\\","$","%","&","#","_"):out.append("\\"+x)
        else:out.append(x)
    return "".join(out)

def to_tex(expr,depth=0):
    if depth>12:raise ValueError("formula nesting exceeds limit")
    if isinstance(expr,str):return leaf(expr)
    if not isinstance(expr,dict) or len(expr)!=1:raise ValueError("invalid formula expression")
    k,v=next(iter(expr.items()))
    def sub(x):return to_tex(x,depth+1)
    if k=="tex":
        if not isinstance(v,str) or not 1<=len(v)<=2000 or "$" in v:
            raise ValueError("invalid TeX expression")
        return v
    if k=="row":
        if not isinstance(v,list) or not 1<=len(v)<=40:raise ValueError("invalid row")
        return "".join(sub(x) for x in v)
    if k in ("sub","sup","scripts"):
        if not isinstance(v,list) or len(v)!=(3 if k=="scripts" else 2):raise ValueError("invalid scripts")
        base="{"+sub(v[0])+"}"
        if k in ("sub","scripts"):base+="_{"+sub(v[1])+"}"
        if k in ("sup","scripts"):base+="^{"+sub(v[-1])+"}"
        return base
    if k=="frac":
        if not isinstance(v,list) or len(v)!=2:raise ValueError("invalid fraction")
        return r"\frac{"+sub(v[0])+"}{"+sub(v[1])+"}"
    if k=="sqrt":return r"\sqrt{"+sub(v)+"}"
    if k=="parens":return r"\left("+sub(v)+r"\right)"
    if k=="matrix":raise ValueError("matrix uses structured cell layout")
    raise ValueError("unknown math element: "+k)

def has_matrix(expr):
    if isinstance(expr,dict):
        return "matrix" in expr or any(has_matrix(v) for v in expr.values())
    if isinstance(expr,list):return any(has_matrix(v) for v in expr)
    return False

@lru_cache(maxsize=512)
def typeset(tex,fs):
    try:
        from matplotlib.textpath import TextPath
        from matplotlib.font_manager import FontProperties
        from matplotlib.path import Path
    except ImportError as exc:
        raise ValueError("Math typesetting requires matplotlib with its bundled STIX fonts") from exc
    if not tex.strip():return fs*.12,0,0,""
    try:
        p=TextPath((0,0),"$"+tex+"$",size=fs,
                   prop=FontProperties(math_fontfamily="stix"),usetex=False)
    except (ValueError,RuntimeError) as exc:
        raise ValueError("Unsupported TeX formula: "+str(exc)[:180]) from exc
    if not len(p.vertices):return fs*.12,0,0,""
    bbox=p.get_extents()
    def f(x):return f"{x:.4f}".rstrip("0").rstrip(".") or "0"
    commands=[]
    names={Path.MOVETO:"M",Path.LINETO:"L",Path.CURVE3:"Q",Path.CURVE4:"C",Path.CLOSEPOLY:"Z"}
    for vs,code in p.iter_segments(curves=True,simplify=False):
        if code==Path.CLOSEPOLY:commands.append("Z");continue
        commands.append(names[code]+" "+" ".join(f(v-bbox.x0 if i%2==0 else -v) for i,v in enumerate(vs)))
    # A single outline per expression. TeX is retained as semantic/editable source.
    svg='<g data-tex="'+escape(tex,quote=True)+'" data-math-font="STIX" data-math-pt="'+f(fs)+'"><path d="'+" ".join(commands)+'" fill="#171717"/></g>'
    return max(float(bbox.width),fs*.12),max(float(bbox.y1),0),max(float(-bbox.y0),0),svg
