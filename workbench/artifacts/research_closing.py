"""Simple academic closing pages, inheriting the original report masters."""
from html import escape
import unicodedata
from workbench.artifacts.research_html_templates import assets, logo, rect, text, wrap, body, label

def ending(root, *, message="感谢聆听", subtitle="敬请各位老师批评指正", notes=""):
    title = label(message, "message", 16)
    sub = label(subtitle, "subtitle", 30) if subtitle else ""
    a = assets(root)
    scene = ('<defs><linearGradient id="end-blue-fade"><stop offset="0" stop-color="#00468C"/><stop offset="1" stop-color="#F3F6FA"/></linearGradient>'
             '<linearGradient id="end-blue-reverse"><stop offset="0" stop-color="#F3F6FA"/><stop offset="1" stop-color="#00468C"/></linearGradient></defs>'
             + rect(0,26.25,336.12,1.8,"url(#end-blue-fade)")
             + rect(0,253.26,147.69,1.8,"url(#end-blue-fade)")
             + rect(332.31,253.26,147.69,1.8,"url(#end-blue-reverse)")
             + logo(a["lab"],165.69,241.35,147.69,23.82,(.09122,.38084,.06195,.42602))
             + logo(a["university"],351.23,1.96,135.41,52.19,(-.00002,0,-.05476,0))
             + text(240,133 if sub else 145,title,22,"#C00000","middle"))
    if sub:
        scene += text(240,163,sub,14,"#00468C","middle")
    return {"html":wrap("汇报结束",scene,notes),"template":"ending","template_revision":1}

def _lines(value, width, fs=9):
    value = str(value).strip()
    if not value or len(value)>110:
        raise ValueError("each summary item must contain 1–110 characters")
    out=[]; line=""; used=0
    for c in value:
        advance = fs*(1.05 if unicodedata.east_asian_width(c) in ("F","W","A") else .72)
        if used+advance>width and line:
            out.append(line); line=""; used=0
        line+=c; used+=advance
    if line: out.append(line)
    return out

def summary_plan(root, *, groups, title="总结与展望", subtitle="工作总结与下一步计划",
                 intro_text=None, summary=None, text_pt=22, border="none", summary_style="green", notes=""):
    if not isinstance(groups,list) or not 1<=len(groups)<=3:
        raise ValueError("provide 1–3 summary groups")
    options=dict(title=title,subtitle=subtitle,intro_text=intro_text,summary=summary,
                 text_pt=text_pt,border=border,summary_style=summary_style,notes=notes)
    master=body(root,**options)
    _,_,w,h=master["content_bounds"]
    fs=9; lh=12; pad=5; gap=4
    sections=[]
    for group in groups:
        if not isinstance(group,dict): raise ValueError("invalid group")
        heading=label(group.get("heading"),"heading",6)
        items=group.get("items")
        if not isinstance(items,list) or not 1<=len(items)<=3 or any(not isinstance(v,str) for v in items):
            raise ValueError("each section needs 1–3 text items")
        lines=[_lines(v,w-103,fs) for v in items]
        height=max(28,2*pad+sum(len(v)*lh for v in lines)+gap*(len(lines)-1))
        sections.append((heading,lines,height))
    minimum=sum(v[2] for v in sections)+8*(len(sections)-1)
    if minimum>h-8: raise ValueError("summary content too dense; shorten or split page")
    # Equal extra spacing; no text shrinking.
    extra=(h-8-minimum)/len(sections)
    y=4; scene=[]
    for i,(heading,lines,minimum_height) in enumerate(sections):
        sh=minimum_height+extra
        scene.append(rect(4,y+3,2,sh-6,"#00468C"))
        scene.append(text(12,y+sh/2+4,heading,11,"#00468C"))
        yy=y+(sh-(sum(len(v)*lh for v in lines)+gap*(len(lines)-1)))/2+fs
        for item in lines:
            scene.append(f'<circle cx="92" cy="{yy-3:g}" r="1.5" fill="#00468C"/>')
            for line in item:
                scene.append(f'<text x="98" y="{yy:g}" font-size="{fs}" fill="#171717">{escape(line)}</text>')
                yy+=lh
            yy+=gap
        if i<len(sections)-1:
            scene.append(f'<line x1="10" y1="{y+sh+4:g}" x2="{w-6}" y2="{y+sh+4:g}" stroke="#B9C7D7" stroke-width=".5"/>')
        y+=sh+8
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">'+''.join(scene)+'</svg>'
    result=body(root,body_svg=svg,**options)
    result.update(template="summary_plan",template_revision=1,master_revision=4)
    return result
