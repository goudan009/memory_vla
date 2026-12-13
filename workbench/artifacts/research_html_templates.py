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
 "agenda":{"id":"agenda","revision":2,"status":"pending_review","title":"汇报目录 / 章节过渡","inputs":["chapters","active","directory_page"],"style":{"background":"#FFFFFF","header_color":"#00468C","number_bg":"#A6A6A6","topic_bg":"#F2F2F2","topic_border":"#BFBFBF","active_color":"#C00000","inactive_number":"#FFFFFF","inactive_topic":"#4472C4","canvas":[480,270],"items_per_page":7}}
}
def manifest(root):
    path=Path(root)/"reference.pptx"
    return {"templates":SPEC,"reference_available":path.is_file(),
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

def render(root,template,parameters):
    if not isinstance(parameters,dict):raise ValueError("parameters must be an object")
    if template=="cover":return cover(root,**parameters)
    if template=="agenda":return agenda(root,**parameters)
    raise ValueError("unknown HTML template")

def apply(store,report_id,expected_revision,page,template,parameters):
    result=render(store.root,template,parameters)
    m=store.manifest(report_id)
    if m["latest"]!=expected_revision:raise ValueError("revision changed; reload before editing")
    refs=list(m["versions"][-1].get("references",[]))
    refs=[r for r in refs if not (isinstance(r,dict) and r.get("type")=="html_template" and r.get("page")==page)]
    refs.append({"type":"html_template","page":page,"template":template,"revision":result["template_revision"],"parameters":parameters})
    return store.update(report_id,expected_revision,page,slide_html=result["html"],references=refs,
                        reason="Apply HTML template "+template)
