"""Bounded PPTX bridge. Keep native OOXML and never silently replace it with HTML."""
from __future__ import annotations
import base64
import copy
import io
import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from html import escape
from pathlib import PurePosixPath
from workbench.artifacts.research_reports import MAX_PPTX, parse

P="http://schemas.openxmlformats.org/presentationml/2006/main"
R="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
A="http://schemas.openxmlformats.org/drawingml/2006/main"
PKG="http://schemas.openxmlformats.org/package/2006/relationships"
PRES="ppt/presentation.xml"
RELS="ppt/_rels/presentation.xml.rels"
S="http://www.w3.org/2000/svg"
XL="http://www.w3.org/1999/xlink"
NS={"p":P,"a":A,"r":R}
MAX_UNPACK=512*1024*1024
MIME="application/vnd.openxmlformats-officedocument.presentationml.presentation"

def xml(data):
    if len(data)>32*1024*1024 or re.search(br"<!DOCTYPE|<!ENTITY",data,re.I):
        raise ValueError("unsafe or oversized XML")
    try: return ET.fromstring(data)
    except ET.ParseError as exc: raise ValueError("invalid XML") from exc

def open_package(data):
    if not isinstance(data,bytes) or not 0<len(data)<=MAX_PPTX:
        raise ValueError("PPTX size out of range")
    z=zipfile.ZipFile(io.BytesIO(data))
    infos=z.infolist()
    names=[i.filename for i in infos]
    if len(infos)>20000 or len(set(names))!=len(names) or sum(i.file_size for i in infos)>MAX_UNPACK:
        z.close()
        raise ValueError("oversized or ambiguous PPTX package")
    if any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n for n in names):
        z.close()
        raise ValueError("invalid package path")
    if "[Content_Types].xml" not in names or PRES not in names or RELS not in names:
        z.close()
        raise ValueError("missing PPTX package parts")
    if any("vbaproject" in n.lower() for n in names):
        z.close()
        raise ValueError("macro-enabled file is not supported")
    return z

def rel_target(source,target):
    if not target or "\\" in target or ":" in target: raise ValueError("invalid relationship target")
    n=target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(posixpath.dirname(source),target))
    if n.startswith("../") or n=="..": raise ValueError("invalid relationship target")
    return n

def slide_records(z):
    root=xml(z.read(PRES))
    ids=root.find(f"{{{P}}}sldIdLst")
    rels={x.get("Id"):x for x in xml(z.read(RELS))}
    if ids is None or not 1<=len(ids)<=200: raise ValueError("expected 1–200 slides")
    records=[]
    for i,item in enumerate(ids):
        rel=rels[item.get(f"{{{R}}}id")]
        if rel.get("TargetMode")=="External" or not rel.get("Type","").endswith("/slide"):
            raise ValueError("invalid slide relationship")
        path=rel_target(PRES,rel.get("Target"))
        slide=xml(z.read(path))
        paragraphs=["".join(x.itertext()) for x in slide.findall(".//a:p/a:r/a:t",NS)]
        title=next((t.strip() for t in paragraphs if t.strip()),f"第 {i+1} 页")
        notes=""
        relpath=posixpath.join(posixpath.dirname(path),"_rels",posixpath.basename(path)+".rels")
        if relpath in z.namelist():
            for nr in xml(z.read(relpath)):
                if nr.get("TargetMode")!="External" and nr.get("Type","").endswith("/notesSlide"):
                    n=xml(z.read(rel_target(path,nr.get("Target"))))
                    bodies=[]
                    for shape in n.findall(".//p:sp",NS):
                        ph=shape.find(".//p:ph",NS)
                        if ph is not None and ph.get("type")=="body":
                            bodies.extend("".join(t.text or "" for t in p.findall(".//a:t",NS))
                                          for p in shape.findall(".//a:p",NS))
                    notes="\n".join(bodies)
                    break
        records.append({"page":i+1,"title":title[:200],"notes":notes[:30000],
                        "text":paragraphs[:250],"path":path})
    return root,ids,records

def inspect(data):
    with open_package(data) as z:
        root,_,records=slide_records(z)
        size=root.find(f"{{{P}}}sldSz")
        return {"slides":records,"pages":len(records),
                "canvas_emu":[int(size.get("cx")),int(size.get("cy"))] if size is not None else None}

def select_native(data,pages):
    """Reorder/select native slides from ONE source. Never redact: unused OOXML parts remain."""
    with open_package(data) as z:
        root,ids,records=slide_records(z)
        if not isinstance(pages,list) or not 1<=len(pages)<=len(records) or any(
            type(p) is not int or not 1<=p<=len(records) for p in pages) or len(set(pages))!=len(pages):
            raise ValueError("select distinct native slide numbers")
        if pages==list(range(1,len(records)+1)): return data
        # Modify only the slide order list; retain XML prefixes, extensions, and original parts.
        original=z.read(PRES)
        # OOXML may use extension prefixes in mc:Ignorable. A DOM keeps these intact.
        from xml.dom import minidom
        doc=minidom.parseString(original)
        nodes=doc.getElementsByTagNameNS(P,"sldIdLst")
        if len(nodes)!=1: raise ValueError("invalid slide list")
        node=nodes[0]
        originals=[c for c in node.childNodes if c.nodeType==c.ELEMENT_NODE and c.namespaceURI==P and c.localName=="sldId"]
        if len(originals)!=len(records): raise ValueError("invalid slide list length")
        for c in originals: node.removeChild(c)
        for p in pages: node.appendChild(originals[p-1])
        # Custom shows can reference omitted slides. Fail closed rather than corrupt them.
        if doc.getElementsByTagNameNS(P,"custShowLst") or any(n.localName=="sectionLst" for n in doc.getElementsByTagName("*")):
            raise ValueError("custom shows require native PowerPoint page reuse")
        out=io.BytesIO()
        with zipfile.ZipFile(out,"w") as dst:
            for info in z.infolist():
                dst.writestr(info,doc.toxml(encoding="utf-8") if info.filename==PRES else z.read(info))
        return out.getvalue()

def outline_html(info):
    """Honest fallback when no rendered preview was supplied. Not a visual conversion."""
    sections=[]
    for s in info["slides"]:
        title=escape(s["title"],quote=True)
        notes=escape(s["notes"],quote=True)
        text="".join("<p>"+escape(t)+"</p>" for t in s["text"][:25])
        sections.append(f'<section class="slide" data-title="{title}" data-notes="{notes}"><h2>{title}</h2><small>PPTX 文本预览 · 非原版排版 · 下载原件查看图片、公式及视频</small>{text}</section>')
    return '<!doctype html><html><head><meta charset="utf-8"><style>body{margin:0;background:#e6ebf0;font:20px Microsoft YaHei,sans-serif}.slide{display:none;background:white;box-sizing:border-box;width:100%;height:100vh;padding:4%;overflow:auto}.slide:first-child{display:block}h2{color:#00468c;border-bottom:2px solid #00468c}small{color:#a54d36}p{margin:7px 0}</style></head><body>'+''.join(sections)+'</body></html>'

def rendered_preview(data,info):
    """Optional offline LO/Poppler rendering. No host workspace, network or user profile.
    Original bytes are never modified; missing/failed renderer explicitly falls back.
    """
    import os
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path
    tools=[shutil.which(x) for x in ("bwrap","libreoffice","pdftoppm")]
    if not all(tools): return None
    bwrap,lo,poppler=tools
    # One isolated temporary directory; no project, SSH keys, GPU or local agent.
    try:
        with tempfile.TemporaryDirectory(prefix="research-pptx-") as tmp:
            work=Path(tmp)
            (work/"source.pptx").write_bytes(data)
            mounts=[]
            for path in ("/usr","/bin","/sbin","/lib","/lib64","/etc/fonts","/etc/ld.so.cache"):
                if os.path.exists(path): mounts.extend(["--ro-bind",path,path])
            sandbox=[bwrap,"--unshare-all","--die-with-parent","--new-session",*mounts,
                     "--proc","/proc","--dev","/dev","--tmpfs","/tmp","--dir","/home",
                     "--bind",tmp,"/work","--chdir","/work","--setenv","HOME","/tmp",
                     "--setenv","XDG_CACHE_HOME","/tmp","--setenv","LANG","C.UTF-8","--"]
            subprocess.run(sandbox+[lo,"-env:UserInstallation=file:///tmp/lo-profile","--headless",
                                    "--convert-to","pdf","--outdir","/work","/work/source.pptx"],
                           check=True,timeout=60,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            subprocess.run(sandbox+[poppler,"-jpeg","-jpegopt","quality=88","-scale-to","1280",
                                    "/work/source.pdf","/work/page"],
                           check=True,timeout=60,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            files=sorted(work.glob("page-*.jpg"),key=lambda p:int(p.stem.rsplit("-",1)[-1]))
            if len(files)!=info["pages"] or sum(p.stat().st_size for p in files)>22*1024*1024:
                return None
            slides=[]
            for record,p in zip(info["slides"],files):
                title=escape(record["title"],quote=True); notes=escape(record["notes"],quote=True)
                image=base64.b64encode(p.read_bytes()).decode("ascii")
                slides.append(f'<section class="slide" data-title="{title}" data-notes="{notes}"><img alt="{title}" src="data:image/jpeg;base64,{image}"></section>')
            return '<!doctype html><html><head><meta charset="utf-8"><style>body{margin:0;background:#24272c}.slide{display:none;width:100vw;height:100vh}.slide:first-child{display:block}.slide img{width:100%;height:100%;object-fit:contain;display:block}</style></head><body>'+''.join(slides)+'</body></html>'
    except (OSError,ValueError,subprocess.SubprocessError):
        return None

def data_uri(value,types,limit=MAX_PPTX):
    if not isinstance(value,str): raise ValueError("missing embedded media")
    m=re.fullmatch(r"data:([^;,]+);base64,([A-Za-z0-9+/=\r\n]+)",value)
    if not m or m[1] not in types: raise ValueError("only supported embedded media is allowed")
    blob=base64.b64decode(re.sub(r"\s","",m[2]),validate=True)
    if not 0<len(blob)<=limit: raise ValueError("media size out of range")
    return blob

def checked_svg(raw):
    e=xml(raw.encode())
    if e.tag!=f"{{{S}}}svg": raise ValueError("expected SVG")
    allowed={"svg","defs","marker","g","rect","path","circle","ellipse","line","polyline","polygon","text","tspan","image","clipPath","linearGradient","radialGradient","stop"}
    for node in e.iter():
        tag=node.tag.split("}")[-1]
        if tag not in allowed: raise ValueError("unsupported SVG element: "+tag)
        for k,v in list(node.attrib.items()):
            name=k.split("}")[-1]
            if name.startswith("on") or name=="style": raise ValueError("unsupported SVG style/event")
            if name=="href":
                if tag=="image":
                    data_uri(v,{"image/png","image/jpeg"})
                    node.attrib.pop(k)
                    node.set(f"{{{XL}}}href",v)
                elif not v.startswith("#"): raise ValueError("external SVG reference")
            if re.search(r"url\s*\(",v,re.I) and not re.fullmatch(r"url\(\s*#[\w.-]+\s*\)",v):
                raise ValueError("external SVG resource")
    return e

def dependencies():
    import importlib.util
    import shutil
    return {"offline_pptx_renderer":all(shutil.which(x) for x in ("bwrap","libreoffice","pdftoppm")),
            "python_pptx":importlib.util.find_spec("pptx") is not None,
            "cairosvg":importlib.util.find_spec("cairosvg") is not None,
            "html_export_mode":"native_text_grouped_graphics",
            "pptx_preview_mode":"offline_render_or_explicit_text_outline",
            "cross_deck_native_merge":False}

def export_html(source, pages=None, base=None, base_pages=None):
    """For our self-contained SVG report format, native simple text over grouped artwork.
    Original image slides remain pictures; unsupported layouts are rejected, not guessed.
    One optional native PPTX base can precede generated pages.
    """
    try:
        from pptx import Presentation
        from pptx.util import Emu, Pt
        from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
        from pptx.dml.color import RGBColor
        from pptx.enum.shapes import MSO_SHAPE
        import cairosvg
        from PIL import ImageColor
    except (ImportError,OSError) as exc:
        raise ValueError("HTML export requires python-pptx, CairoSVG and system Cairo: "+str(exc)) from exc
    from html.parser import HTMLParser
    spans=parse(source)
    pages=list(range(1,len(spans)+1)) if pages is None else pages
    if not isinstance(pages,list) or not pages or len(pages)>200 or any(type(i) is not int or not 1<=i<=len(spans) for i in pages):
        raise ValueError("invalid HTML page selection")
    if base is not None:
        # Validate selection, then drop excluded slide relationships before adding
        # new pages. Avoid duplicate slide partnames during python-pptx renaming.
        select_native(base,base_pages)
        prs=Presentation(io.BytesIO(base))
        ids=prs.slides._sldIdLst
        originals=list(ids)
        for item in originals:
            ids.remove(item)
        for i,item in enumerate(originals,1):
            if i not in base_pages: prs.part.drop_rel(item.rId)
        for i in base_pages: ids.append(originals[i-1])
        # Initialize slide part renaming only after excluding unused relations.
        prs.part.rename_slide_parts([item.rId for item in ids])
        if abs(prs.slide_width/prs.slide_height-16/9)>.01:
            raise ValueError("native base must be 16:9")
    else:
        prs=Presentation()
        prs.slide_width=12192000
        prs.slide_height=6858000
    blank=min(prs.slide_layouts,key=lambda layout:len(layout.placeholders),default=None)
    if blank is None: raise ValueError("native base has no usable layout")
    W,H=int(prs.slide_width),int(prs.slide_height)
    def x(v): return Emu(round(float(v)*W/480))
    def y(v): return Emu(round(float(v)*H/270))
    def color(s): return RGBColor(*ImageColor.getrgb(s)[:3])
    class Media(HTMLParser):
        def __init__(self,part):
            super().__init__();self.items=[];self.feed(part)
        def handle_starttag(self,tag,attrs):
            a=dict(attrs)
            if tag in ("img","video"): self.items.append((tag,a))
    def text_shape(slide,node):
        a=node.attrib
        if node.tag!=f"{{{S}}}text" or len(node) or not node.text or "transform" in a:
            return False
        if not all(k in a for k in ("x","y","font-size")): return False
        try:
            xx,yy,fs=float(a["x"]),float(a["y"]),float(a["font-size"])
            if not 0<fs<=100 or not 0<=xx<=480 or not 0<=yy<=270: return False
            anchor=a.get("text-anchor","start")
            if anchor not in ("start","middle","end"): return False
            left=xx if anchor=="start" else 0 if anchor=="end" else max(0,xx-min(xx,480-xx))
            width=480-xx if anchor=="start" else xx if anchor=="end" else 2*min(xx,480-xx)
            if width<=0: return False
            c=color(a.get("fill","#000000"))
        except (TypeError,ValueError): return False
        sh=slide.shapes.add_textbox(x(left),y(max(0,yy-fs*.98)),x(width),y(fs*1.36))
        tf=sh.text_frame;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
        tf.word_wrap=False;tf.vertical_anchor=MSO_ANCHOR.MIDDLE
        p=tf.paragraphs[0];p.alignment={"start":PP_ALIGN.LEFT,"middle":PP_ALIGN.CENTER,"end":PP_ALIGN.RIGHT}[anchor]
        r=p.add_run();r.text=node.text
        r.font.name=a.get("font-family","Microsoft YaHei").split(",")[0]
        if r.font.name=="serif":r.font.name="Cambria Math"
        r.font.size=Pt(fs*H/270/12700);r.font.bold=a.get("font-weight","") in ("bold","600","650","700","750","800")
        r.font.color.rgb=c
        return True
    for i in pages:
        sp=spans[i-1];part=source[sp["start"]:sp["end"]]
        slide=prs.slides.add_slide(blank)
        for placeholder in list(slide.placeholders):
            placeholder._element.getparent().remove(placeholder._element)
        svg=re.search(r"<svg\b.*?</svg\s*>",part,re.S|re.I)
        if svg:
            tree=checked_svg(svg.group())
            if tree.get("viewBox")!="0 0 480 270": raise ValueError("unsupported SVG viewBox")
            # Native text overlays must follow the picture. Other artwork is retained in one image.
            graphic=copy.deepcopy(tree)
            editable=[]
            for a,b in zip(list(tree),list(graphic)):
                if a.tag==f"{{{S}}}text" and len(a)==0 and a.text and "transform" not in a.attrib:
                    editable.append((a,b))
            # Test eligibility by generating native text in the slide, then put picture behind it.
            for a,b in editable:
                if text_shape(slide,a): graphic.remove(b)
            # Strict validation above forbids external resources and arbitrary scripts.
            ET.register_namespace("",S);ET.register_namespace("xlink",XL)
            png=cairosvg.svg2png(bytestring=ET.tostring(graphic),output_width=1920,output_height=1080,unsafe=False)
            pic=slide.shapes.add_picture(io.BytesIO(png),0,0,width=W,height=H)
            pic._element.getparent().remove(pic._element)
            slide.shapes._spTree.insert(2,pic._element)
        else:
            media=Media(part).items
            images=[a for tag,a in media if tag=="img" and "original-image" in a.get("class","").split()]
            if len(images)!=1: raise ValueError(f"unsupported HTML page {i}; use the original HTML")
            slide.shapes.add_picture(io.BytesIO(data_uri(images[0].get("src"),{"image/png","image/jpeg"})),0,0,width=W,height=H)
            for tag,a in media:
                if tag!="video": continue
                values=dict(re.findall(r"(left|top|width|height)\s*:\s*([\d.]+)%",a.get("style","")))
                if set(values)!={"left","top","width","height"}: raise ValueError("video requires percentage position")
                pos=[float(values[k])/100 for k in ("left","top","width","height")]
                if any(v<0 or v>1 for v in pos) or pos[2]<=0 or pos[3]<=0: raise ValueError("invalid video bounds")
                movie=data_uri(a.get("src"),{"video/mp4"})
                poster=data_uri(a.get("poster"),{"image/png","image/jpeg"})
                slide.shapes.add_movie(io.BytesIO(movie),Emu(int(pos[0]*W)),Emu(int(pos[1]*H)),
                    Emu(int(pos[2]*W)),Emu(int(pos[3]*H)),poster_frame_image=io.BytesIO(poster),mime_type="video/mp4")
            patch=re.search(r'<div class="datepatch"[^>]*>([^<]*)</div>',part)
            if patch:
                from html import unescape
                sh=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Emu(int(.368*W)),Emu(int(.69*H)),Emu(int(.52*W)),Emu(int(.14*H)))
                sh.fill.solid();sh.fill.fore_color.rgb=RGBColor(255,255,255);sh.line.fill.background()
                sh.text_frame.text=unescape(patch[1])
                sh.text_frame.paragraphs[0].runs[0].font.size=Pt(25)
        slide.notes_slide.notes_text_frame.text=sp["notes"]
    out=io.BytesIO();prs.save(out)
    result=out.getvalue()
    inspect(result)
    return result
