"""Independent, versioned research presentation store (no job/GPU dependency)."""
from __future__ import annotations
import base64
import contextlib
import datetime
import fcntl
import hashlib
from html import escape
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import uuid
import zipfile

MAX_HTML = 32 * 1024 * 1024
MAX_PPTX = 64 * 1024 * 1024
ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}\Z")
STYLE = {"id":"tju-robotics-v1","name":"TJU Robotics Academic V1.0","aspect":"16:9",
         "canvas":[1280,720],"background":"#ffffff","title_color":"#00468c",
         "subtitle_color":"#507f32","title_font":"Microsoft YaHei","title_pt":36,
         "reference":"2026.11.16-王宇辉(1).pptx",
         "layouts":[{"id":k,"page":p,"label":n} for k,p,n in [
             ("cover",1,"封面"),("agenda",2,"目录"),("architecture",5,"网络架构"),
             ("baseline",7,"实验基线"),("diagnosis",9,"问题诊断"),
             ("kinematics",11,"机械与运动学"),("derivation",12,"数学推导"),
             ("results",13,"实验结果"),("roadmap",15,"研究路线")]],
         "rules":["保留实验室页眉与校徽","优先真实实验素材","示意与实测明确区分",
                  "每页一个核心科研问题","详细说明进入备注","不覆盖历史汇报"]}

class Conflict(ValueError):
    pass

class Slides(HTMLParser):
    """Find exact spans of section.slide without reserializing embedded SVG/video."""
    def __init__(self, source):
        super().__init__(convert_charrefs=False)
        self.source=source
        self.offsets=[0]
        for m in re.finditer("\n",source): self.offsets.append(m.end())
        self.slides=[]
        self.active=None
        self.depth=0
        self.feed(source)
        self.close()
        if self.active is not None: raise ValueError("unclosed slide section")
    def pos(self):
        line,col=self.getpos()
        return self.offsets[line-1]+col
    def handle_starttag(self,tag,attrs):
        if tag!="section": return
        a=dict(attrs)
        if self.active is not None:
            self.depth+=1
        elif "slide" in (a.get("class") or "").split():
            start=self.pos()
            self.active={"start":start,"head_end":start+len(self.get_starttag_text()),
                         "title":a.get("data-title") or "未命名","notes":a.get("data-notes") or ""}
            self.depth=1
    def handle_endtag(self,tag):
        if tag=="section" and self.active is not None:
            self.depth-=1
            if not self.depth:
                end=self.source.find(">",self.pos())+1
                self.slides.append(dict(self.active,end=end))
                self.active=None

def parse(source):
    if not isinstance(source,str) or not 0<len(source.encode("utf-8"))<=MAX_HTML:
        raise ValueError("HTML size out of range")
    slides=Slides(source).slides
    if not 1<=len(slides)<=200: raise ValueError("expected 1–200 section.slide elements")
    return slides

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def ident(value):
    if not isinstance(value,str) or not ID.fullmatch(value): raise ValueError("invalid report id")
    return value

def integer(value, low, high):
    if type(value) is not int or not low<=value<=high: raise ValueError("integer out of range")
    return value

class ReportStore:
    def __init__(self, root):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
    @contextlib.contextmanager
    def lock(self):
        with (self.root/".lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            yield
    def folder(self,report_id):
        return self.root/ident(report_id)
    def manifest(self,report_id):
        return json.loads((self.folder(report_id)/"manifest.json").read_text())
    @staticmethod
    def atomic(path, data):
        tmp=path.with_name("."+path.name+"."+uuid.uuid4().hex)
        try:
            with tmp.open("wb") as f:
                f.write(data)
                f.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    def list(self):
        reports=[]
        for p in sorted(self.root.glob("*/manifest.json")):
            reports.append(json.loads(p.read_text()))
        return {"reports":sorted(reports,key=lambda x:x["date"],reverse=True),
                "template":self.template()}
    def template(self):
        p=self.root/"reference.pptx"
        examples={}
        try:
            m=self.manifest("2026-12-14")
            examples={"report_id":"2026-12-14","revision":1,"layouts":STYLE["layouts"]}
        except FileNotFoundError: pass
        return dict(STYLE,reference_available=p.is_file(),examples=examples)
    def reference(self,data):
        if not 0<len(data)<=MAX_PPTX: raise ValueError("invalid PPTX size")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if not {"[Content_Types].xml","ppt/presentation.xml"}<=set(z.namelist()):
                raise ValueError("invalid PPTX")
        with self.lock():
            p=self.root/"reference.pptx"
            if p.exists():
                if p.read_bytes()!=data: raise Conflict("reference locked; explicit migration required")
            else: self.atomic(p,data)
        return {"sha256":hashlib.sha256(data).hexdigest(),"size":len(data)}
    def read(self,report_id,revision=None):
        m=self.manifest(report_id)
        rev=m["latest"] if revision is None else integer(revision,1,m["latest"])
        source=(self.folder(report_id)/f"v{rev:04d}.html").read_text(encoding="utf-8")
        return m,rev,source
    def detail(self,report_id,revision=None):
        m,rev,source=self.read(report_id,revision)
        return {"report":m,"revision":rev,"slides":[{"page":i+1,"title":s["title"],"notes":s["notes"]}
                 for i,s in enumerate(parse(source))]}
    def save(self,report_id,source,expected_revision,title=None,date=None,reason="",references=None, *, native=None, preview_mode=None):
        slides=parse(source)
        ident(report_id)
        if report_id=="2026-12-14" and len(slides)!=15:
            raise ValueError("2026-12-14 report must retain 15 slides")
        if references is not None and (not isinstance(references,list) or len(json.dumps(references))>50000):
            raise ValueError("invalid references")
        with self.lock():
            folder=self.folder(report_id)
            try: m=self.manifest(report_id)
            except FileNotFoundError:
                if not title or not date: raise ValueError("title/date required on creation")
                datetime.date.fromisoformat(date)
                m={"id":report_id,"title":str(title)[:200],"date":date,"latest":0,"versions":[]}
            if type(expected_revision) is not int or expected_revision!=m["latest"]:
                raise Conflict("revision changed; reload before editing")
            rev=m["latest"]+1
            blob=source.encode("utf-8")
            digest=hashlib.sha256(blob).hexdigest()
            folder.mkdir(exist_ok=True)
            previous=m["versions"][-1] if m["versions"] else {}
            refs=references if references is not None else previous.get("references",[])
            version={"revision":rev,"sha256":digest,"created_at":now(),
                     "reason":str(reason)[:500],"pages":len(slides),"references":refs,
                     "format":"pptx" if native is not None else "html"}
            if native is not None:
                version.update(pptx_sha256=hashlib.sha256(native).hexdigest(),preview_mode=preview_mode)
                self.atomic(folder/f"v{rev:04d}.pptx",native)
            m["versions"].append(version)
            m["latest"]=rev
            m["pages"]=len(slides)
            self.atomic(folder/f"v{rev:04d}.html",blob)
            self.atomic(folder/"manifest.json",json.dumps(m,ensure_ascii=False,indent=2).encode())
            return m
    def update(self,report_id,expected_revision,page,notes=None,slide_html=None,reason="",references=None):
        m,rev,source=self.read(report_id,expected_revision)
        if rev!=m["latest"]: raise Conflict("revision changed; reload before editing")
        if m["versions"][rev-1].get("format")=="pptx":
            raise ValueError("edit the native PPTX in PowerPoint and import as a new revision")
        spans=parse(source)
        s=spans[integer(page,1,len(spans))-1]
        part=source[s["start"]:s["end"]]
        if slide_html is not None:
            repl=parse(slide_html)
            if len(repl)!=1 or slide_html[:repl[0]["start"]].strip() or slide_html[repl[0]["end"]:].strip():
                raise ValueError("replacement must be exactly one section.slide")
            part=slide_html
        if notes is not None:
            if not isinstance(notes,str) or len(notes)>30000: raise ValueError("notes too long")
            head=parse(part)[0]["head_end"]
            tag=part[:head]
            # Only the exact opening tag, never the rest of the slide.
            pattern=r'''(?i)\sdata-notes\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)'''
            tag=re.sub(pattern,"",tag,count=1)
            part=tag[:-1]+' data-notes="'+escape(notes,quote=True)+'">'+part[head:]
        if notes is None and slide_html is None: raise ValueError("nothing to update")
        return self.save(report_id,source[:s["start"]]+part+source[s["end"]:],expected_revision,
                         reason=reason,references=references)
    def restore(self,report_id,revision,expected_revision):
        m,rev,source=self.read(report_id,revision)
        version=m["versions"][rev-1]
        native=self.native(report_id,rev) if version.get("format")=="pptx" else None
        return self.save(report_id,source,expected_revision,reason=f"Restore v{rev}",
                         references=version.get("references",[]),native=native,preview_mode=version.get("preview_mode"))
    def native(self,report_id,revision=None):
        m=self.manifest(report_id)
        rev=m["latest"] if revision is None else integer(revision,1,m["latest"])
        version=m["versions"][rev-1]
        if version.get("format")!="pptx": raise ValueError("revision has no native PPTX")
        data=(self.folder(report_id)/f"v{rev:04d}.pptx").read_bytes()
        if hashlib.sha256(data).hexdigest()!=version["pptx_sha256"]:
            raise ValueError("native PPTX integrity check failed")
        return data
    def import_pptx(self,report_id,data,expected_revision,title=None,date=None,reason="",preview_html=None):
        from workbench.artifacts.research_pptx import inspect,outline_html,rendered_preview
        info=inspect(data)
        if preview_html is not None:
            if len(parse(preview_html))!=info["pages"]: raise ValueError("paired preview page count mismatch")
            source,mode=preview_html,"paired_html_unverified_visual_match"
        else:
            source=rendered_preview(data,info)
            mode="offline_rendered" if source is not None else "text_outline"
            if source is None: source=outline_html(info)
        return self.save(report_id,source,expected_revision,title,date,reason or "Import native PPTX",
                         native=data,preview_mode=mode)
    def pptx_export(self,report_id,revision=None,pages=None,base_report=None,base_revision=None,base_pages=None):
        from workbench.artifacts.research_pptx import export_html,select_native
        m,rev,source=self.read(report_id,revision)
        if m["versions"][rev-1].get("format")=="pptx":
            if base_report is not None: raise ValueError("cross-deck native merge is not supported")
            data=self.native(report_id,rev)
            return select_native(data,pages) if pages is not None else data
        base=None
        if base_report is not None:
            if not base_pages: raise ValueError("base page selection required")
            base=(self.root/"reference.pptx").read_bytes() if base_report=="reference" else self.native(base_report,base_revision)
        return export_html(source,pages,base,base_pages)
    def page(self,report_id,page,revision=None,offset=0,limit=24000):
        _,rev,source=self.read(report_id,revision)
        spans=parse(source)
        s=spans[integer(page,1,len(spans))-1]
        part=source[s["start"]:s["end"]]
        off=integer(offset,0,len(part))
        lim=integer(limit,1,24000)
        end=min(len(part),off+lim)
        return {"revision":rev,"page":page,"title":s["title"],"notes":s["notes"],
                "html":part[off:end],"next_offset":end if end<len(part) else None,"length":len(part)}

def dispatch(store,action,params):
    if action=="list": return store.list()
    if action=="template": return store.template()
    if action=="conversion":
        from workbench.artifacts.research_pptx import dependencies
        return dependencies()
    if action=="get": return store.detail(params["report_id"],params.get("revision"))
    if action=="page": return store.page(**params)
    if action=="save": return store.save(**params)
    if action=="update": return store.update(**params)
    if action=="restore": return store.restore(**params)
    raise ValueError("unknown report action")
