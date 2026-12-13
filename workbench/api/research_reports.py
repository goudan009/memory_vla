"""Narrow HTTP adapter for research reports; never serves arbitrary local paths."""
from __future__ import annotations
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import zipfile
from workbench.artifacts.research_reports import ReportStore, Conflict, dispatch, MAX_HTML, MAX_PPTX

def store(root):
    return ReportStore(Path(root)/"outputs"/"research_reports")

def send(handler,body,ctype,download=None,sandbox=False):
    handler.send_response(200)
    handler.send_header("Content-Type",ctype)
    handler.send_header("Content-Length",str(len(body)))
    handler.send_header("Cache-Control","no-store")
    handler.send_header("X-Content-Type-Options","nosniff")
    if download: handler.send_header("Content-Disposition",f'attachment; filename="{download}"')
    if sandbox:
        handler.send_header("Content-Security-Policy",
            "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; media-src data: blob:; font-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'self'")
        handler.send_header("Referrer-Policy","no-referrer")
    handler.end_headers()
    handler.wfile.write(body)

def error(handler,exc):
    status=409 if isinstance(exc,Conflict) else 404 if isinstance(exc,FileNotFoundError) else 400
    handler._json({"error":str(exc)[:300]},status)

def playback(source):
    # Parent/child page selection without granting the uploaded document same-origin access.
    bridge = """<script>(()=>{const pages=[...document.querySelectorAll('section.slide')];
let index=0;const native=typeof window.go==='function'?window.go:null;
function show(k){index=Math.max(0,Math.min(pages.length-1,k));
if(native){native(index)}else{pages.forEach((s,i)=>{s.style.display=i===index?'block':'none';if(i!==index)s.querySelectorAll('video').forEach(v=>v.pause())})}
if(parent!==window)parent.postMessage({type:'research-report-page',page:index+1},'*')}
window.go=show;window.addEventListener('message',e=>{if(e.source===parent&&e.data?.type==='research-report-go'&&Number.isInteger(e.data.page))show(e.data.page-1)});
if(!native){document.addEventListener('keydown',e=>{if(['ArrowRight','PageDown'].includes(e.key))show(index+1);else if(['ArrowLeft','PageUp'].includes(e.key))show(index-1)})}show(0)})();</script>"""
    import re
    m=list(re.finditer(r"</body\s*>",source,re.I))
    if m:
        i=m[-1].start()
        return source[:i]+bridge+source[i:]
    return source+bridge

def get(handler,root):
    url=urlparse(handler.path)
    route=url.path
    if route!="/research-reports" and not route.startswith("/api/research-reports/"):
        return False
    try:
        if route=="/research-reports":
            send(handler,(Path(root)/"workbench/ui/research_reports.html").read_bytes(),"text/html; charset=utf-8")
            return True
        q={k:v[0] for k,v in parse_qs(url.query).items()}
        action=route.rsplit("/",1)[-1]
        s=store(root)
        if action=="reference":
            send(handler,(s.root/"reference.pptx").read_bytes(),
                 "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                 download="tju-reference.pptx")
        elif action in ("play","export","layout"):
            if action=="layout":
                layout=next((x for x in s.template()["layouts"] if x["id"]==q.get("layout")),None)
                if not layout: raise ValueError("unknown layout")
                _,_,source=s.read("2026-12-14",1)
                from workbench.artifacts.research_reports import parse
                spans=parse(source)
                if len(spans)<layout["page"]: raise ValueError("example not available")
                selected=spans[layout["page"]-1]
                source=source[:spans[0]["start"]]+source[selected["start"]:selected["end"]]+source[spans[-1]["end"]:]
                send(handler,playback(source).encode(),"text/html; charset=utf-8",sandbox=True)
            else:
                m,rev,source=s.read(q["report_id"],int(q["revision"]) if "revision" in q else None)
                send(handler,(playback(source) if action=="play" else source).encode(),"text/html; charset=utf-8",
                     download=f"{m['id']}-v{rev}.html" if action=="export" else None,sandbox=True)
        else:
            for k in ("revision","page","offset","limit"):
                if k in q: q[k]=int(q[k])
            handler._json(dispatch(s,action,q))
    except (ValueError,KeyError,TypeError,OSError,zipfile.BadZipFile) as exc: error(handler,exc)
    return True

def post(handler,root):
    route=urlparse(handler.path).path
    if not route.startswith("/api/research-reports/"): return False
    try:
        origin=handler.headers.get("Origin")
        if origin and urlparse(origin).netloc!=handler.headers.get("Host"):
            raise ValueError("same-origin submission required")
        length=int(handler.headers.get("Content-Length","0"))
        action=route.rsplit("/",1)[-1]
        if action not in ("reference","save","update","restore"): raise ValueError("unknown write action")
        if not 0<length<=(MAX_PPTX if action=="reference" else MAX_HTML*2):
            raise ValueError("request size out of range")
        mime=handler.headers.get("Content-Type","").split(";")[0]
        if mime!=("application/octet-stream" if action=="reference" else "application/json"):
            raise ValueError("invalid content type")
        body=handler.rfile.read(length)
        s=store(root)
        result=s.reference(body) if action=="reference" else dispatch(s,action,json.loads(body))
        handler._json(result)
    except (ValueError,KeyError,TypeError,OSError,zipfile.BadZipFile) as exc:
        handler.close_connection=True
        error(handler,exc)
    return True
