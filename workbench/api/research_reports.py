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
        if action=="html-templates":
            from workbench.artifacts.research_html_templates import manifest
            handler._json(manifest(s.root))
        elif action=="reference":
            send(handler,(s.root/"reference.pptx").read_bytes(),
                 "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                 download="tju-reference.pptx")
        elif action=="export-pptx":
            from workbench.artifacts.research_pptx import MIME
            rid=q["report_id"]
            rev=int(q["revision"]) if "revision" in q else None
            pages=[int(v) for v in q["pages"].split(",")] if q.get("pages") else None
            base_pages=[int(v) for v in q["base_pages"].split(",")] if q.get("base_pages") else None
            data=s.pptx_export(rid,rev,pages,q.get("base_report"),int(q["base_revision"]) if q.get("base_revision") else None,base_pages)
            send(handler,data,MIME,download=f"{rid}-export.pptx")
        elif action=="reference-pages":
            from workbench.artifacts.research_pptx import inspect
            info=inspect((s.root/"reference.pptx").read_bytes())
            handler._json(info)
        elif action=="reference-select":
            from workbench.artifacts.research_pptx import select_native,MIME
            pages=[int(v) for v in q["pages"].split(",")]
            send(handler,select_native((s.root/"reference.pptx").read_bytes(),pages),MIME,download="tju-reference-selected.pptx")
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
            if action not in ("list","get","page","template","conversion"): raise ValueError("unknown read action")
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
        if action not in ("reference","save","update","restore","import-pptx","snapshot","apply-template"): raise ValueError("unknown write action")
        if not 0<length<=(MAX_PPTX if action in ("reference","import-pptx") else MAX_HTML*2):
            raise ValueError("request size out of range")
        mime=handler.headers.get("Content-Type","").split(";")[0]
        if mime!=("application/octet-stream" if action in ("reference","import-pptx") else "application/json"):
            raise ValueError("invalid content type")
        body=handler.rfile.read(length)
        s=store(root)
        if action=="reference":
            result=s.reference(body)
        elif action=="import-pptx":
            q={k:v[0] for k,v in parse_qs(urlparse(handler.path).query).items()}
            result=s.import_pptx(q["report_id"],body,int(q["expected_revision"]),q.get("title"),q.get("date"),q.get("reason",""))
        else:
            req=json.loads(body)
            if not isinstance(req,dict): raise ValueError("JSON object required")
            if "native" in req or "preview_mode" in req: raise ValueError("reserved fields")
            if action=="apply-template":
                from workbench.artifacts.research_html_templates import apply
                if set(req)!={"report_id","expected_revision","page","template","parameters"}:
                    raise ValueError("invalid HTML template request")
                result=apply(s,**req)
            elif action=="snapshot":
                from workbench.artifacts.research_report_data import insert_snapshot
                from workbench.mcp.workbench_client import WorkbenchClient,WorkbenchError
                from workbench.mcp.job_control import JobControl
                import asyncio
                if set(req)!={"report_id","expected_revision","page","job_ids"}:
                    raise ValueError("invalid snapshot request")
                control=JobControl(WorkbenchClient(f"http://127.0.0.1:{handler.server.server_port}"))
                try:
                    result=asyncio.run(insert_snapshot(s,control,**req))
                except WorkbenchError as exc:
                    raise ValueError(str(exc)) from exc
            else:
                result=dispatch(s,action,req)
        handler._json(result)
    except (ValueError,KeyError,TypeError,OSError,zipfile.BadZipFile) as exc:
        handler.close_connection=True
        error(handler,exc)
    return True
