"""Adopt a verified copy in the explicit resource registry, preserving source.

This only changes the catalog pointer. Native job configs and existing paths
remain valid. Source reclamation is deliberately a separate operation.
"""
from __future__ import annotations
import json
from pathlib import Path
import re
from workbench.resources.tree_transfer import atomic,digest

def exact(req):
    if set(req)-{"op","path","source_id","token","transfer_token","preview"}:
        raise ValueError("unknown adoption fields")
    if not re.fullmatch(r"resource:[a-f0-9]{20}",str(req.get("source_id",""))):
        raise ValueError("explicit registered resource identity required")
    p=Path(str(req.get("path","")))
    if not p.is_absolute() or ".." in p.parts:
        raise ValueError("exact old path required")
    if not re.fullmatch(r"[a-f0-9]{64}",str(req.get("transfer_token",""))):
        raise ValueError("full verified transfer token required")
    if req.get("op")=="resource_adopt" and type(req.get("preview",True)) is not bool:
        raise ValueError("explicit preview or commit required")

def receipt_path(service,token):
    if not re.fullmatch(r"[a-f0-9]{64}",str(token)):
        raise ValueError("full adoption token required")
    root=service.project/"outputs/resource_adoptions"
    if root.resolve()!=root:
        raise ValueError("unsafe adoption journal path")
    return root/(token+".json")

def read_intent(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("adoption journal unavailable")
    return json.loads(path.read_text())

def observe(service,host,req,record):
    plan=record["plan"]
    token=req["token"]
    if (digest(plan)!=token or plan["host"]!=host or plan["source_id"]!=req["source_id"]
            or plan["source"]!=req["path"] or plan["transfer_token"]!=req["transfer_token"]):
        raise ValueError("adoption identity mismatch")
    rows=service.registered()
    current=[r for r in rows if r.get("id")==plan["source_id"] and r.get("host")==host]
    if len(current)!=1:
        state="conflict"
    elif current[0]==plan["after"]:
        state="complete"
    elif current[0]==plan["before"]:
        state="not_applied"
    else:
        state="conflict"
    return dict(state=state,token=token,source_id=plan["source_id"],source=plan["source"],
                destination=plan["destination"],transfer_token=plan["transfer_token"],
                source_retained=True,job_configs_changed=False,cleanup_authorized=False,
                registry_row_verified=state=="complete",
                note="Catalog pointer only; old files and pinned job paths remain intact.")

def preview(service,host,req):
    rows=service.registered()
    matches=[r for r in rows if r.get("id")==req["source_id"] and r.get("host")==host
             and r.get("registered") is True and r.get("kind") in ("dataset","weights")]
    if len(matches)!=1 or matches[0].get("path")!=req["path"]:
        raise ValueError("registered resource or original path changed")
    before=matches[0]
    attested=service.request(host,{"action":"file_manage","file_request":{
        "op":"tree_attest","path":req["path"],"source_id":req["source_id"],"token":req["transfer_token"]}})
    if (attested.get("state")!="attested" or attested.get("token")!=req["transfer_token"]
            or attested.get("source_id")!=req["source_id"] or attested.get("source")!=req["path"]):
        raise ValueError("exact verified copy required")
    dst=attested["destination"]
    if not isinstance(dst,str) or dst==req["path"]:
        raise ValueError("invalid verified destination")
    if any(r.get("host")==host and r.get("path")==dst for r in rows):
        raise ValueError("destination already registered")
    # Preserve stable ID; retain the old path as a history reference rather
    # than rewriting any native plan/checkpoint/inference config.
    after=dict(before,path=dst,relocation={
        "previous_path":req["path"],"transfer_token":req["transfer_token"],
        "content_manifest_sha256":attested["content_manifest_sha256"],"source_retained":True})
    plan=dict(host=host,source_id=req["source_id"],source=req["path"],destination=dst,
              transfer_token=req["transfer_token"],before=before,after=after,
              source_inventory_sha256=attested["source_inventory_sha256"],
              destination_inventory_sha256=attested["destination_inventory_sha256"])
    return plan

def adopt(service,host,req):
    exact(req)
    op=req["op"]
    if op=="resource_adopt_status":
        record=read_intent(receipt_path(service,req.get("token")))
        return observe(service,host,req,record)
    if op!="resource_adopt":
        raise ValueError("unknown adoption operation")
    if req.get("preview",True):
        plan=preview(service,host,req)
        return dict(state="preview",token=digest(plan),source_id=plan["source_id"],
                    source=plan["source"],destination=plan["destination"],
                    transfer_token=plan["transfer_token"],source_retained=True,
                    job_configs_changed=False,cleanup_authorized=False)
    token=req.get("token")
    path=receipt_path(service,token)
    with service.lock:
        if path.exists():
            record=read_intent(path)
            observed=observe(service,host,req,record)
            if observed["state"]!="not_applied":
                return observed
        plan=preview(service,host,req)
        if digest(plan)!=token:
            raise ValueError("resource adoption preview changed")
        path.parent.mkdir(parents=True,exist_ok=True)
        record={"plan":plan,"state":"committing"}
        atomic(path,record)
        rows=service.registered()
        if sum(r==plan["before"] for r in rows)!=1:
            raise ValueError("registry changed before commit")
        new=[plan["after"] if r==plan["before"] else r for r in rows]
        atomic(service.record,new)
        result=observe(service,host,req,record)
        if result["state"]!="complete":
            raise ValueError("registry commit could not be verified")
        atomic(path,{**record,"state":"complete"})
        return result
