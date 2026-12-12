"""Small, explicit dispatch context contract. No inferred roles or automatic routing."""
from __future__ import annotations
import hashlib
import json
import re

SCOPE=re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,95}$")
DIGEST=re.compile(r"^[a-f0-9]{64}$")
SESSION=re.compile(r"^[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}$")
ROLE_CATALOG={"mcp":"MCP工程管理","workbench":"工作台工程","data":"数据管理","action":"动作分析","git":"Git管理","training":"训练工程","evaluation":"评估工程"}
# Message count is a review signal, not a measurement of the model context window.
ROLLOVER_REVIEW_MESSAGES=1000
ROLE_NAME_PREFIX={**ROLE_CATALOG,"workbench":"工作台优化"}
MARKER=re.compile(r"^\[MemoryVLA request_id=([A-Za-z0-9._:-]+)\]$")

def _headers(text):
    if not isinstance(text,str):
        return {}
    lines=text.splitlines()
    if lines and MARKER.fullmatch(lines[0]):
        lines=lines[1:]
    result={}
    for line in lines[:9]:
        match=re.fullmatch(r"【(任务|目的|范围|衔接|上下文|前序会话|前序上下文|交接摘要)】(.*)",line)
        if match:
            key,value=match.groups()
            if key in result:
                raise ValueError("duplicate dispatch header")
            result[key]=value.strip()
        else:
            break
    return result

def parse_dispatch(text, *, creating=False):
    h=_headers(text)
    if not h.get("任务") or len(h["任务"])>48 or not h.get("目的") or len(h["目的"])>88:
        raise ValueError("require 【任务】 <=48 and 【目的】 <=88")
    if not SCOPE.fullmatch(h.get("范围","")):
        raise ValueError("require explicit 【范围】 stable task scope")
    if creating:
        if h.get("衔接") not in (None,"new") or h.get("上下文"):
            raise ValueError("new session has no previous context")
        h["衔接"]="new"
        rollover=any(k in h for k in ("前序会话","前序上下文","交接摘要"))
        if rollover:
            if (not SESSION.fullmatch(h.get("前序会话","")) or not DIGEST.fullmatch(h.get("前序上下文",""))
                or not 20<=len(h.get("交接摘要",""))<=1500):
                raise ValueError("rollover requires predecessor session, current digest and 20..1500 character handoff summary")
            h["衔接"]="rollover"
    elif h.get("衔接") not in ("continue","handoff") or not DIGEST.fullmatch(h.get("上下文","")):
        raise ValueError("require 【衔接】continue or handoff and exact 【上下文】 digest from session messages")
    if not creating and any(k in h for k in ("前序会话","前序上下文","交接摘要")):
        raise ValueError("predecessor fields are only for a new session")
    return h

def role_for(scope):
    role=scope.split(".",1)[0] if isinstance(scope,str) else None
    return {"key":role,"name":ROLE_CATALOG.get(role,role)} if role else None

def context_snapshot(history):
    messages=history.get("messages")
    total=history.get("total")
    if not isinstance(messages,list) or type(total) is not int or total<0:
        return {"state":"history_unavailable","sha256":None,"scope":None}
    tail=messages[-1] if messages else {}
    tail_id=tail.get("id")
    if (messages and not isinstance(tail_id,str)) or (not messages and total):
        return {"state":"history_unavailable","sha256":None,"scope":None}
    last_user=next((m for m in reversed(messages) if m.get("role")=="user"),{})
    last_text=last_user.get("content")
    try:
        h=_headers(last_text)
    except ValueError:
        h={}
    scope=h.get("范围")
    if not SCOPE.fullmatch(scope or ""):
        scope=None
    first=last_text.splitlines()[0] if isinstance(last_text,str) and last_text else ""
    marker=MARKER.fullmatch(first)
    identity={"session_id":history.get("session_id"),"total":total,"tail_id":tail_id,
              "tail_role":tail.get("role"),"tail_kind":tail.get("kind"),
              "tail_hash":hashlib.sha256(json.dumps(tail.get("content"),ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return {"state":"visible" if messages else "empty_history","sha256":digest,"scope":scope,
            "last_task":h.get("任务"),"last_user_id":last_user.get("id"),
            "last_request_id":marker.group(1) if marker else None,
            "tail_id":tail_id,"history_total":total,"history_visible":len(messages),
            "scope_evidence":"explicit_header" if scope else "unbound",
            "role":role_for(scope),"rollover_review":total>=ROLLOVER_REVIEW_MESSAGES,
            "rollover_reason":"long_message_history" if total>=ROLLOVER_REVIEW_MESSAGES else None,
            "history_count_is_not_token_count":True}

def check_dispatch(headers, snapshot):
    if snapshot.get("sha256") is None:
        return "context_unavailable"
    if headers.get("上下文")!=snapshot["sha256"]:
        return "context_changed"
    if headers.get("衔接")=="continue":
        if snapshot.get("scope")!=headers.get("范围"):
            return "context_scope_mismatch"
    return None


def check_rollover(headers,snapshot,*,running,archived=False):
    if snapshot.get("sha256") is None or snapshot.get("state")!="visible":
        return "context_unavailable"
    if headers.get("前序上下文")!=snapshot["sha256"]:
        return "context_changed"
    if running:
        return "context_running_handoff"
    if archived:
        return "context_archived"
    if snapshot.get("scope") and snapshot["scope"]!=headers.get("范围"):
        return "context_scope_mismatch"
    return None

def ledger_target(headers,session_id=None):
    target={"scope":headers["范围"],"mode":headers["衔接"]}
    if session_id is not None:
        target.update(session_id=session_id,context_sha256=headers["上下文"])
    if headers["衔接"]=="rollover":
        target.update(predecessor_session_id=headers["前序会话"],predecessor_context_sha256=headers["前序上下文"],
                      handoff_sha256=hashlib.sha256(headers["交接摘要"].encode()).hexdigest())
    return target

def allocate_agent_identity(records,target):
    """Reserve a role-local monotonically increasing alias, independently of titles.

    Allocations live in the existing request ledger. Failed reservations are
    not reused. Multiple tasks in the same session/role keep one alias.
    """
    role=role_for(target["scope"])["key"]
    used=[]
    by_session={}
    for record in records.values():
        t=record.get("agent_target") or {}
        for identity,session in ((t.get("identity"),t.get("session_id")),
                                 (t.get("predecessor_identity"),t.get("predecessor_session_id"))):
            if isinstance(identity,dict) and identity.get("role_key")==role:
                used.append(identity["generation"])
                if session:
                    by_session[session]=identity
    def reserve(session):
        if session and session in by_session:
            return dict(by_session[session])
        generation=max(used,default=0)+1
        used.append(generation)
        identity={"role_key":role,"generation":generation,
                  "display_name":f"{ROLE_NAME_PREFIX.get(role,role)}-{generation}"}
        if session:
            by_session[session]=identity
        return identity
    if target.get("predecessor_session_id") and not target.get("predecessor_identity"):
        target["predecessor_identity"]=reserve(target["predecessor_session_id"])
    if not target.get("identity"):
        target["identity"]=reserve(target.get("session_id"))
    return target

def migrate_agent_identities(records):
    """One-time migration from the exact historic dispatch/rollover evidence."""
    changed=False
    for request_id,record in sorted(records.items(),key=lambda item:(item[1].get("created_at",""),item[0])):
        target=record.get("agent_target") or {}
        result=record.get("result") or {}
        if (target.get("scope") and target.get("session_id") and not target.get("identity")
            and (result.get("submitted") is True or result.get("status")=="submission_unknown")):
            allocate_agent_identity(records,target)
            changed=True
    return changed

def role_directory(records):
    # Only persisted, positively confirmed dispatches establish a binding.
    # Order by completion time, then creation time; no inference from names.
    bindings={}
    successors={}
    history={}
    for request_id,record in sorted(records.items(),key=lambda item:(item[1].get("updated_at",""),item[1].get("created_at",""),item[0])):
        target=record.get("agent_target") or {}
        result=record.get("result") or {}
        session=target.get("session_id")
        if not session or result.get("submitted") is not True or result.get("ok") is not True:
            continue
        identity=target.get("identity") or {}
        bindings[session]={"session_id":session,"scope":target["scope"],"role":role_for(target["scope"]),
                           **identity,
                           "request_id":request_id,"mode":target["mode"],"updated_at":record.get("updated_at")}
        if identity:
            history[(identity["role_key"],identity["generation"])]=dict(identity,session_id=session,scope=target["scope"])
        predecessor=target.get("predecessor_session_id")
        if predecessor:
            successors[predecessor]=session
            previous=target.get("predecessor_identity") or {}
            if previous:
                history[(previous["role_key"],previous["generation"])]=dict(previous,session_id=predecessor,scope=target["scope"])
            bindings[session]["predecessor_session_id"]=predecessor
            bindings[session]["predecessor_display_name"]=previous.get("display_name")
    for predecessor,successor in successors.items():
        if predecessor in bindings:
            bindings[predecessor]["successor_session_id"]=successor
        if successor in bindings:
            bindings[successor]["predecessor_session_id"]=predecessor
            previous=next((v for v in history.values() if v["session_id"]==predecessor
                           and v["role_key"]==bindings[successor].get("role_key")),None)
            if previous:
                bindings[successor]["predecessor_display_name"]=previous["display_name"]
    for row in history.values():
        row["successor_session_id"]=successors.get(row["session_id"])
        row["status"]="superseded" if row["successor_session_id"] else "registered"
    return {"catalog":ROLE_CATALOG,"bindings":list(bindings.values()),"successors":successors,
            "version_history":sorted(history.values(),key=lambda row:(row["role_key"],row["generation"])),
            "source":"confirmed_mcp_dispatch_receipts","not_live_availability":True}
