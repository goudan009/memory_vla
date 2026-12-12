"""Small, explicit dispatch context contract. No inferred roles or automatic routing."""
from __future__ import annotations
import hashlib
import json
import re

SCOPE=re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,95}$")
DIGEST=re.compile(r"^[a-f0-9]{64}$")
MARKER=re.compile(r"^\[MemoryVLA request_id=([A-Za-z0-9._:-]+)\]$")

def _headers(text):
    if not isinstance(text,str):
        return {}
    lines=text.splitlines()
    if lines and MARKER.fullmatch(lines[0]):
        lines=lines[1:]
    result={}
    for line in lines[:8]:
        match=re.fullmatch(r"【(任务|目的|范围|衔接|上下文)】(.*)",line)
        if match:
            key,value=match.groups()
            if key in result:
                raise ValueError("duplicate dispatch header")
            result[key]=value.strip()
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
    elif h.get("衔接") not in ("continue","handoff") or not DIGEST.fullmatch(h.get("上下文","")):
        raise ValueError("require 【衔接】continue or handoff and exact 【上下文】 digest from session messages")
    return h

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
            "scope_evidence":"explicit_header" if scope else "unbound"}

def check_dispatch(headers, snapshot):
    if snapshot.get("sha256") is None:
        return "context_unavailable"
    if headers.get("上下文")!=snapshot["sha256"]:
        return "context_changed"
    if headers.get("衔接")=="continue":
        if snapshot.get("scope")!=headers.get("范围"):
            return "context_scope_mismatch"
    return None
