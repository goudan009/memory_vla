"""Local Agent client for the existing stateless MemoryVLA MCP endpoint.

No new service, shell runner, credentials, proxy or permission changes.
This client must run with the caller's existing authorization to access 8767.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import urllib.request

URL = "http://127.0.0.1:8767/mcp"
MAX_RESPONSE = 2_000_000


def call(arguments, tool="engineering_action"):
    if tool not in ("engineering_action","get_resources"):
        raise ValueError("unsupported tool")
    request=urllib.request.Request(URL,data=json.dumps({
        "jsonrpc":"2.0","id":1,"method":"tools/call",
        "params":{"name":tool,"arguments":arguments}}).encode(),
        headers={"Content-Type":"application/json","Accept":"application/json, text/event-stream",
                 "MCP-Protocol-Version":"2025-03-26"})
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request,timeout=20) as response:
        raw=response.read(MAX_RESPONSE+1)
    if len(raw)>MAX_RESPONSE:
        raise ValueError("oversized MCP response")
    data=json.loads(raw)
    result=data.get("result") or {}
    if data.get("error") or result.get("isError"):
        raise ValueError("MCP rejected request: "+str(data.get("error") or result.get("content"))[:1000])
    value=result.get("structuredContent")
    if not isinstance(value,dict):
        blocks=result.get("content") or []
        if len(blocks)!=1 or blocks[0].get("type")!="text":
            raise ValueError("unexpected MCP response")
        value=json.loads(blocks[0]["text"])
    if not isinstance(value,dict):
        raise ValueError("unexpected MCP result")
    return value


def request_for(args):
    if args.command=="runtimes":
        return dict(action="receipt",request_id="runtime-inventory",diagnostic_id="runtime_inventory")
    if args.command=="catalog":
        return dict(action="receipt",request_id="diagnostic-catalog",diagnostic_id="list")
    if args.command=="checkpoint":
        return dict(view="storage",action="browse",host=args.host,path=args.path,checkpoint_sha256=args.sha256)
    if args.command in ("preview","submit"):
        with Path(args.file).open("rb") as stream:
            raw=stream.read(65537)
        if len(raw)>65536:
            raise ValueError("engineering config too large")
        cfg=json.loads(raw)
        allowed={"request_id","branch","expected_commit","script","script_args","artifacts",
                 "test_files","runtime_profile","timeout_seconds","data_id","data_split","gpu_index","diagnostic_id"}
        if not isinstance(cfg,dict) or set(cfg)-allowed:
            raise ValueError("unsupported engineering config fields")
        if not all(cfg.get(k) for k in ("request_id","branch","expected_commit")):
            raise ValueError("explicit request_id, branch and commit required")
        return dict(cfg,action="test",suite="isolated",background=True,
                    preview=args.command=="preview",preview_sha256=getattr(args,"digest",""))
    if args.command=="history":
        return dict(action="receipt",receipt_view="history",request_id="engineering-history",
                    offset=args.offset,limit=args.limit)
    if args.command=="artifact":
        return dict(action="receipt",request_id=args.request_id,artifacts=[args.name],offset=args.offset,limit=args.limit)
    if args.command=="log":
        return dict(action="receipt",receipt_view="log",request_id=args.request_id,
                    offset=args.offset,limit=args.limit)
    if args.command=="cancel":
        return dict(action="receipt",receipt_view="cancel_test",request_id=args.request_id,
                    preview=not args.confirm)
    return dict(action="receipt",request_id=args.request_id)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ("preview","submit"):
        p=sub.add_parser(name)
        p.add_argument("-f","--file",required=True)
        if name=="submit":
            p.add_argument("--digest",required=True)
    for name in ("history","log"):
        p=sub.add_parser(name)
        if name=="log":
            p.add_argument("request_id")
        p.add_argument("--offset",type=int,default=0)
        p.add_argument("--limit",type=int,default=20 if name=="history" else 12000)
    p=sub.add_parser("artifact")
    p.add_argument("request_id")
    p.add_argument("name")
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--limit",type=int,default=16384)
    sub.add_parser("status").add_argument("request_id")
    sub.add_parser("catalog")
    sub.add_parser("runtimes")
    p=sub.add_parser("cancel")
    p.add_argument("request_id")
    p.add_argument("--confirm",action="store_true")
    p=sub.add_parser("checkpoint")
    p.add_argument("--host",choices=["4090","A100"],required=True)
    p.add_argument("--path",required=True)
    p.add_argument("--sha256",required=True)
    try:
        args=parser.parse_args()
        data=call(request_for(args),tool="get_resources" if args.command=="checkpoint" else "engineering_action")
        print(json.dumps(data,ensure_ascii=False,indent=2))
        return 0 if data.get("ok") or data.get("status") in ("running","scheduled","cancelled") else 1
    except (OSError,ValueError,TypeError) as exc:
        print(str(exc),file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
