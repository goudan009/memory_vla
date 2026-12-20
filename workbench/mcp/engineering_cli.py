"""Local Agent client for the existing stateless MemoryVLA MCP endpoint.

No new service, shell runner, credentials, proxy or permission changes.
This client must run with the caller's existing authorization to access 8767.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import asyncio
from datetime import timedelta

URL = "http://127.0.0.1:8767/mcp"
MAX_RESPONSE = 2_000_000
READ_TOOLS = frozenset(("get_resources","get_experiments","get_results","get_git_status","agent_query"))
EXPECTED_TOOLS = READ_TOOLS | {"preview_job","control_job","sync_git","engineering_action","agent_control",
                              "notification_status","notification_history","notification_test"}


def _result_value(result):
    if result.isError:
        raise ValueError("MCP tool returned isError")
    value=result.structuredContent
    if not isinstance(value,dict):
        blocks=result.content or []
        if len(blocks)!=1 or getattr(blocks[0],"type",None)!="text":
            raise ValueError("unexpected MCP response")
        value=json.loads(blocks[0].text)
    if not isinstance(value,dict):
        raise ValueError("unexpected MCP result")
    if len(json.dumps(value,ensure_ascii=False).encode("utf-8"))>MAX_RESPONSE:
        raise ValueError("oversized MCP result")
    return value


async def _sdk_request(tool=None, arguments=None, *, batch=None):
    # Lazy imports preserve offline request-construction tests. Fixed loopback
    # only; never fall back to another route or retry a mutation.
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    import httpx
    async with httpx.AsyncClient(trust_env=False,follow_redirects=False,
                                 timeout=httpx.Timeout(150.0)) as client:
        async with streamable_http_client(URL,http_client=client) as (read,write,_):
            async with ClientSession(read,write,read_timeout_seconds=timedelta(seconds=150)) as session:
                await session.initialize()
                if batch is not None:
                    results=[]
                    size=0
                    for item in batch:
                        try:
                            value=_result_value(await session.call_tool(item["tool"],arguments=item["args"]))
                        except Exception as exc:
                            value={"ok":False,"status":"query_error","error_type":type(exc).__name__}
                        size+=len(json.dumps(value,ensure_ascii=False).encode("utf-8"))
                        if size>MAX_RESPONSE:
                            results.append({"tool":item["tool"],"result":{"ok":False,"status":"batch_output_limit"}})
                            return {"ok":False,"status":"partial","results":results,"requested":len(batch)}
                        results.append({"tool":item["tool"],"result":value})
                    complete=all(r["result"].get("ok") is True and r["result"].get("status") not in ("partial","error") for r in results)
                    return {"ok":complete,"status":"ok" if complete else "partial","results":results,"requested":len(batch)}
                if tool is None:
                    result=await session.list_tools()
                    if result.nextCursor:
                        raise ValueError("unexpected paginated tool catalog")
                    names=sorted(t.name for t in result.tools)
                    return {"ok":len(names)==len(EXPECTED_TOOLS) and set(names)==EXPECTED_TOOLS,
                            "tools":names,"count":len(names),"expected_count":len(EXPECTED_TOOLS)}
                return _result_value(await session.call_tool(tool,arguments=arguments))


def call(arguments, tool="engineering_action"):
    if tool not in READ_TOOLS | {"engineering_action"}:
        raise ValueError("unsupported tool")
    return asyncio.run(_sdk_request(tool,arguments))


def query_arguments(raw):
    if len(raw.encode("utf-8"))>65536:
        raise ValueError("query arguments too large")
    value=json.loads(raw)
    if not isinstance(value,dict):
        raise ValueError("query arguments must be a JSON object")
    return value


def batch_arguments(raw):
    if len(raw.encode("utf-8"))>65536:
        raise ValueError("batch arguments too large")
    items=json.loads(raw)
    if not isinstance(items,list) or not 1<=len(items)<=8:
        raise ValueError("batch requires 1..8 read queries")
    for item in items:
        if (not isinstance(item,dict) or set(item)!={"tool","args"}
                or not isinstance(item["tool"],str) or item["tool"] not in READ_TOOLS
                or not isinstance(item["args"],dict)):
            raise ValueError("batch accepts only read tools with JSON object arguments")
    return items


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
    sub.add_parser("tools",help="List the ten registered public MCP tools")
    p=sub.add_parser("query",help="Call a read-only public MCP tool")
    p.add_argument("tool",choices=sorted(READ_TOOLS))
    p.add_argument("--args",default="{}",help="JSON object matching the public tool arguments")
    p=sub.add_parser("batch",help="Run up to eight read-only queries in one SDK session")
    p.add_argument("--args",required=True,help="JSON array of {tool,args} objects")
    p=sub.add_parser("cancel")
    p.add_argument("request_id")
    p.add_argument("--confirm",action="store_true")
    p=sub.add_parser("checkpoint")
    p.add_argument("--host",choices=["4090","A100"],required=True)
    p.add_argument("--path",required=True)
    p.add_argument("--sha256",required=True)
    try:
        args=parser.parse_args()
        if args.command=="tools":
            data=asyncio.run(_sdk_request())
        elif args.command=="batch":
            data=asyncio.run(_sdk_request(batch=batch_arguments(args.args)))
        elif args.command=="query":
            data=call(query_arguments(args.args),tool=args.tool)
        else:
            data=call(request_for(args),tool="get_resources" if args.command=="checkpoint" else "engineering_action")
        print(json.dumps(data,ensure_ascii=False,indent=2))
        return 0 if (data.get("ok") and data.get("status")!="partial") or data.get("status") in ("running","scheduled","cancelled") else 1
    except Exception as exc:
        # SDK transport failures can be ExceptionGroups. A failed response
        # does not establish whether a write reached the server.
        print(json.dumps({"ok":False,"status":"client_error","error_type":type(exc).__name__,
                          "message":str(exc)[:500],"note":"No automatic retry; reconcile any write by request_id."},
                         ensure_ascii=False),file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
