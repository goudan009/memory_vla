"""Small, opt-in control plane for the per-connection Action Mux.

This module deliberately has no model, torch, simulator, or server imports.
Importing it only defines helpers.  A listener is created only by calling
``ActionMuxControl.start`` explicitly.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping, Sequence


GROUPS = (
    "base",
    "torso",
    "left_arm",
    "left_gripper",
    "right_arm",
    "right_gripper",
)
GROUP_LENGTHS = {
    "base": 3,
    "torso": 4,
    "left_arm": 7,
    "left_gripper": 1,
    "right_arm": 7,
    "right_gripper": 1,
}
SOURCES = {"MODEL", "CODE", "HUMAN"}


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _vector(value: Any, length: int, *, field: str) -> list[float]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{field} must be a {length}-element array")
    if len(value) != length or not all(_finite_number(v) for v in value):
        raise ValueError(f"{field} must contain exactly {length} finite numbers")
    return [float(v) for v in value]


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(v) for v in value]
    return str(value)


class ActionMuxControl:
    """Validate commands and expose one mux through an explicitly started API.

    ``mux`` is intentionally duck-typed so this control plane can be tested
    with a CPU mock and does not create a dependency cycle with the core.
    """

    def __init__(self, mux: Any, *, session_id: str = "local", require_session: bool = False) -> None:
        if type(require_session) is not bool:
            raise ValueError("require_session must be boolean")
        self.mux = mux
        self.session_id = str(session_id)
        self.require_session = require_session
        self._server: ThreadingHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._lock = threading.RLock()

    def _check_session(self, command: Mapping[str, Any]) -> None:
        supplied = command.get("session")
        if supplied is None:
            if self.require_session:
                raise ValueError("control session is required")
            return
        if not isinstance(supplied, str) or supplied != self.session_id:
            raise ValueError("unknown control session")

    def _validate(self, command: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(command, Mapping):
            raise ValueError("command must be an object")
        self._check_session(command)
        op = command.get("op")
        if op not in {"source", "target", "nudge", "heartbeat", "pause", "step", "return_all", "reanchor", "unloading"}:
            raise ValueError("unsupported control operation")
        out = {"op": op}
        if op in {"source", "target", "nudge"}:
            group = command.get("group")
            if group not in GROUPS:
                raise ValueError("unknown action group")
            out["group"] = group
        if op == "source":
            source = command.get("source")
            if source not in SOURCES:
                raise ValueError("source must be MODEL, CODE, or HUMAN")
            out["source"] = source
        elif op in {"target", "nudge"}:
            group = out["group"]
            values = command.get("values") if op == "target" else command.get("delta")
            out["values" if op == "target" else "delta"] = _vector(
                values, GROUP_LENGTHS[group], field="values" if op == "target" else "delta"
            )
        elif op == "pause":
            if not isinstance(command.get("value"), bool):
                raise ValueError("pause value must be boolean")
            out["value"] = command["value"]
        elif op == "unloading":
            if type(command.get("enabled")) is not bool:
                raise ValueError("unloading enabled must be boolean")
            holding = command.get("holding")
            if holding is not None and type(holding) is not bool:
                raise ValueError("holding must be boolean or null")
            target = command.get("target")
            target = None if target is None else _vector(target, 3, field="unload target")
            if target is not None and any(abs(v) > 1 for v in target):
                raise ValueError("native base target must lie within [-1, 1]")
            out.update(enabled=command["enabled"], holding=holding, target=target)
        return out

    def apply(self, command: Mapping[str, Any]) -> dict[str, Any]:
        """Validate the complete command before mutating the mux."""
        checked = self._validate(command)
        with self._lock:
            op = checked["op"]
            now = time.monotonic()
            if op == "source":
                self.mux.set_source(checked["group"], checked["source"], now=now)
            elif op == "target":
                self.mux.submit(checked["group"], checked["values"], now=now)
            elif op == "nudge":
                status = self.mux.status()
                final = status.get("last_final") or status.get("final")
                group = checked["group"]
                if not isinstance(final, Mapping) or group not in final:
                    raise ValueError("no finite final target is available for nudge")
                base = _vector(final[group], GROUP_LENGTHS[group], field="current final")
                values = [a + b for a, b in zip(base, checked["delta"])]
                if not all(math.isfinite(v) for v in values):
                    raise ValueError("nudge produced non-finite target")
                self.mux.submit(group, values, now=now)
            elif op == "heartbeat":
                self.mux.heartbeat(now=now)
            elif op == "pause":
                self.mux.set_paused(checked["value"])
            elif op == "step":
                self.mux.single_step()
            elif op == "return_all":
                self.mux.return_all()
            elif op == "reanchor":
                self.mux.reanchor()
            elif op == "unloading":
                self.mux.configure_unloading(checked["enabled"], holding=checked["holding"],
                                             target=checked["target"], now=now)
            return dict(self.snapshot(), op=op)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            state = self.mux.status()
            result = _json_safe(dict(state) if isinstance(state, Mapping) else {"state": state})
            result["session"] = self.session_id
            result["groups"] = list(GROUPS)
            result["group_lengths"] = dict(GROUP_LENGTHS)
            return result

    def start(self, host: str = "127.0.0.1", port: int = 0) -> tuple[str, int]:
        """Explicitly start a loopback-only control server; never called on import."""
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("control listener must be loopback-only")
        with self._lock:
            if self._server is not None:
                raise RuntimeError("control listener is already running")
            control = self

            class Handler(BaseHTTPRequestHandler):
                server_version = "MemoryVLA-ActionMuxControl/1"

                def log_message(self, *_args: Any) -> None:
                    return

                def _reply(self, status: int, payload: Mapping[str, Any]) -> None:
                    body = json.dumps(_json_safe(payload), ensure_ascii=False, separators=(",", ":")).encode()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_GET(self) -> None:  # noqa: N802
                    if self.path.split("?", 1)[0] in {"/", "/index.html"}:
                        body = PANEL_HTML.encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    if self.path.split("?", 1)[0] != "/state":
                        self._reply(404, {"error": "not found"})
                        return
                    self._reply(200, control.snapshot())

                def do_POST(self) -> None:  # noqa: N802
                    if self.path.split("?", 1)[0] != "/command":
                        self._reply(404, {"error": "not found"})
                        return
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                        if length <= 0 or length > 64 * 1024:
                            raise ValueError("invalid command body")
                        command = json.loads(self.rfile.read(length))
                        self._reply(200, control.apply(command))
                    except (ValueError, TypeError, json.JSONDecodeError) as exc:
                        self._reply(400, {"error": str(exc)})

            self._server = ThreadingHTTPServer((host, port), Handler)
            self._server.daemon_threads = True
            address = self._server.server_address
            self._server_thread = threading.Thread(target=self._server.serve_forever, name="action-mux-control", daemon=True)
            self._server_thread.start()
            return str(address[0]), int(address[1])

    def close(self) -> None:
        with self._lock:
            server, thread = self._server, self._server_thread
            self._server = None
            self._server_thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)


PANEL_HTML = """<!doctype html><meta charset='utf-8'><title>Action Mux</title>
<style>body{font:14px system-ui;margin:20px;max-width:720px}table{width:100%;border-collapse:collapse}td{padding:6px;border-bottom:1px solid #ddd}.src button{min-width:62px}.on{background:#cde}.status{color:#567}button{cursor:pointer}</style>
<h2>Action Mux</h2><p class=status id=status>读取中…</p><table id=groups></table>
<p><button onclick='send({op:"pause",value:true})'>暂停</button> <button onclick='send({op:"pause",value:false})'>继续</button> <button onclick='send({op:"step"})'>单步</button> <button onclick='send({op:"return_all"})'>全部归还 MODEL</button> <button onclick='send({op:"reanchor"})'>重新锚定</button></p>
<p>暂停保持服务端指令并使底盘平滑减速。单步放行一条指令。</p>
<p>卸载底盘显式速度目标 <input id=unload size=16 value='0,0,0'> 持物声明 <select id=holding><option value=unknown>未知</option><option value=true>疑似持物</option><option value=false>明确未持物</option></select> <button onclick='unload()'>启用卸载 CODE</button></p>
<script>
let state={}; const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function refresh(){state=await fetch('/state').then(r=>r.json()); document.getElementById('status').textContent='来源 '+JSON.stringify(state.sources||{})+' · '+(state.paused?'已暂停':'运行中'); let t=''; for(const g of (state.groups||[])){const src=(state.sources||{})[g]||'MODEL';t+=`<tr><td>${esc(g)}</td><td class=src>${['MODEL','CODE','HUMAN'].map(s=>`<button class=${s===src?'on':''} onclick='send({op:"source",group:"${g}",source:"${s}"})'>${s}</button>`).join(' ')}</td><td><button onclick='nudge("${g}",-0.01)'>−</button> <button onclick='nudge("${g}",0.01)'>＋</button></td></tr>`} document.getElementById('groups').innerHTML=t;}
async function send(c){c.session=state.session;const r=await fetch('/command',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(c)});if(!r.ok)alert((await r.json()).error);else refresh()} function nudge(g,d){send({op:'nudge',group:g,delta:Array((state.group_lengths||{})[g]||1).fill(d)})} refresh();setInterval(refresh,200);setInterval(()=>state.session&&fetch('/command',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({op:'heartbeat',session:state.session})}),200);
function unload(){const h=document.getElementById('holding').value;send({op:'unloading',enabled:true,holding:h==='unknown'?null:h==='true',target:document.getElementById('unload').value.split(',').map(Number)})}
</script>"""


def _request(url: str, command: Mapping[str, Any] | None = None) -> Any:
    if command is not None and command.get("session") is None:
        state_url = url.rsplit("/", 1)[0] + "/state"
        try:
            state = _request(state_url)
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            state = {}
        session = state.get("session") if isinstance(state, Mapping) else None
        if isinstance(session, str) and session:
            command = dict(command, session=session)
    data = None if command is None else json.dumps(command).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(request, timeout=2) as response:
        return json.loads(response.read())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Action Mux loopback control client")
    parser.add_argument("url", help="loopback control URL, e.g. http://127.0.0.1:8765")
    parser.add_argument("--session", default=None, help="exact session id (otherwise read from /state when available)")
    sub = parser.add_subparsers(dest="op", required=True)
    p = sub.add_parser("source"); p.add_argument("group", choices=GROUPS); p.add_argument("source", choices=sorted(SOURCES))
    p = sub.add_parser("target"); p.add_argument("group", choices=GROUPS); p.add_argument("values", nargs="+", type=float)
    p = sub.add_parser("nudge"); p.add_argument("group", choices=GROUPS); p.add_argument("delta", nargs="+", type=float)
    p = sub.add_parser("pause"); p.add_argument("value", choices=("on", "off"))
    p = sub.add_parser("unloading")
    p.add_argument("enabled", choices=("on", "off"))
    p.add_argument("--holding", choices=("true", "false", "unknown"), default="unknown")
    p.add_argument("--target", nargs=3, type=float)
    for op in ("heartbeat", "step", "return_all", "reanchor"):
        sub.add_parser(op)
    args = parser.parse_args(argv)
    command: dict[str, Any] = {"op": args.op}
    if args.session is not None: command["session"] = args.session
    if args.op == "source": command.update(group=args.group, source=args.source)
    elif args.op == "target": command.update(group=args.group, values=args.values)
    elif args.op == "nudge": command.update(group=args.group, delta=args.delta)
    elif args.op == "pause": command["value"] = args.value == "on"
    elif args.op == "unloading":
        command.update(enabled=args.enabled == "on", target=args.target,
                       holding=None if args.holding == "unknown" else args.holding == "true")
    print(json.dumps(_request(args.url.rstrip("/") + "/command", command), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
