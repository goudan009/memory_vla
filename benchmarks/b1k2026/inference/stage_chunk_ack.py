"""Opt-in application acknowledgement for independent stage K16 engineering runs.

Each native request still returns one clamped 23D action.  Advance the
connection-local chunk cursor only after the client confirms native application.
No unacknowledged action is replayed or reported as applied.
"""
import json
import math
from pathlib import Path
from uuid import uuid4


class StageChunkAck:
    def __init__(self, steps):
        if steps != 16:
            raise ValueError("stage chunk acknowledgement supports K16 only")
        self.connection_id = uuid4().hex
        self.tick = 0
        self.epoch = 0
        self.pending = None
        self.sent = False

    def reset(self):
        self.pending = None
        self.sent = False
        self.epoch += 1

    def require_observation(self, obs):
        if not isinstance(obs, dict) or obs.get("stage_chunk_per_step") is not True:
            raise ValueError("stage K16 requires one request per applied step")
        if self.pending is not None:
            raise ValueError("stage K16 application acknowledgement is missing")

    def prepare(self, index, advance):
        if self.pending is not None:
            raise ValueError("stage K16 action already pending")
        self.pending = dict(tick=self.tick+1, connection_id=self.connection_id,
                            epoch=self.epoch, chunk_index=index, execution_steps=16)
        self._advance = advance

    def capture(self, action):
        if self.pending is None or self.sent:
            raise ValueError("stage K16 cannot capture final action")
        values = action.detach().cpu().reshape(-1).tolist()
        if len(values)!=23 or not all(math.isfinite(v) for v in values):
            raise ValueError("stage K16 final action must be finite 23D")
        self.pending["a_final"] = values

    def commit(self, receipt):
        pending = self.pending
        if (pending is None or not self.sent or not isinstance(receipt, dict)
                or set(receipt) != {"connection_id","epoch","tick","chunk_index"}
                or any(type(receipt[k]) is not type(pending[k]) or receipt[k]!=pending[k] for k in receipt)):
            raise ValueError("stage K16 application acknowledgement is missing, duplicate or inconsistent")
        self._advance()
        self.tick = pending["tick"]
        self.pending = None
        self.sent = False
        return dict(pending, dispatch_status="client_application_acknowledged")


def capture_final(wrapper, acknowledgement):
    safe_act = wrapper.act
    def act(obs):
        action = safe_act(obs)
        acknowledgement.capture(action)
        return action
    wrapper.act = act


class ChunkAckSocket:
    def __init__(self, websocket, acknowledgement):
        self._socket = websocket
        self.ack = acknowledgement

    def __getattr__(self, name):
        return getattr(self._socket, name)

    async def recv(self):
        from gr00t.policy.websocket_b1k_server import Packer, unpackb
        while True:
            message = await self._socket.recv()
            payload = unpackb(message, strict_map_key=False)
            if isinstance(payload, dict) and "stage_chunk_applied" in payload:
                if set(payload)!={"stage_chunk_applied"}:
                    raise ValueError("stage K16 malformed application acknowledgement")
                committed = self.ack.commit(payload["stage_chunk_applied"])
                await self._socket.send(Packer().pack({"stage_chunk_committed": committed}))
                continue
            if self.ack.pending is not None:
                raise ValueError("stage K16 application acknowledgement is missing")
            return message

    async def send(self, message):
        from gr00t.policy.websocket_b1k_server import Packer, unpackb
        if self.ack.pending is not None:
            if self.ack.sent or "a_final" not in self.ack.pending:
                raise ValueError("stage K16 malformed pending action")
            response = unpackb(message)
            if not isinstance(response, dict) or "stage_chunk" in response:
                raise ValueError("stage K16 unexpected action response")
            response["stage_chunk"] = dict(self.ack.pending)
            message = Packer().pack(response)
            await self._socket.send(message)
            self.ack.sent = True
        else:
            await self._socket.send(message)


def install_stage_chunk_ack_client(evaluator, output, current_unit, current_tick, execution_steps=16):
    """Bind receipts to one native application (no client-side action replay)."""
    import importlib
    import torch
    if execution_steps != 16:
        raise ValueError("stage K16 client supports K16 only")
    policy = evaluator.policy
    original_reset = policy.reset
    original_apply = evaluator._apply_actions
    pending = None
    applied_counts = {}
    previous = None
    first = True

    class Proxy:
        def __init__(self, socket, decode):
            self.socket = socket
            self.decode = decode
            self.receipt = None
            self.capture = False

        def __getattr__(self, key):
            return getattr(self.socket, key)

        def recv(self, *args, **kwargs):
            response = self.socket.recv(*args, **kwargs)
            if self.capture:
                value = self.decode(response)
                if not isinstance(value, dict) or "action" not in value or "stage_chunk" not in value:
                    raise RuntimeError("stage K16 refuses to resend an unreceipted or malformed response")
                self.receipt = value["stage_chunk"]
            return response

        def confirm(self, wire, packer):
            keys = ("connection_id","epoch","tick","chunk_index")
            self.socket.send(packer.pack({"stage_chunk_applied": {k:wire[k] for k in keys}}))
            data = self.decode(self.socket.recv())
            committed = data.get("stage_chunk_committed") if isinstance(data, dict) else None
            if committed != dict(wire, dispatch_status="client_application_acknowledged"):
                raise RuntimeError("stage K16 committed receipt does not match applied response")
            return committed

    def reset(*args, **kwargs):
        nonlocal first
        if pending is not None:
            raise RuntimeError("stage K16 cannot reset while action is unacknowledged")
        result = original_reset(*args, **kwargs)
        first = True
        return result

    def forward(obs, *args, **kwargs):
        nonlocal pending
        if pending is not None or current_unit() is None or not isinstance(obs, dict):
            raise RuntimeError("stage K16 requires registered per-step inference")
        client = policy.policy
        if getattr(client, "_ws", None) is None:
            client._ws, client._server_metadata = client._wait_for_server()
        metadata = getattr(client, "_server_metadata", None)
        if (not isinstance(metadata, dict) or metadata.get("stage_chunk_ack_required") is not True
                or metadata.get("execution_steps") != execution_steps):
            raise RuntimeError("stage K16 ready service ACK capability mismatch")
        client._allow_reconnect = False  # fail the unit instead of automatically repeating an observation
        client._action_chunk_size = 0
        client._chunk_requests_supported = False
        client._action_chunk = None
        client._action_chunk_index = 0
        if not isinstance(client._ws, Proxy):
            decode = getattr(importlib.import_module(client.__class__.__module__), "unpackb", None)
            if not callable(decode):
                raise RuntimeError("stage K16 client lacks native decoder")
            client._ws = Proxy(client._ws, decode)
        proxy = client._ws
        proxy.capture = True
        proxy.receipt = None
        try:
            action = client.act(dict(obs, stage_chunk_per_step=True)).detach().cpu()
        finally:
            proxy.capture = False
        wire = proxy.receipt
        if not isinstance(wire, dict) or set(wire)!={"connection_id","epoch","tick","chunk_index","execution_steps","a_final"}:
            raise RuntimeError("stage K16 response lacks exact application receipt")
        if (wire["execution_steps"] != execution_steps
                or not isinstance(wire["connection_id"], str) or not wire["connection_id"]
                or any(type(wire[k]) is not int for k in ("epoch","tick","chunk_index"))):
            raise RuntimeError("stage K16 malformed receipt")
        same = previous is not None and previous["connection_id"]==wire["connection_id"]
        if first:
            expected_tick = previous["tick"]+1 if same else 1
            expected_index = 0
            if same and wire["epoch"]<=previous["epoch"]:
                raise RuntimeError("stage K16 reset did not invalidate prior chunk")
        else:
            if not same or wire["epoch"]!=previous["epoch"]:
                raise RuntimeError("stage K16 connection or reset changed mid-unit")
            expected_tick = previous["tick"]+1
            expected_index = (previous["chunk_index"]+1)%execution_steps
        if (wire["tick"]!=expected_tick or wire["chunk_index"]!=expected_index
                or action.numel()!=23 or not torch.isfinite(action).all()
                or not torch.equal(action.reshape(-1), torch.as_tensor(wire["a_final"], dtype=action.dtype).reshape(-1))):
            raise RuntimeError("stage K16 receipt sequence or action mismatch")
        pending = (client, proxy, wire)
        policy.last_action = action
        return action

    def apply(actions, active_env_indices):
        nonlocal pending, previous, first
        if list(active_env_indices)!=[0] or pending is None:
            raise RuntimeError("stage K16 apply requires one pending registered action")
        client, proxy, wire = pending
        action = torch.as_tensor(actions[0]).detach().cpu().reshape(-1)
        if not torch.equal(action, torch.as_tensor(wire["a_final"],dtype=action.dtype).reshape(-1)):
            raise RuntimeError("stage K16 native apply differs from post-safety command")
        unit = current_unit()
        if unit is None:
            raise RuntimeError("stage K16 application missing registered unit")
        result = original_apply(actions, active_env_indices)
        stem = unit.get("attempt_artifact_id", unit["unit_id"])
        applied_counts[stem] = applied_counts.get(stem,0)+1
        committed = proxy.confirm(wire, client._packer)
        path = Path(output)/"stage_chunk_applied"/(stem+".jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(dict(committed,control_tick=current_tick()+1,a_applied=action.tolist(),
                event="stage_chunk_applied"),allow_nan=False)+"\n")
        previous = wire
        pending = None
        first = False
        return result

    policy.forward = forward
    policy.reset = reset
    evaluator._apply_actions = apply

    def terminal(unit):
        from hashlib import sha256
        stem = unit.get("attempt_artifact_id", unit["unit_id"])
        count = applied_counts.get(stem)
        path = Path(output)/"stage_chunk_applied"/(stem+".jsonl")
        evidence = {"native_applied_count": count, "ack_count": None, "cache_epochs": None,
                    "journal_sha256": None, "complete": False}
        try:
            if path.is_symlink() or path.parent.is_symlink() or path.stat().st_size > 8*1024*1024:
                raise ValueError("unexpected stage chunk receipt file")
            data=path.read_bytes()
            rows=[json.loads(line) for line in data.splitlines()]
            evidence["journal_sha256"]=sha256(data).hexdigest()
            if not rows or any(row["event"]!="stage_chunk_applied" or
                    row["dispatch_status"]!="client_application_acknowledged" or row["control_tick"]!=i+1
                    or row["chunk_index"]!=i%16 or len(row["a_applied"])!=23
                    or row["epoch"]!=rows[0]["epoch"] or row["connection_id"]!=rows[0]["connection_id"]
                    or row["tick"]!=rows[0]["tick"]+i for i,row in enumerate(rows)):
                raise ValueError("noncontiguous stage chunk receipt sequence")
            evidence.update(ack_count=len(rows), cache_epochs=[rows[0]["epoch"]],
                            complete=pending is None and count==len(rows)==current_tick())
        except (OSError,ValueError,KeyError,TypeError):
            pass
        return evidence

    return terminal


def compact_stage_chunk_records(records):
    return [{**{k:r.get(k) for k in ("unit_id","seed","valid","steps","video_ref")},
             "stage_chunk_receipt":r.get("stage_chunk_receipt")} for r in records]
