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
    def __init__(self, steps, *, full_controls=None):
        if steps != 16 and not (steps == 1 and full_controls):
            raise ValueError("stage chunk acknowledgement supports K16 only")
        self.steps = steps
        self.gripper = None
        if full_controls and full_controls["task40_gripper_open_confirm_ticks"]:
            from .action_mux import ActionMux
            self.gripper = ActionMux(enabled=True, gripper_open_confirm_ticks=full_controls["task40_gripper_open_confirm_ticks"])
        self.connection_id = uuid4().hex
        self.tick = 0
        self.epoch = 0
        self.pending = None
        self.sent = False

    def reset(self):
        self.pending = None
        self.sent = False
        self.epoch += 1
        if self.gripper is not None:
            self.gripper.reset()

    def require_observation(self, obs):
        if not isinstance(obs, dict) or obs.get("stage_chunk_per_step") is not True:
            raise ValueError("stage K16 requires one request per applied step")
        if self.pending is not None:
            raise ValueError("stage K16 application acknowledgement is missing")

    def prepare(self, index, advance):
        if self.pending is not None:
            raise ValueError("stage K16 action already pending")
        self.pending = dict(tick=self.tick+1, connection_id=self.connection_id,
                            epoch=self.epoch, chunk_index=index, execution_steps=self.steps)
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
        if self.gripper is not None:
            import numpy as np
            self.gripper.commit_final(np.asarray(pending["a_final"], dtype=np.float64),
                                      dispatch_status="client_application_acknowledged")
        self._advance()
        self.tick = pending["tick"]
        self.pending = None
        self.sent = False
        return dict(pending, dispatch_status="client_application_acknowledged")


def install_full_task_filter(wrapper, acknowledgement, *, k16):
    """Apply #118 before the final safety gate; commit its state only on native ACK."""
    raw_act, raw_reset = wrapper.act, wrapper.reset
    def act(obs):
        if not k16:  # preserve native TE (not receding-horizon K=1)
            acknowledgement.require_observation(obs)
        action = raw_act(obs)
        if not k16:
            acknowledgement.prepare(0, lambda: None)
        if acknowledgement.gripper is not None:
            import torch
            value = acknowledgement.gripper.step(action.detach().cpu().numpy())
            return torch.as_tensor(value, dtype=action.dtype, device=action.device)
        return action
    wrapper.act = act
    if not k16:  # K16 already installs the reset with its connection-local cursor
        def reset(*args, **kwargs):
            acknowledgement.reset()
            return raw_reset(*args, **kwargs)
        wrapper.reset = reset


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


def install_stage_chunk_ack_client(evaluator, output, current_unit, current_tick, execution_steps=16, *, full_controls=None, independent=False, bind_unit=False, client_transform=None):
    """Bind receipts to one native application (no client-side action replay)."""
    import importlib
    import torch
    if execution_steps != 16 and not (execution_steps == 1 and full_controls):
        raise ValueError("stage K16 client supports K16 only")
    folder = "task40_control_applied" if full_controls and not independent else "stage_chunk_applied"
    if client_transform is not None and (not full_controls or independent):
        raise ValueError("client geometry is full-task only")
    wire_journals = {}
    policy = evaluator.policy
    original_reset = policy.reset
    original_apply = evaluator._apply_actions
    pending = None
    # On the opt-in full-task path, a native apply or lost ACK can leave the
    # physical outcome uncertain. Never attempt that action a second time.
    application_attempted = False
    applied_counts = {}
    previous = None
    first = True

    def source_identity(unit):
        return {k:unit[k] for k in ('unit_id','source_episode_id','state_ref','seed','attempt')} if bind_unit else {}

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
                or metadata.get("execution_steps") != execution_steps
                or metadata.get("task40_controls") != full_controls):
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
        nonlocal pending, previous, first, application_attempted
        if list(active_env_indices)!=[0] or pending is None:
            raise RuntimeError("stage K16 apply requires one pending registered action")
        if full_controls and application_attempted:
            raise RuntimeError("refusing to replay an unconfirmed full-task action")
        client, proxy, wire = pending
        action = torch.as_tensor(actions[0]).detach().cpu().reshape(-1)
        if not torch.equal(action, torch.as_tensor(wire["a_final"],dtype=action.dtype).reshape(-1)):
            raise RuntimeError("stage K16 native apply differs from post-safety command")
        unit = current_unit()
        if unit is None:
            raise RuntimeError("stage K16 application missing registered unit")
        if full_controls:
            application_attempted = True
        if client_transform is not None:
            changed = client_transform(actions)
            physical = torch.as_tensor(changed[0]).detach().cpu().reshape(-1)
            if (physical.shape != action.shape or physical.dtype != action.dtype
                    or not torch.isfinite(physical).all()
                    or not torch.equal(physical[[14,22]],action[[14,22]])):
                raise ValueError("invalid client-side corrected action")
            actions, action = changed, physical
        result = original_apply(actions, active_env_indices)
        stem = unit.get("attempt_artifact_id", unit["unit_id"])
        applied_counts[stem] = applied_counts.get(stem,0)+1
        committed = proxy.confirm(wire, client._packer)
        path = Path(output)/folder/(stem+".jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a",encoding="utf-8") as stream:
            line = json.dumps(dict(committed,control_tick=current_tick()+1,a_applied=action.tolist(),
                **({"applied_dtype": str(action.numpy().dtype)} if full_controls else {}),
                event="stage_chunk_applied",**source_identity(unit)),allow_nan=False)+"\n"
            stream.write(line)
        if client_transform is not None:
            from hashlib import sha256
            if stem not in wire_journals:
                wire_journals[stem] = sha256()
            wire_journals[stem].update(line.encode("utf-8"))
        previous = wire
        pending = None
        application_attempted = False
        first = False
        return result

    policy.forward = forward
    policy.reset = reset
    evaluator._apply_actions = apply

    def terminal(unit):
        from hashlib import sha256
        stem = unit.get("attempt_artifact_id", unit["unit_id"])
        count = applied_counts.get(stem)
        path = Path(output)/folder/(stem+".jsonl")
        evidence = {"native_applied_count": count, "ack_count": None, "cache_epochs": None,
                    "journal_sha256": None, "complete": False}
        try:
            if full_controls:
                # Full rollouts can exceed the independent stage's 8 MiB cap.
                # Verify the journal in bounded memory, including incomplete last actions.
                import numpy as np
                h = sha256()
                epoch = connection = first_tick = None
                n = 0
                if path.is_symlink() or path.parent.is_symlink():
                    raise ValueError("unexpected full-task receipt path")
                with path.open("rb") as stream:
                    for line in stream:
                        row = json.loads(line)
                        h.update(line)
                        if any(row.get(k)!=v for k,v in source_identity(unit).items()):
                            raise ValueError("ACK belongs to a different certified unit")
                        if n == 0:
                            epoch, connection, first_tick = row["epoch"], row["connection_id"], row["tick"]
                        if (row["event"] != "stage_chunk_applied" or row["control_tick"] != n+1
                                or row["chunk_index"] != n % execution_steps or row["tick"] != first_tick+n
                                or (row["epoch"], row["connection_id"]) != (epoch, connection)
                                or row["dispatch_status"] != "client_application_acknowledged"
                                or row["execution_steps"] != execution_steps
                                or row["applied_dtype"] not in ("float32", "float64")
                                or len(row["a_applied"]) != 23 or len(row["a_final"]) != 23
                                or not all(math.isfinite(x) for x in row["a_applied"])
                                or not all(math.isfinite(x) for x in row["a_final"])):
                            raise ValueError("invalid full-task application journal")
                        physical = np.asarray(row["a_applied"], dtype=row["applied_dtype"])
                        nominal = np.asarray(row["a_final"], dtype=row["applied_dtype"])
                        if client_transform is not None:
                            if not np.array_equal(physical[[14,22]],nominal[[14,22]]):
                                raise ValueError("client transform changed grippers")
                        elif not np.array_equal(row["a_applied"], nominal):
                            raise ValueError("invalid full-task application journal")
                        n += 1
                if client_transform is not None and (stem not in wire_journals or
                        h.digest() != wire_journals[stem].digest()):
                    raise ValueError("physical action digest mismatch")
                return dict(native_applied_count=count, ack_count=n, journal_sha256=h.hexdigest(),
                            cache_epochs=[epoch], complete=bool(n and pending is None and count==n==current_tick()))
            if path.is_symlink() or path.parent.is_symlink():
                raise ValueError("unexpected stage chunk receipt path")
            # Registered stage budgets may be longer than the old door smoke.
            # Do not impose a door-sized aggregate cap or load the whole journal.
            h = sha256()
            first_tick = epoch = connection = None
            n = 0
            with path.open("rb") as stream:
                while line := stream.readline(65537):
                    if len(line) > 65536 or not line.endswith(b"\n"):
                        raise ValueError("invalid stage receipt line")
                    h.update(line)
                    row = json.loads(line)
                    if any(row.get(k)!=v for k,v in source_identity(unit).items()):
                        raise ValueError("ACK belongs to a different certified unit")
                    if n == 0:
                        epoch, connection, first_tick = row["epoch"], row["connection_id"], row["tick"]
                    if (row["event"]!="stage_chunk_applied"
                            or row["dispatch_status"]!="client_application_acknowledged" or row["control_tick"]!=n+1
                            or row["chunk_index"]!=n%16 or len(row["a_applied"])!=23
                            or (row["epoch"],row["connection_id"],row["tick"])!=(epoch,connection,first_tick+n)):
                        raise ValueError("noncontiguous stage chunk receipt sequence")
                    n += 1
            if n:
                evidence.update(journal_sha256=h.hexdigest(), ack_count=n, cache_epochs=[epoch],
                                complete=pending is None and count==n==current_tick())
        except (OSError,ValueError,KeyError,TypeError):
            pass
        return evidence

    return terminal


def compact_stage_chunk_records(records):
    return [{**{k:r.get(k) for k in ("unit_id","source_episode_id","seed","valid","steps","video_ref")},
             "stage_chunk_receipt":r.get("stage_chunk_receipt")} for r in records]
