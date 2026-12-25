"""Client-side proof and exact-tick alignment for opt-in Action Mux runs.

Receiving a WebSocket action is not proof that an environment applied it.  The
evaluator calls this journal only after its native ``env.step`` returns.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping


class ActionMuxApplyJournal:
    """Validate one outstanding server response and commit it after apply."""

    def __init__(self) -> None:
        self.connection_id: str | None = None
        self.last_tick: int | None = None
        self.pending: dict[str, Any] | None = None

    def receive(self, wire: Mapping[str, Any]) -> dict[str, Any]:
        if self.pending is not None:
            raise ValueError("previous Action Mux tick has no successful environment application")
        if not isinstance(wire, Mapping):
            raise ValueError("Action Mux response metadata must be an object")
        connection_id = wire.get("connection_id")
        tick = wire.get("tick")
        if not isinstance(connection_id, str) or not connection_id:
            raise ValueError("Action Mux response is missing connection_id")
        if type(tick) is not int or tick < 1:
            raise ValueError("Action Mux response tick must be a positive integer")
        expected = 1 if self.connection_id != connection_id else (self.last_tick or 0) + 1
        if tick != expected:
            raise ValueError(f"Action Mux response tick out of order: expected {expected}, got {tick}")
        for name in ("a_final", "source", "clear_te"):
            if name not in wire:
                raise ValueError(f"Action Mux response is missing {name}")
        self.pending = dict(wire)
        return self.pending

    def commit_applied(self, connection_id: str, applied_tick: int) -> None:
        if self.pending is None:
            raise ValueError("no pending Action Mux response to confirm")
        if (self.pending.get("connection_id") != connection_id
                or self.pending.get("tick") != applied_tick):
            raise ValueError("applied Action Mux tick does not match pending response")
        self.connection_id = connection_id
        self.last_tick = applied_tick
        self.pending = None


def _plain(value: Any) -> Any:
    """Convert numpy/torch-like values into JSON-compatible values."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def archive_action_mux_attempt(output: str | Path, stem: str) -> None:
    """Keep interrupted stage receipts separate from the restarted attempt."""
    import uuid
    root = Path(output)
    token = uuid.uuid4().hex
    for folder in ('action_mux_applied', 'action_mux_server'):
        path = root / folder / (stem + '.jsonl')
        if path.exists():
            interrupted = root / 'interrupted'
            interrupted.mkdir(exist_ok=True)
            path.rename(interrupted / (stem + '-' + folder + '-' + token + '.jsonl'))


def append_action_mux_applied(path: str | Path, wire: Mapping[str, Any], *,
                              monotonic_ns: int, measured_q_actual: Any,
                              measured_at_monotonic_ns: int,
                              control_tick: int | None = None,
                              applied_action: Any | None = None) -> dict[str, Any]:
    """Append one post-``env.step`` receipt; caller commits the journal after all envs."""
    row = dict(wire)
    row.update(
        event="action_mux_applied",
        applied_tick=wire["tick"],
        client_monotonic_ns=int(monotonic_ns),
        control_tick=control_tick,
        measured_q_actual=_plain(measured_q_actual),
        measured_at_monotonic_ns=int(measured_at_monotonic_ns),
    )
    if applied_action is not None:
        row["applied_action"] = _plain(applied_action)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
    return row


def align_action_mux_records(server_records: Iterable[Mapping[str, Any]],
                             applied_records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Join records by exact connection/tick, rejecting gaps, duplicates and reordering."""
    server = list(server_records)
    applied = list(applied_records)
    if len(server) != len(applied):
        raise ValueError(f"Action Mux tick count mismatch: server={len(server)}, applied={len(applied)}")

    def key(row: Mapping[str, Any], tick_field: str) -> tuple[str, int]:
        connection_id = row.get("connection_id")
        tick = row.get(tick_field)
        if not isinstance(connection_id, str) or not connection_id:
            raise ValueError("Action Mux record is missing connection_id")
        if type(tick) is not int or tick < 1:
            raise ValueError(f"Action Mux record has invalid {tick_field}")
        return connection_id, tick

    server_keys = [key(row, "tick") for row in server]
    applied_keys = [key(row, "applied_tick") for row in applied]
    if len(set(server_keys)) != len(server_keys) or len(set(applied_keys)) != len(applied_keys):
        raise ValueError("duplicate Action Mux connection/tick record")
    for rows, keys, label in ((server, server_keys, "server"), (applied, applied_keys, "applied")):
        for index in range(1, len(keys)):
            previous, current = keys[index - 1], keys[index]
            if current[0] != previous[0] or current[1] != previous[1] + 1:
                raise ValueError(f"{label} Action Mux ticks are missing or out of order")
    if server_keys != applied_keys:
        raise ValueError("server and applied Action Mux ticks do not align exactly")
    for sent, actual in zip(server, applied):
        if sent.get("rule_detail") != actual.get("rule_detail"):
            raise ValueError("Action Mux server/application rule_detail differs")
    return [dict(server=server_row, applied=applied_row)
            for server_row, applied_row in zip(server, applied)]
