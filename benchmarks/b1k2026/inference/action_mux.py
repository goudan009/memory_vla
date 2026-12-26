"""Opt-in, per-connection action multiplexer.

This module is deliberately independent from torch, the simulator and the
websocket server.  It operates on one decoded 23-channel native action and
uses only the measured raw61 proprioception supplied by the caller.  The
server remains responsible for the authoritative safety gate and for calling
``commit_final`` only after an action was successfully sent.
"""
from __future__ import annotations

import math
import time
from copy import deepcopy
from collections import OrderedDict
from typing import Any, Callable, Mapping

import numpy as np


GROUPS = OrderedDict((
    ("base", slice(0, 3)),
    ("torso", slice(3, 7)),
    ("left_arm", slice(7, 14)),
    ("left_gripper", slice(14, 15)),
    ("right_arm", slice(15, 22)),
    ("right_gripper", slice(22, 23)),
))
SOURCES = ("MODEL", "CODE", "HUMAN")
RAW61_DIM = 61
ACTION_DIM = 23

# Native proprioception mapping from the frozen contract.
_Q_SLICES = {
    "torso": slice(53, 57),
    "left_arm": slice(3, 10),
    "right_arm": slice(28, 35),
}


def _finite_vector(value: Any, width: int, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (width,) or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must have shape ({width},)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return np.asarray(array, dtype=np.float64).copy()


def _source_dict(values: Mapping[str, str]) -> dict[str, str]:
    return {name: str(values[name]) for name in GROUPS}


class ActionMux:
    """Thread-safe core for one policy connection.

    The evaluator owns one instance and calls :meth:`step` once per decoded
    action and :meth:`commit_final` only after the post-safety action has been
    successfully dispatched.  Control calls may arrive from another thread;
    a small re-entrant lock keeps state transitions atomic without creating a
    worker thread or a listener on import.
    """

    def __init__(self, enabled: bool = False, *, timeout_s: float = 0.5,
                 joint_step_limit: float = math.radians(2),
                 base_step_limit: float = 0.05,
                 gripper_step_limit: float = 0.1,
                 gripper_release_guard: dict[str, int] | None = None,
                 clear_te_on_return: bool = True,
                 clear_te: Callable[[], None] | None = None,
                 record: Callable[[dict[str, Any]], None] | None = None,
                 rules: Any = None, clock: Callable[[], float] = time.monotonic):
        for value, name in ((timeout_s, "timeout_s"),
                            (joint_step_limit, "joint_step_limit"),
                            (base_step_limit, "base_step_limit"),
                            (gripper_step_limit, "gripper_step_limit")):
            if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if float(joint_step_limit) > math.radians(2):
            raise ValueError("joint_step_limit must not exceed two degrees")
        if type(clear_te_on_return) is not bool:
            raise ValueError("clear_te_on_return must be bool")
        if gripper_release_guard is not None:
            if (not isinstance(gripper_release_guard, dict)
                    or set(gripper_release_guard) != {"min_open_ticks", "max_hold_ticks"}):
                raise ValueError("gripper_release_guard needs min_open_ticks and max_hold_ticks")
            minimum, maximum = (gripper_release_guard["min_open_ticks"],
                                gripper_release_guard["max_hold_ticks"])
            if (type(minimum) is not int or type(maximum) is not int
                    or not 2 <= minimum <= maximum <= 100):
                raise ValueError("gripper release ticks require 2 <= min_open_ticks <= max_hold_ticks <= 100")
            gripper_release_guard = dict(min_open_ticks=minimum, max_hold_ticks=maximum)
        self.enabled = bool(enabled)
        self.timeout_s = float(timeout_s)
        self.joint_step_limit = float(joint_step_limit)
        self.base_step_limit = float(base_step_limit)
        self.gripper_step_limit = float(gripper_step_limit)
        self.clear_te_on_return = clear_te_on_return
        self.clear_te = clear_te
        self.record = record
        self.rules = rules
        self.gripper_release_guard = gripper_release_guard
        self.clock = clock
        # Importing threading is harmless and does not start a thread.
        import threading
        self._lock = threading.RLock()
        self.reset()

    @staticmethod
    def _action(value: Any) -> tuple[np.ndarray, np.ndarray]:
        raw = np.asarray(value)
        if raw.ndim not in (1, 2) or raw.shape[-1] != ACTION_DIM:
            raise ValueError("expected one R1Pro action with 23 channels")
        if raw.ndim == 2 and raw.shape[0] != 1:
            raise ValueError("ActionMux accepts one robot/action only")
        if raw.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("action must have float32 or float64 dtype")
        flat = np.asarray(raw.reshape(ACTION_DIM), dtype=np.float64)
        return raw, flat

    @staticmethod
    def _q(value: Any) -> np.ndarray | None:
        if value is None:
            return None
        return _finite_vector(value, RAW61_DIM, "q_actual")

    def reset(self, *, preserve_sequence: bool = False) -> None:
        with self._lock:
            sequence = getattr(self, "_tick", 0) if preserve_sequence else 0
            self._sources = {name: "MODEL" for name in GROUPS}
            self._targets: dict[str, np.ndarray | None] = {name: None for name in GROUPS}
            self._leases: dict[str, float | None] = {name: None for name in GROUPS}
            self._transition = {name: False for name in GROUPS}
            self._previous_final: np.ndarray | None = None
            self._last_q: np.ndarray | None = None
            self._last_output: np.ndarray | None = None
            self._last_model: np.ndarray | None = None
            self._pending: dict[str, Any] | None = None
            self._revision = 0
            self._last_source = {name: "MODEL" for name in GROUPS}
            self._paused = False
            self._pause_lease: float | None = None
            self._pending_step = False
            self._step_token = 0
            self._tick = sequence
            self._last_reason = None
            # Temporal-ensemble clearing is a transport side effect.  Keep a
            # generation so a failed send or stale pending action cannot
            # consume a newer return-to-MODEL request.
            self._clear_te_token = 0
            self._clear_te_pending = False
            self._automatic_base = False
            self._release_hold = {"left_gripper": (0, 0.0), "right_gripper": (0, 0.0)}
            self._last_model_gripper = {"left_gripper": None, "right_gripper": None}
            hook = getattr(self.rules, "reset", None)
            if self.enabled and callable(hook):
                hook()

    def _now(self, now: float | None) -> float:
        value = self.clock() if now is None else now
        if isinstance(value, bool) or not math.isfinite(float(value)):
            raise ValueError("invalid clock value")
        return float(value)

    def _clear_te_if_needed(self) -> None:
        if self.enabled and self.clear_te is not None:
            self._clear_te_token += 1
            self._clear_te_pending = True

    def set_source(self, group: str, source: str, *, now: float | None = None) -> None:
        if group not in GROUPS or source not in SOURCES:
            raise ValueError("unknown group or source")
        with self._lock:
            t = self._now(now)
            old = self._sources[group]
            if group == "base":
                self._automatic_base = False
            self._revision += 1
            self._sources[group] = source
            if source != "MODEL":
                self._cancel_release_hold(group)
            self._leases[group] = t if source != "MODEL" else None
            if source == "MODEL":
                self._targets[group] = None
                self._transition[group] = self._transition[group] or old != "MODEL"
            elif old != source:
                self._transition[group] = True
            self._last_reason = f"source:{group}:{source}"
            # Taking control does not invalidate model TE history. Returning
            # to MODEL queues clearing for the matching successful send.
            if self.clear_te_on_return and old != "MODEL" and source == "MODEL":
                self._clear_te_if_needed()

    def submit(self, group: str, values: Any, *, now: float | None = None) -> None:
        if group not in GROUPS:
            raise ValueError("unknown group")
        target = _finite_vector(values, GROUPS[group].stop - GROUPS[group].start, "target")
        with self._lock:
            t = self._now(now)
            self._revision += 1
            if group == "base":
                self._automatic_base = False
            if self._sources[group] != "HUMAN":
                self._transition[group] = True
            self._sources[group] = "HUMAN"
            self._cancel_release_hold(group)
            self._targets[group] = target
            self._leases[group] = t
            self._last_reason = f"submit:{group}"

    def heartbeat(self, *, now: float | None = None) -> None:
        with self._lock:
            t = self._now(now)
            for group, source in self._sources.items():
                if source != "MODEL":
                    self._leases[group] = t
            if self._paused:
                self._pause_lease = t

    def heartbeat_code(self, groups, *, now: float | None = None) -> None:
        """Renew only in-process rules selected by an explicit launch mode."""
        with self._lock:
            t = self._now(now)
            for group in groups:
                if self._sources[group] == "CODE":
                    self._leases[group] = t

    def return_all(self) -> None:
        with self._lock:
            self._revision += 1
            changed = False
            for group in GROUPS:
                if self._sources[group] != "MODEL":
                    changed = True
                    self._sources[group] = "MODEL"
                    self._leases[group] = None
                    self._targets[group] = None
                    self._transition[group] = True
            if changed and self.clear_te_on_return:
                self._clear_te_if_needed()
            self._last_reason = "return_all"

    def set_paused(self, value: bool, *, now: float | None = None) -> None:
        if type(value) is not bool:
            raise ValueError("paused must be bool")
        with self._lock:
            t = self._now(now)
            self._revision += 1
            if self._paused != value:
                self._transition = {name: True for name in GROUPS}
            self._paused = value
            if value:
                for group in self._release_hold:
                    self._cancel_release_hold(group)
            self._pending_step = False
            self._step_token += 1
            self._pause_lease = t if value else None
            self._last_reason = "paused" if value else "resumed"

    def _cancel_release_hold(self, group: str) -> None:
        if self.gripper_release_guard is not None and group in self._release_hold:
            self._release_hold[group] = (0, 0.0)
            self._last_model_gripper[group] = None

    def single_step(self) -> None:
        with self._lock:
            if not self._paused:
                raise ValueError("single_step requires paused state")
            self._pending_step = True
            self._step_token += 1
            self._revision += 1
            self._last_reason = "single_step_pending"

    def reanchor(self) -> None:
        with self._lock:
            self._revision += 1
            hook = getattr(self.rules, "reanchor", None)
            if callable(hook):
                hook()
            self._last_reason = "reanchor_pending"

    def configure_unloading(self, enabled: bool, *, holding=None, target=None, now=None) -> None:
        if type(enabled) is not bool or (holding is not None and type(holding) is not bool):
            raise ValueError("unloading and holding require explicit boolean values")
        values = None if target is None else _finite_vector(target, 3, "unload target")
        if values is not None and np.any(np.abs(values) > 1):
            raise ValueError("native base target must lie within [-1, 1]")
        with self._lock:
            if self.rules is None:
                raise ValueError("CODE rules are unavailable")
            self.rules.set_unloading(enabled)
            self.rules.set_holding_evidence(holding)
            self.rules.set_unload_target(values)
            self.set_source("base", "CODE" if enabled else "MODEL", now=now)

    def _expire(self, t: float) -> dict[str, str]:
        expired = {}
        for group, source in self._sources.items():
            lease = self._leases[group]
            if source != "MODEL" and lease is not None and t - lease > self.timeout_s:
                self._sources[group] = "MODEL"
                self._targets[group] = None
                self._leases[group] = None
                self._transition[group] = True
                if self.clear_te_on_return:
                    self._clear_te_if_needed()
                self._last_reason = f"timeout:{group}"
                expired[group] = "heartbeat_timeout_model"
        if self._paused and self._pause_lease is not None and t - self._pause_lease > self.timeout_s:
            self._paused = False
            self._pending_step = False
            self._step_token += 1
            self._transition = {name: True for name in GROUPS}
            self._last_reason = "pause_timeout"
            expired["pause"] = "heartbeat_timeout_resume"
        return expired

    def _anchor(self, group: str, model: np.ndarray, q: np.ndarray | None) -> np.ndarray | None:
        if self._previous_final is not None and np.isfinite(self._previous_final[GROUPS[group]]).all():
            return self._previous_final[GROUPS[group]].copy()
        if group in _Q_SLICES:
            if q is None:
                return None
            return q[_Q_SLICES[group]].copy()
        if group == "base":
            return np.zeros(3, dtype=np.float64)
        return model[GROUPS[group]].copy()

    def _target_for(self, group: str, model: np.ndarray, q: np.ndarray | None, t: float,
                    rules=None, *, source_override: str | None = None) -> tuple[np.ndarray, str]:
        source = self._sources[group] if source_override is None else source_override
        if not np.isfinite(model[GROUPS[group]]).all():
            if self._previous_final is None:
                raise ValueError(f"no finite model or committed final for {group}")
            self._transition[group] = True
            return self._previous_final[GROUPS[group]].copy(), "model_nonfinite_hold"
        if source == "MODEL":
            target = model[GROUPS[group]].copy()
            reason = "model"
        elif source == "HUMAN":
            target = None if self._targets[group] is None else self._targets[group].copy()
            reason = "human"
        else:
            target = None
            reason = "code"
            if rules is not None and hasattr(rules, "target"):
                try:
                    result = rules.target(group, model.copy(),
                                               None if q is None else q.copy(),
                                               None if self._previous_final is None else self._previous_final.copy(), now=t)
                    if result is not None:
                        target = _finite_vector(result, GROUPS[group].stop - GROUPS[group].start, "CODE target")
                        reason = "code:" + str(getattr(rules, "last_reason", "target_available"))
                except Exception:
                    self._sources[group] = "MODEL"
                    self._leases[group] = None
                    self._transition[group] = True
                    if self.clear_te_on_return:
                        self._clear_te_if_needed()
                    reason = "code_error_model"
            if target is None:
                target = model[GROUPS[group]].copy()
                if reason != "code_error_model":
                    reason = "code_unavailable_model"
        if target is None or not np.isfinite(target).all():
            if self._previous_final is not None and np.isfinite(self._previous_final[GROUPS[group]]).all():
                return self._previous_final[GROUPS[group]].copy(), reason + "_hold"
            raise ValueError(f"no finite target for {group}")
        return target, reason

    def _limit(self, group: str, target: np.ndarray, model: np.ndarray, q: np.ndarray | None,
               *, force_active: bool = False) -> tuple[np.ndarray, str]:
        active = force_active or self._sources[group] != "MODEL" or self._transition[group]
        if not active:
            return target, "model_direct"
        anchor = self._anchor(group, model, q)
        if anchor is None:
            self._sources[group] = "MODEL"
            self._leases[group] = None
            if self.clear_te_on_return:
                self._clear_te_if_needed()
            # With no committed command or measured joint position, only the
            # original finite model command is available as a fallback.
            fallback = model[GROUPS[group]].copy()
            if not np.isfinite(fallback).all():
                raise ValueError(f"missing feedback and finite fallback for {group}")
            return fallback, "missing_feedback_model"
        limit = self.base_step_limit if group == "base" else self.gripper_step_limit if "gripper" in group else self.joint_step_limit
        out = anchor + np.clip(target - anchor, -limit, limit)
        return out, "slew"

    def _canonical_clamp(self, action: np.ndarray) -> np.ndarray:
        from .action_safety import clamp_position_targets
        safe, _ = clamp_position_targets(action)
        return np.asarray(safe, dtype=action.dtype)

    def step(self, a_vla: Any, q_actual: Any = None, *, now: float | None = None) -> Any:
        if not self.enabled:
            return a_vla
        raw, model = self._action(a_vla)
        q = self._q(q_actual)
        with self._lock:
            t = self._now(now)
            expired = self._expire(t)
            self._last_q = None if q is None else q.copy()
            self._last_model = model.copy()
            self._pending = None
            direct = (not self._paused and not any(self._transition.values())
                      and all(source == "MODEL" for source in self._sources.values())
                      and np.isfinite(model).all()
                      and not bool(getattr(self.rules, "arm_monitor_enabled", False))
                      and self.gripper_release_guard is None)
            if direct:
                self._last_output = model.copy()
                self._last_source = _source_dict(self._sources)
                self._last_reason = "model_direct"
                self._pending = {"revision": self._revision, "targets": {},
                                 "single_step": None, "reason": self._last_reason,
                                 "clear_te_token": None, "clear_te_groups": ()}
                return a_vla
            candidate = model.copy()
            reasons = {}
            if expired:
                reasons["events"] = expired
            targets = {}
            pending_rules = deepcopy(self.rules) if self.rules is not None else None
            arm_targets = {}
            arm_source_updates = {}
            automatic_base = self._automatic_base
            rule_detail = None
            if (pending_rules is not None
                    and bool(getattr(pending_rules, "arm_monitor_enabled", False))):
                evaluation = pending_rules.evaluate_arms(
                    model.copy(), None if q is None else q.copy(),
                    None if self._previous_final is None else self._previous_final.copy(),
                    now=t)
                arm_targets = evaluation["targets"]
                arm_source_updates = evaluation["sources"]
                rule_detail = evaluation["detail"]
                for group in ("left_arm", "right_arm"):
                    if self._sources[group] == "HUMAN":
                        arm_targets.pop(group, None)
                        arm_source_updates.pop(group, None)
                        rule_detail["arms"][group]["control_suppressed"] = "human_selected"
                # Own the base only while an effective automatic arm unloads.
                # Explicit CODE/HUMAN control keeps its existing target policy.
                if (not pending_rules.monitor_only and self._sources["base"] != "HUMAN"
                        and (self._sources["base"] == "MODEL" or automatic_base)):
                    if arm_targets:
                        arm_targets["base"] = np.zeros(3, dtype=np.float64)
                        arm_source_updates["base"] = "CODE"
                        automatic_base = True
                    elif automatic_base:
                        arm_source_updates["base"] = "MODEL"
                        automatic_base = False
            step_sources = dict(self._sources)
            step_sources.update(arm_source_updates)
            if self._paused and not self._pending_step:
                if self._previous_final is not None and np.isfinite(self._previous_final).all():
                    candidate = self._previous_final.copy()
                elif q is not None:
                    for group, q_slice in _Q_SLICES.items():
                        candidate[GROUPS[group]] = q[q_slice]
                if not np.isfinite(candidate).all():
                    raise ValueError("pause requires finite hold commands")
                candidate[GROUPS["base"]] = 0.0
                for group, slc in GROUPS.items():
                    candidate[slc], _ = self._limit(group, candidate[slc], model, q)
                reasons["pause"] = "hold"
            else:
                for group, slc in GROUPS.items():
                    if group in arm_targets:
                        target = arm_targets[group].copy()
                        reason = "arm_rule:unloading"
                    else:
                        target, reason = self._target_for(
                            group, model, q, t, pending_rules,
                            source_override=arm_source_updates.get(group))
                    candidate[slc] = target
                    reasons[group] = reason
                # Project only controlled targets. Untouched MODEL groups stay
                # bit-exact here and pass the installed authoritative gate later.
                projected = self._canonical_clamp(candidate)
                for group, slc in GROUPS.items():
                    active = (step_sources[group] != "MODEL" or self._transition[group]
                              or group in arm_targets
                              or (group in arm_source_updates
                                  and arm_source_updates[group] != self._sources[group]))
                    holding = reasons[group] == "model_nonfinite_hold"
                    target = projected[slc].copy() if active and not holding else candidate[slc].copy()
                    if active and group == "base":
                        target = np.clip(target, -1.0, 1.0)
                    if not holding:
                        targets[group] = target.copy()
                    limited, limit_reason = self._limit(
                        group, target, model, q, force_active=active)
                    candidate[slc] = limited
                    reasons[group] += f":{limit_reason}"
            output = candidate.reshape(raw.shape).astype(raw.dtype, copy=False)
            if bool(getattr(self.rules, "arm_monitor_enabled", False)):
                flat_output = output.reshape(ACTION_DIM)
                for group in ("left_arm", "right_arm"):
                    active = (step_sources[group] != "MODEL" or self._transition[group]
                              or group in arm_source_updates)
                    anchor = self._anchor(group, model, q) if active else None
                    if anchor is None:
                        continue
                    values = flat_output[GROUPS[group]]
                    overshoot = np.abs(values.astype(np.float64) - anchor) > self.joint_step_limit
                    # Casting a boundary command can round away from its anchor.
                    values[overshoot] = np.nextafter(values[overshoot],
                        anchor.astype(raw.dtype)[overshoot])
            if not np.isfinite(output).all():
                raise ValueError("mux produced a non-finite action")
            next_release_hold = dict(self._release_hold)
            next_model_gripper = dict(self._last_model_gripper)
            release_guard_events = {}
            if self.gripper_release_guard is not None:
                flat = output.reshape(ACTION_DIM)
                minimum = self.gripper_release_guard["min_open_ticks"]
                maximum = self.gripper_release_guard["max_hold_ticks"]
                for name in ("left_gripper", "right_gripper"):
                    slc = GROUPS[name]
                    eligible = (not self._paused and not self._transition[name]
                                and self._sources[name] == "MODEL"
                                and step_sources[name] == "MODEL"
                                and np.isfinite(model[slc]).all()
                                and name not in arm_source_updates)
                    if not eligible:
                        # A guard window belongs only to a continuous MODEL
                        # command stream. Never carry it across human/code,
                        # pause, or return-to-model transitions.
                        next_release_hold[name] = (0, 0.0)
                        next_model_gripper[name] = None
                        continue
                    ticks_left, open_value = self._release_hold[name]
                    model_value = float(model[slc][0])
                    prior_model_value = self._last_model_gripper[name]
                    # Trigger only on the model's own closed->open command;
                    # the post-rule/post-clamp candidate is not evidence of
                    # model intent.
                    if ticks_left > 0 and model_value <= 0:
                        flat[slc] = np.asarray([open_value], dtype=flat.dtype)
                        release_guard_events[name] = dict(
                            event="hold_model_close_after_open", ticks_left=ticks_left,
                            output_value=float(open_value), model_value=model_value)
                    if ticks_left > 0:
                        next_release_hold[name] = (ticks_left - 1, open_value)
                    elif prior_model_value is not None and prior_model_value <= 0 < model_value:
                        opened_value = float(flat[slc][0])
                        next_release_hold[name] = (min(minimum - 1, maximum - 1), opened_value)
                        release_guard_events[name] = dict(
                            event="model_closed_to_open", ticks_left=min(minimum - 1, maximum - 1),
                            output_value=opened_value, model_value=model_value)
                    else:
                        next_release_hold[name] = (0, 0.0)
                    next_model_gripper[name] = model_value
                output = flat.reshape(raw.shape)
            safe_output = self._canonical_clamp(output).reshape(ACTION_DIM)
            for group, slc in GROUPS.items():
                active = (step_sources[group] != "MODEL" or self._transition[group]
                          or group in arm_targets
                          or (group in arm_source_updates
                              and arm_source_updates[group] != self._sources[group]))
                if not active:
                    continue
                anchor = self._anchor(group, model, q)
                if anchor is None:
                    continue
                limit = self.base_step_limit if group == "base" else self.gripper_step_limit if "gripper" in group else self.joint_step_limit
                tolerance = np.finfo(raw.dtype).eps * max(1.0, float(np.max(np.abs(anchor)))) * 4
                if np.any(np.abs(safe_output[slc] - anchor) > limit + tolerance):
                    raise ValueError("canonical safety bounds conflict with the takeover slew limit")
                if group == "base" and np.any(np.abs(safe_output[slc]) > 1):
                    raise ValueError("base command cannot satisfy both slew and native bounds")
            self._last_output = output.reshape(ACTION_DIM).copy()
            self._last_source = _source_dict(step_sources)
            self._last_reason = reasons
            clear_te_token = self._clear_te_token if self._clear_te_pending else None
            clear_te_groups = tuple(
                group for group in GROUPS
                if ((self._sources[group] == "MODEL" and self._transition[group])
                    or (group in arm_source_updates
                        and arm_source_updates[group] == "MODEL"
                        and self._sources[group] != "MODEL"))
            )
            if release_guard_events:
                for name, event in release_guard_events.items():
                    reasons[name] = str(reasons[name]) + ":gripper_release_guard:" + event["event"]
            self._pending = {"revision": self._revision, "targets": targets,
                             "single_step": self._step_token if self._paused and self._pending_step else None,
                             "rules": pending_rules,
                             "reason": reasons,
                             "clear_te_token": clear_te_token,
                             "clear_te_groups": clear_te_groups,
                             "arm_source_updates": arm_source_updates,
                             "automatic_base": automatic_base,
                             "release_hold": next_release_hold,
                             "last_model_gripper": next_model_gripper,
                             "release_guard_events": release_guard_events,
                             "rule_detail": rule_detail}
            return output

    def _pending_clear_te(self, pending) -> bool:
        if (pending is None or pending["revision"] != self._revision
                or not pending.get("clear_te_groups") or self.clear_te is None):
            return False
        explicit = (pending.get("clear_te_token") == self._clear_te_token
                    and self._clear_te_pending)
        automatic = (self.clear_te_on_return
                     and any(source == "MODEL" and self._sources[group] != "MODEL"
                             for group, source in pending.get("arm_source_updates", {}).items()))
        return bool(explicit or automatic)

    def dispatch_receipt(self, a_final: Any, q_actual: Any = None) -> dict[str, Any]:
        """Describe the pending response without advancing successful-send state."""
        _, flat = self._action(a_final)
        q = self._q(q_actual)
        with self._lock:
            pending = self._pending
            if pending is None:
                raise RuntimeError("Action Mux has no pending action")
            return dict(
                tick=self._tick + 1,
                source=dict(self._last_source),
                a_vla=self._json_vector(self._last_model),
                a_final=self._json_vector(flat),
                q_actual=None if q is None else self._json_vector(q),
                rule_reason=pending["reason"],
                clear_te=self._pending_clear_te(pending),
                clear_te_status="pending_successful_send",
                **({"gripper_release_guard": deepcopy(pending.get("release_guard_events", {}))}
                   if pending.get("release_guard_events") else {}),
                **({"rule_detail": deepcopy(pending["rule_detail"])}
                   if pending.get("rule_detail") is not None else {}),
            )

    def commit_final(self, a_final: Any, q_actual: Any = None, *, now: float | None = None,
                     dispatch_status: str = "server_sent_client_execution_unconfirmed",
                     observation_received_monotonic: float | None = None) -> dict[str, Any] | None:
        if not self.enabled:
            return
        raw, flat = self._action(a_final)
        if not np.isfinite(flat).all():
            raise ValueError("cannot commit non-finite action")
        q = self._q(q_actual)
        with self._lock:
            t = self._now(now)
            pending = self._pending
            cleared_te = False
            if pending is not None and pending["revision"] == self._revision:
                should_clear_te = self._pending_clear_te(pending)
                self._automatic_base = pending.get("automatic_base", self._automatic_base)
                if self.gripper_release_guard is not None:
                    self._release_hold = pending.get("release_hold", self._release_hold)
                    self._last_model_gripper = pending.get("last_model_gripper", self._last_model_gripper)
                if pending.get("rules") is not None:
                    self.rules.__dict__.update(pending["rules"].__dict__)
                for group, source in pending.get("arm_source_updates", {}).items():
                    if source != self._sources[group]:
                        self._transition[group] = True
                        self._sources[group] = source
                        self._targets[group] = None
                        self._leases[group] = t if source != "MODEL" else None
                for group, target in pending["targets"].items():
                    # Compare in the native output dtype to account for float32
                    # rounding. Only a successfully issued final completes handoff.
                    if np.array_equal(flat[GROUPS[group]], target.astype(raw.dtype).astype(np.float64)):
                        self._transition[group] = False
                clear_token = pending.get("clear_te_token")
                clear_groups = pending.get("clear_te_groups", ())
                explicit_clear = (clear_token is not None
                                  and clear_token == self._clear_te_token
                                  and self._clear_te_pending and clear_groups)
                if should_clear_te:
                    if self.clear_te is not None:
                        self.clear_te()
                        cleared_te = True
                    if explicit_clear:
                        self._clear_te_pending = False
            if (pending is not None and pending["single_step"] is not None
                    and pending["single_step"] == self._step_token):
                self._pending_step = False
            self._pending = None
            self._previous_final = flat.copy()
            self._last_q = None if q is None else q.copy()
            self._last_output = flat.copy()
            self._tick += 1
            row = {
                "tick": self._tick,
                "time_monotonic": t,
                "source": dict(self._last_source) if self._last_model is not None else _source_dict(self._sources),
                "a_vla": None if self._last_model is None else self._json_vector(self._last_model),
                "a_final": self._json_vector(flat),
                "q_actual": None if q is None else self._json_vector(q),
                "observation_received_monotonic": observation_received_monotonic,
                "observation_source_time": None,
                "observation_source_time_status": "unavailable",
                "transition_reason": pending["reason"] if pending is not None else self._last_reason,
                "rule_reason": pending["reason"] if pending is not None else self._last_reason,
                "clear_te": cleared_te,
                "clear_te_status": "completed" if cleared_te else "not_cleared",
                "dispatch_status": str(dispatch_status),
            }
            if pending is not None and pending.get("rule_detail") is not None:
                row["rule_detail"] = deepcopy(pending["rule_detail"])
            if pending is not None and pending.get("release_guard_events"):
                row["gripper_release_guard"] = deepcopy(pending["release_guard_events"])
            if self.record is not None:
                self.record(row)
            return row
    @staticmethod
    def _json_vector(value: np.ndarray) -> list[float | None]:
        return [float(x) if np.isfinite(x) else None for x in np.asarray(value).reshape(-1)]

    def status(self) -> dict[str, Any]:
        with self._lock:
            final = None
            if self._previous_final is not None:
                final = {name: self._json_vector(self._previous_final[slc]) for name, slc in GROUPS.items()}
            return {
                "enabled": self.enabled,
                "sources": _source_dict(self._sources),
                "effective_sources": _source_dict(self._last_source),
                "paused": self._paused,
                "pending_step": self._pending_step,
                "transitioning": {name: bool(value) for name, value in self._transition.items()},
                "last_final": final,
                "last_output": None if self._last_output is None else self._json_vector(self._last_output),
                "last_reason": self._last_reason,
                "tick": self._tick,
            }

    def close(self) -> None:
        # No background resources are created by the core.
        return None


def install_action_mux(wrapper: Any, *, enabled: bool = False, **kwargs: Any) -> Any:
    """Install an opt-in wrapper adapter; disabled mode is a strict no-op."""
    if not enabled:
        return wrapper
    mux = ActionMux(enabled=True, **kwargs)
    native_act = wrapper.act
    native_reset = getattr(wrapper, "reset", None)

    def act(observation):
        action = native_act(observation)
        values = action.detach().cpu().numpy() if hasattr(action, "detach") else action
        q_actual = None
        if isinstance(observation, Mapping):
            robot_name = getattr(wrapper, "robot_obs", {}).get("name")
            key = f"{robot_name}::proprio" if robot_name is not None else None
            if key is None:
                keys = [k for k in observation if isinstance(k, str) and k.endswith("::proprio")]
                key = keys[0] if len(keys) == 1 else None
            if key in observation:
                value = observation[key]
                if hasattr(value, "detach"):
                    value = value.detach().cpu().numpy()
                arr = np.asarray(value)
                if arr.shape == (1, RAW61_DIM):
                    arr = arr[0]
                q_actual = arr
        result = mux.step(values, q_actual=q_actual)
        if result is values:
            return action
        try:
            import torch
            if isinstance(action, torch.Tensor):
                return torch.as_tensor(result, dtype=action.dtype, device=action.device)
        except ImportError:
            pass
        return result

    wrapper.act = act
    if callable(native_reset):
        def reset(*args, **reset_kwargs):
            mux.reset()
            return native_reset(*args, **reset_kwargs)

        wrapper.reset = reset
    wrapper.action_mux = mux
    return wrapper
