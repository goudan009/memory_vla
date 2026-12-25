"""Scene-free reference rules for the opt-in Action Mux.

The rules only consume the native action, raw61 proprioception and the last
authoritatively dispatched action.  They never inspect simulator state, object
identity, contact truth or vision metadata.  The ActionMux owns slew limiting,
fallback and the final safety clamp.
"""
from __future__ import annotations

import math
import time

import numpy as np


ACTION_DIM = 23
RAW61_DIM = 61
TORSO = slice(3, 7)
BASE = slice(0, 3)
TORSO_RAW = slice(53, 57)
BASE_RAW = slice(0, 3)
ARM_GROUPS = {
    "left_arm": (slice(7, 14), slice(3, 10), slice(14, 15), slice(24, 26)),
    "right_arm": (slice(15, 22), slice(28, 35), slice(22, 23), slice(49, 51)),
}


def _vector(value, width, name):
    array = np.asarray(value)
    if array.shape != (width,) or not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must have shape ({width},)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array.astype(np.float64, copy=True)


class ActionMuxRules:
    """Optional CODE rules with conservative, explicit evidence handling.

    ``target`` returns a group-sized NumPy vector only when this rule has a
    justified CODE target.  ``None`` leaves the group to the ActionMux's
    normal MODEL/fallback path.
    """

    def __init__(self, *, torso_deadband_rad=math.radians(0.5),
                 torso_reanchor_envelope_rad=math.radians(2.0),
                 arm_monitor_enabled=False,
                 arm_err_threshold_deg=3.0,
                 arm_release_deg=1.5,
                 arm_sustain_ticks=15,
                 arm_max_unload_ticks=25,
                 arm_cooldown_ticks=30,
                 arm_max_offset_deg=10.0,
                 monitor_only=False,
                 arm_skip_if_gripper_closed=True,
                 arm_gripper_closed_threshold_m=0.01,
                 clock=time.monotonic):
        if not np.isfinite([torso_deadband_rad, torso_reanchor_envelope_rad]).all():
            raise ValueError("torso rule limits must be finite")
        if torso_deadband_rad < 0 or torso_reanchor_envelope_rad < torso_deadband_rad:
            raise ValueError("invalid torso deadband/envelope")
        self.torso_deadband_rad = float(torso_deadband_rad)
        self.torso_reanchor_envelope_rad = float(torso_reanchor_envelope_rad)
        if type(arm_monitor_enabled) is not bool or type(monitor_only) is not bool:
            raise ValueError("arm_monitor_enabled and monitor_only must be bool")
        if type(arm_skip_if_gripper_closed) is not bool:
            raise ValueError("arm_skip_if_gripper_closed must be bool")
        numeric = (arm_err_threshold_deg, arm_release_deg, arm_max_offset_deg,
                   arm_gripper_closed_threshold_m)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) for value in numeric):
            raise ValueError("arm thresholds must be finite numbers")
        if not 0 < float(arm_err_threshold_deg) <= 45:
            raise ValueError("arm_err_threshold_deg must be in (0, 45]")
        if not 0 <= float(arm_release_deg) < float(arm_err_threshold_deg):
            raise ValueError("arm_release_deg must be non-negative and below arm_err_threshold_deg")
        if not 0 < float(arm_max_offset_deg) <= 30:
            raise ValueError("arm_max_offset_deg must be in (0, 30]")
        if not 0 <= float(arm_gripper_closed_threshold_m) <= 0.05:
            raise ValueError("arm_gripper_closed_threshold_m must be in [0, 0.05]")
        for value, name, maximum in ((arm_sustain_ticks, "arm_sustain_ticks", 10000),
                                     (arm_max_unload_ticks, "arm_max_unload_ticks", 1000),
                                     (arm_cooldown_ticks, "arm_cooldown_ticks", 10000)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [1, {maximum}]")
        if float(arm_release_deg) >= float(arm_err_threshold_deg):
            raise ValueError("arm_release_deg must be below arm_err_threshold_deg")
        self.arm_monitor_enabled = arm_monitor_enabled
        self.arm_err_threshold_deg = float(arm_err_threshold_deg)
        self.arm_release_deg = float(arm_release_deg)
        self.arm_sustain_ticks = arm_sustain_ticks
        self.arm_max_unload_ticks = arm_max_unload_ticks
        self.arm_cooldown_ticks = arm_cooldown_ticks
        self.arm_max_offset_deg = float(arm_max_offset_deg)
        self.monitor_only = monitor_only
        self.arm_skip_if_gripper_closed = arm_skip_if_gripper_closed
        self.arm_gripper_closed_threshold_m = float(arm_gripper_closed_threshold_m)
        self.clock = clock
        self.reset()

    def reset(self):
        self._torso_anchor = None
        self._torso_last_intent = None
        self._torso_accumulated = np.zeros(4, dtype=np.float64)
        self._torso_direction = np.zeros(4, dtype=np.int8)
        self._torso_direction_count = np.zeros(4, dtype=np.int32)
        self._reanchor_pending = False
        self._base_history = []
        self._unloading = False
        self._holding_evidence = None
        self._unload_target = None
        self._arm_states = {
            group: dict(state="IDLE", stall_counter=0, unload_ticks=0,
                        cooldown_ticks=0, anchor=None, gripper_risk=False)
            for group in ARM_GROUPS
        }
        self._arm_last_valid_time = None
        self._last_rule_detail = self._empty_arm_detail("arm_monitor_disabled")
        self.last_reason = "reset"
        self.last_tick = None

    def reanchor(self):
        """Re-anchor the torso on the next tick with valid measured joints."""
        self._reanchor_pending = True
        self.last_reason = "torso_reanchor_pending"

    def set_unloading(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("unloading must be bool")
        self._unloading = enabled
        if not enabled:
            self._unload_target = None
        self.last_reason = "unloading_enabled" if enabled else "unloading_disabled"

    def set_holding_evidence(self, holding):
        """Set an observed or explicitly declared holding state.

        ``None`` means evidence is unavailable and therefore cannot authorize
        an unloading motion.
        """
        if holding is not None and type(holding) is not bool:
            raise ValueError("holding evidence must be bool or None")
        self._holding_evidence = holding
        self.last_reason = "holding_evidence_updated"

    def set_unload_target(self, values):
        """Set an explicit native base target supplied by an external rule/UI.

        No direction or retreat vector is synthesized here.  A missing target
        keeps the base in the ActionMux fallback path.
        """
        self._unload_target = None if values is None else _vector(values, 3, "unload target")
        self.last_reason = "unload_target_updated"

    def _empty_arm_detail(self, reason):
        return dict(max_arm_err_deg=None, err_group=None, stall_counter=0,
                    unload_state={group: "IDLE" for group in ARM_GROUPS},
                    unload_ticks={group: 0 for group in ARM_GROUPS},
                    cooldown_ticks={group: 0 for group in ARM_GROUPS},
                    arms={group: dict(max_arm_err_deg=None, stall_counter=0,
                                      unload_state="IDLE", unload_ticks=0,
                                      cooldown_ticks=0, evidence=reason,
                                      gripper_possible_hold=None)
                          for group in ARM_GROUPS},
                    monitor_only=self.monitor_only,
                    state_source=None)

    def rule_detail(self):
        """Return a JSON-safe copy of the last per-step arm diagnostic."""
        import copy
        return copy.deepcopy(self._last_rule_detail)

    def evaluate_arms(self, a_vla, q_actual, previous_final, *, now=None):
        """Evaluate arm tracking using only aligned native commands/feedback.

        The caller runs this on a private rules snapshot and installs that
        snapshot only after successful dispatch.  Returned targets are absolute
        measured-joint targets; ActionMux applies the existing <=2 deg/tick
        limiter relative to the last committed final.
        """
        import copy
        detail = self._empty_arm_detail("monitor_disabled")
        if not self.arm_monitor_enabled:
            self._last_rule_detail = detail
            return {"targets": {}, "sources": {}, "detail": detail}
        action = np.asarray(a_vla)
        measured = None if q_actual is None else np.asarray(q_actual)
        previous = None if previous_final is None else np.asarray(previous_final)
        timestamp = self.clock() if now is None else now
        valid_time = (not isinstance(timestamp, bool)
                      and isinstance(timestamp, (int, float))
                      and math.isfinite(float(timestamp))
                      and (self._arm_last_valid_time is None
                           or float(timestamp) > self._arm_last_valid_time))
        valid = (action.shape == (23,) and np.issubdtype(action.dtype, np.number)
                 and np.isfinite(action).all() and measured is not None
                 and measured.shape == (61,) and np.issubdtype(measured.dtype, np.number)
                 and np.isfinite(measured).all() and previous is not None
                 and previous.shape == (23,) and np.issubdtype(previous.dtype, np.number)
                 and np.isfinite(previous).all() and valid_time)
        if not valid:
            reason = "invalid_or_unaligned_observation"
            if not valid_time:
                reason = "nonmonotonic_or_invalid_time"
            detail = self._empty_arm_detail(reason)
            self._last_rule_detail = detail
            return {"targets": {}, "sources": {}, "detail": detail}

        timestamp = float(timestamp)
        self._arm_last_valid_time = timestamp
        targets = {}
        source_updates = {}
        rows = {}
        errors = []
        release_rad = math.radians(self.arm_release_deg)
        threshold_rad = math.radians(self.arm_err_threshold_deg)
        max_offset_rad = math.radians(self.arm_max_offset_deg)
        for group, (action_slice, q_slice, _gripper_action, gripper_q) in ARM_GROUPS.items():
            state = self._arm_states[group]
            actual = measured[q_slice].astype(np.float64, copy=True)
            previous_arm = previous[action_slice].astype(np.float64, copy=True)
            err_rad = float(np.max(np.abs(previous_arm - actual)))
            err_deg = math.degrees(err_rad)
            gripper = measured[gripper_q].astype(np.float64, copy=True)
            gripper_closed = bool(np.max(gripper) <= self.arm_gripper_closed_threshold_m)
            state["gripper_risk"] = gripper_closed
            errors.append((err_deg, group))

            prior_state = state["state"]
            if prior_state == "IDLE":
                state["stall_counter"] = state["stall_counter"] + 1 if err_rad >= threshold_rad else 0
                if state["stall_counter"] >= self.arm_sustain_ticks:
                    if gripper_closed and self.arm_skip_if_gripper_closed:
                        # Closed opening is only a possible-hold warning. It
                        # conservatively blocks this unload attempt; it does
                        # not claim that an object is actually held.
                        state["state"] = "COOLDOWN"
                        state["cooldown_ticks"] = self.arm_cooldown_ticks
                        state["stall_counter"] = 0
                        state["anchor"] = None
                    else:
                        state["state"] = "UNLOADING"
                        state["unload_ticks"] = 0
                        state["anchor"] = previous_arm.copy()
            elif prior_state == "COOLDOWN":
                state["cooldown_ticks"] = max(0, int(state["cooldown_ticks"]) - 1)
                if state["cooldown_ticks"] == 0:
                    state["state"] = "IDLE"
                    state["stall_counter"] = 0
                    state["anchor"] = None
            elif prior_state == "UNLOADING":
                if err_rad < release_rad:
                    state["state"] = "COOLDOWN"
                    state["cooldown_ticks"] = self.arm_cooldown_ticks
                    state["stall_counter"] = 0
                elif state["unload_ticks"] >= self.arm_max_unload_ticks:
                    state["state"] = "COOLDOWN"
                    state["cooldown_ticks"] = self.arm_cooldown_ticks
                    state["stall_counter"] = 0
                elif gripper_closed and self.arm_skip_if_gripper_closed:
                    state["state"] = "COOLDOWN"
                    state["cooldown_ticks"] = self.arm_cooldown_ticks
                    state["stall_counter"] = 0

            if state["state"] == "UNLOADING":
                state["unload_ticks"] += 1
                if not self.monitor_only:
                    anchor = state["anchor"]
                    if anchor is not None:
                        target = np.clip(actual, anchor - max_offset_rad,
                                         anchor + max_offset_rad)
                        targets[group] = target
                        source_updates[group] = "CODE"
            if (prior_state == "UNLOADING" and state["state"] != "UNLOADING"
                    and not self.monitor_only):
                source_updates[group] = "MODEL"

            evidence = "observed"
            if state["gripper_risk"]:
                evidence = "possible_hold_or_closed_gripper"
            rows[group] = dict(max_arm_err_deg=err_deg,
                               stall_counter=int(state["stall_counter"]),
                               unload_state=state["state"],
                               unload_ticks=int(state["unload_ticks"]),
                               cooldown_ticks=int(state["cooldown_ticks"]),
                               evidence=evidence,
                               gripper_possible_hold=bool(state["gripper_risk"]))

        max_error, max_group = max(errors, key=lambda item: item[0])
        detail = dict(max_arm_err_deg=float(max_error), err_group=max_group,
                      stall_counter=int(self._arm_states[max_group]["stall_counter"]),
                      unload_state={group: state["state"] for group, state in self._arm_states.items()},
                      unload_ticks={group: int(state["unload_ticks"]) for group, state in self._arm_states.items()},
                      cooldown_ticks={group: int(state["cooldown_ticks"]) for group, state in self._arm_states.items()},
                      arms=rows, monitor_only=self.monitor_only,
                      state_source="observed_q_actual_vs_previous_final")
        self._last_rule_detail = detail
        return {"targets": targets, "sources": source_updates, "detail": copy.deepcopy(detail)}

    @staticmethod
    def _raw61(q_actual):
        if q_actual is None:
            return None
        return _vector(q_actual, RAW61_DIM, "q_actual")

    def _torso_target(self, candidate, q_actual):
        measured = self._raw61(q_actual)
        if measured is None:
            self.last_reason = "torso_missing_measured_joints"
            return None
        torso = measured[TORSO_RAW]
        if self._torso_anchor is None or self._reanchor_pending:
            self._torso_anchor = torso.copy()
            self._torso_last_intent = candidate.copy()
            self._torso_accumulated.fill(0.0)
            self._torso_direction.fill(0)
            self._torso_direction_count.fill(0)
            self._reanchor_pending = False
            # A large first mismatch is an explicit out-of-envelope intent;
            # preserve it. A normal first mismatch starts a measured-pose hold
            # until subsequent model intent justifies release.
            first_offset = candidate - self._torso_anchor
            if np.max(np.abs(first_offset)) > self.torso_reanchor_envelope_rad:
                self.last_reason = "torso_out_of_envelope_intent_allowed"
                return candidate.copy()
            self.last_reason = "torso_first_observation_hold"
            return self._torso_anchor.copy()

        if self._torso_last_intent is not None:
            delta = candidate - self._torso_last_intent
            for index, change in enumerate(delta):
                if abs(change) <= 1e-12:
                    continue
                direction = 1 if change > 0 else -1
                if self._torso_direction[index] == direction:
                    self._torso_accumulated[index] += abs(change)
                    self._torso_direction_count[index] += 1
                else:
                    # A reversal starts a new run.  Alternating fast jitter
                    # therefore never accumulates into a slow-motion release.
                    self._torso_direction[index] = direction
                    self._torso_direction_count[index] = 1
                    self._torso_accumulated[index] = abs(change)
        self._torso_last_intent = candidate.copy()
        offset = candidate - self._torso_anchor
        accumulated_slow_intent = bool(np.any(
            (self._torso_accumulated > self.torso_deadband_rad)
            & (self._torso_direction_count >= 3)
        ))
        outside_envelope = bool(np.max(np.abs(offset)) > self.torso_reanchor_envelope_rad)
        if not accumulated_slow_intent and not outside_envelope:
            self.last_reason = "torso_deadband_hold"
            return self._torso_anchor.copy()
        if outside_envelope:
            self.last_reason = "torso_out_of_envelope_intent_allowed"
        elif accumulated_slow_intent:
            self.last_reason = "torso_accumulated_slow_intent_allowed"
        else:
            self.last_reason = "torso_intent_allowed"
        return candidate.copy()

    def _base_unload_target(self, candidate, previous_final, q_actual):
        if not self._unloading:
            self.last_reason = "unloading_disabled"
            return None
        # A repeated nonzero velocity continues movement. The mux slews toward
        # this stop target without assuming a retreat direction or stationary pose.
        stop = np.zeros(3, dtype=np.float64)
        if self._holding_evidence is True:
            self.last_reason = "holding_requests_base_stop"
            return stop
        measured = self._raw61(q_actual)
        if measured is None:
            self.last_reason = "unload_missing_tracking_evidence"
            return stop
        self._base_history.append(measured[BASE_RAW].copy())
        del self._base_history[:-4]
        if len(self._base_history) < 2:
            self.last_reason = "unload_tracking_history_not_ready"
            return stop
        if self._holding_evidence is not False or self._unload_target is None:
            self.last_reason = "unload_missing_holding_or_direction_evidence"
            return stop
        self.last_reason = "explicit_unload_target_allowed"
        return self._unload_target.copy()

    def target(self, group, a_vla, q_actual, previous_final, *, now=None):
        if group not in ("base", "torso"):
            self.last_reason = "rule_not_applicable"
            return None
        action = _vector(a_vla, ACTION_DIM, "a_vla")
        self.last_tick = self.clock() if now is None else now
        if group == "torso":
            return self._torso_target(action[TORSO], q_actual)
        return self._base_unload_target(action[BASE], previous_final, q_actual)
