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
                 clock=time.monotonic):
        if not np.isfinite([torso_deadband_rad, torso_reanchor_envelope_rad]).all():
            raise ValueError("torso rule limits must be finite")
        if torso_deadband_rad < 0 or torso_reanchor_envelope_rad < torso_deadband_rad:
            raise ValueError("invalid torso deadband/envelope")
        self.torso_deadband_rad = float(torso_deadband_rad)
        self.torso_reanchor_envelope_rad = float(torso_reanchor_envelope_rad)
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
