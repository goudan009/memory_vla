"""Opt-in, scene-free paired Action Mux guide (Issue #96).

Native decoded base commands are normalized BODY velocities; torso/arm
commands are absolute joint positions. Reference hand poses live in the
initial base frame. Both modes use the same measured state, hard first TE
wrist equalities, command/URDF/rate bounds, cumulative L1 modification
budgets and second-stage motion regularizer. Only the future mode sees the
raw decoded model chunk. No contact, object or simulator state is read.

The solver is a bounded local nonlinear program, not a global optimum or a
collision certificate. Timeout, infeasibility, non-finite values or failed
nonlinear verification all reject the entire proposed intervention. Only a
successfully dispatched action may consume a modification budget; the
server requires its matching client acknowledgement before the next tick.
Neither receipt alone asserts physical execution accuracy.
"""
from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.b1k2026.evaluation.recovery_controller import (
    ACT, ASSET, R1Kinematics, _residual, _skew,
)

DRIFT_MODE = 'drift_guard_equal_budget'
FUTURE_MODE = 'future_hand_kinematic_guide'
GUIDE_MODES = (DRIFT_MODE, FUTURE_MODE)
RAW_IDS = np.array([*range(53, 57), *range(3, 10), *range(28, 35)])
ACTION_IDS = np.r_[0:3, ACT]
GRIPPER_IDS = np.array([14, 22])
DT = 1.0 / 30.0
# The tracked preflight URDF is byte-identical to the verified native asset;
# R1Kinematics checks the SHA before loading either copy.
BUNDLED_URDF = Path(__file__).resolve().parents[3] / 'v2_1_preflight/robot_description/r1pro.urdf'
EXTRA_DEFAULTS = dict(joint_cumulative_limit_rad=math.radians(15),
                      base_cumulative_limit=0.5,
                      position_tolerance_m=0.0005,
                      orientation_tolerance_rad=math.radians(0.2),
                      solver_max_iterations=12,
                      solver_time_budget_ms=33.3,
                      drift_weight=1.0)


def validate_guide_thresholds(mode, thresholds=None):
    """Normalize guide-only settings. Legacy mux keys are handled by its own validator."""
    if mode not in GUIDE_MODES:
        raise ValueError('unknown equal-budget guide mode')
    if thresholds is None:
        thresholds = {}
    if not isinstance(thresholds, dict):
        raise ValueError('guide thresholds must be a mapping')
    defaults = dict(EXTRA_DEFAULTS)
    if mode == FUTURE_MODE:
        defaults['H_plan'] = 16
    elif 'H_plan' in thresholds:
        raise ValueError('H_plan is only legal for the future mode')
    if set(thresholds) - set(defaults):
        raise ValueError('unknown equal-budget guide threshold')
    for name in defaults:
        value = thresholds.get(name, defaults[name])
        if name in ('H_plan', 'solver_max_iterations'):
            high = 16 if name == 'H_plan' else 100
            if type(value) is not int or not 1 <= value <= high:
                raise ValueError(f'{name} must be an integer in [1, {high}]')
        elif type(value) not in (int, float) or not math.isfinite(float(value)) or value <= 0:
            raise ValueError(f'{name} must be positive and finite')
        defaults[name] = value
    # Do not accept a scientifically meaningless first-pose tolerance.
    if defaults['position_tolerance_m'] > 0.005 or defaults['orientation_tolerance_rad'] > math.radians(1):
        raise ValueError('first wrist tolerance exceeds 5 mm / 1 degree')
    return defaults


def _vector(value, width):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (width,) or not np.isfinite(a).all():
        raise ValueError(f'expected {width} finite coordinates')
    return a.copy()


def _inverse_right_jacobian(phi):
    """Derivative of SO(3) log under a right perturbation, away from pi."""
    theta = np.linalg.norm(phi)
    skew = _skew(phi)
    coefficient = (1 / 12 if theta < 1e-5 else
                   (1 - 0.5 * theta / math.tan(0.5 * theta)) / (theta * theta))
    return np.eye(3) + 0.5 * skew + coefficient * (skew @ skew)


class _Deadline(Exception):
    pass


class EqualBudgetGuide:
    def __init__(self, mode, thresholds=None, *, kinematics=None):
        thresholds = {} if thresholds is None else thresholds
        self.mode = mode
        if not isinstance(thresholds, dict):
            raise ValueError('guide thresholds must be a mapping')
        mux_fields = ('timeout_s', 'joint_step_limit', 'base_step_limit',
                      'gripper_step_limit', 'torso_deadband_rad', 'torso_reanchor_envelope_rad')
        self.config = validate_guide_thresholds(
            mode, {key: value for key, value in thresholds.items() if key not in mux_fields})
        self.joint_step_limit = float(thresholds.get('joint_step_limit', math.radians(2)))
        self.base_step_limit = float(thresholds.get('base_step_limit', 0.05))
        if not (0 < self.joint_step_limit <= math.radians(2)
                and 0 < self.base_step_limit <= 0.05):
            raise ValueError('guide step limits exceed paired contract')
        self.kinematics = (kinematics if kinematics is not None else
                           R1Kinematics(ASSET if ASSET.is_file() else BUNDLED_URDF))
        self._joint_rate = np.minimum(self.joint_step_limit, self.kinematics.velocity * DT)
        self._step_limit = np.r_[np.full(3, self.base_step_limit), self._joint_rate]
        self._lower = np.r_[np.full(3, -1.), self.kinematics.lower]
        self._upper = np.r_[np.ones(3), self.kinematics.upper]
        self._scale = np.tile([self.config['position_tolerance_m']] * 3 +
                              [self.config['orientation_tolerance_rad']] * 3, 2)
        # Import / load optimizer only when an experimental mode is enabled.
        from scipy.optimize import minimize
        self._minimize = minimize
        self.reset()

    def __deepcopy__(self, memo):
        # The parsed kinematic tree and solver are immutable; only committed
        # counters and the observed anchor are connection-local state.
        import copy
        other = type(self).__new__(type(self))
        memo[id(self)] = other
        for key, value in self.__dict__.items():
            setattr(other, key, value if key in ('kinematics', '_minimize') else copy.deepcopy(value, memo))
        return other

    def reset(self):
        self._joint_used = 0.0
        self._base_used = 0.0
        self._torso_anchor = None

    def observe_committed_state(self, raw61):
        """Freeze the first valid gated observation even if the solver falls back."""
        if self._torso_anchor is None and raw61 is not None:
            self._torso_anchor = _vector(raw61, 61)[RAW_IDS[:4]]

    def _state(self, raw61, previous_final):
        raw = _vector(raw61, 61)
        joints = raw[RAW_IDS]
        prev = (np.r_[np.zeros(3), joints] if previous_final is None else
                _vector(previous_final, 23)[ACTION_IDS])
        return joints, prev

    def _rollout(self, u, joints, *, jacobian=False):
        """Integrate normalized body twist with exact SE(2) exponential.

        Differentiate each pose with respect to the entire native control
        prefix using the verified geometric Jacobian and analytic SE(2)
        transition. Future joint targets are *absolute*, never accumulated.
        """
        kin = self.kinematics
        q = np.r_[np.zeros(3), joints]
        h = len(u)
        dbase = np.zeros((3, h * 21)) if jacobian else None
        scale = kin.base_cap * DT
        poses, derivatives = [], []
        for k, row in enumerate(u):
            d = row[:3] * scale
            theta = d[2]
            mid = q[2] + theta / 2
            c, s = math.cos(mid), math.sin(mid)
            rot = np.array([[c, -s], [s, c]])
            z = theta / 2
            sinc = (1 - z*z/6 if abs(z) < 1e-5 else math.sin(z) / z)
            dsinc = (-theta/12 if abs(z) < 1e-5 else
                     0.5 * (z*math.cos(z)-math.sin(z))/(z*z))
            delta = sinc * rot @ d[:2]
            if jacobian:
                cross = np.array([-delta[1], delta[0]])
                dbase[:2] += cross[:, None] * dbase[2].copy()[None, :]
                dbase[:2, k*21:k*21+2] += sinc * rot * scale[None, :2]
                dbase[:2, k*21+2] += (dsinc * rot @ d[:2] + 0.5 * cross) * scale[2]
                dbase[2, k*21+2] += scale[2]
            q = kin.integrate(q, np.r_[d, row[3:] - q[3:]])
            fk = kin.fk(q)
            poses.append(fk)
            if jacobian:
                J = fk[2]
                # R1Kinematics first two columns are BODY, not world
                # translations. Convert to coordinates of integrated x/y.
                cy, sy = math.cos(q[2]), math.sin(q[2])
                world = J[:, :3].copy()
                world[:, :2] = world[:, :2] @ np.array([[cy, sy], [-sy, cy]])
                derivative = world @ dbase
                derivative[:, k*21+3:(k+1)*21] += J[:, 3:]
                derivatives.append(derivative)
        return poses, derivatives

    def _pose_error(self, u, joints, references, *, jacobian=False):
        poses, spatial = self._rollout(u, joints, jacobian=jacobian)
        errors, gradients = [], []
        for k, (target, current) in enumerate(zip(references, poses)):
            err = _residual(target, current)
            errors.append(err / self._scale)
            if jacobian:
                J = -spatial[k]
                for offset in (3, 9):
                    J[offset:offset+3] = _inverse_right_jacobian(err[offset:offset+3]) @ J[offset:offset+3]
                gradients.append(J / self._scale[:, None])
        return np.asarray(errors), np.asarray(gradients) if jacobian else None

    @staticmethod
    def _norms(errors, gradients=None):
        vectors = np.asarray(errors).reshape(-1, 3)
        norms = np.linalg.norm(vectors, axis=1)
        if gradients is None:
            return norms, None
        g = gradients.reshape(len(norms), 3, -1)
        # At zero, zero is a valid subgradient of the norm.
        return norms, np.einsum('ij,ijk->ik', vectors / np.maximum(norms[:, None], 1e-12), g)

    def validate_candidate(self, model_action, raw61, previous_final, candidate):
        """Nonlinear first-tick, strict URDF / rate / budget recheck after casting.

        Returns (accepted, JSON-safe detail); no state mutation and no future
        inputs, so it may run again on the actual dispatch dtype.
        """
        try:
            model = _vector(model_action, 23)
            out = _vector(candidate, 23)
            joints, prev = self._state(raw61, previous_final)
            v = out[ACTION_IDS]
            mod = np.abs(v-model[ACTION_IDS])
            budget_joint = self._joint_used + float(mod[3:].sum())
            budget_base = self._base_used + float(mod[:3].sum())
            target = self._rollout(model[ACTION_IDS][None, :], joints)[0]
            current = self._rollout(v[None, :], joints)[0]
            r = _residual(target[0], current[0]).reshape(2, 6)
            pos = np.linalg.norm(r[:, :3], axis=1)
            rot = np.linalg.norm(r[:, 3:], axis=1)
            # Only a tiny numerical slack (not a user-tunable physical slack).
            # Casting may otherwise create a one-ULP overshoot at an exact bound.
            eps = 1e-10
            step_ok = bool(np.all(np.abs(v-prev) <= self._step_limit + eps)
                           and np.all(np.abs(v[3:]-joints) <= self._joint_rate + eps))
            limits_ok = bool(np.all(v >= self._lower) and np.all(v <= self._upper))
            budget_ok = (budget_joint <= self.config['joint_cumulative_limit_rad'] + eps
                         and budget_base <= self.config['base_cumulative_limit'] + eps)
            pose_ok = (np.max(pos) <= self.config['position_tolerance_m']
                       and np.max(rot) <= self.config['orientation_tolerance_rad'])
            gripper_ok = np.array_equal(out[GRIPPER_IDS], model[GRIPPER_IDS])
            ok = bool(step_ok and limits_ok and budget_ok and pose_ok and gripper_ok)
            detail = dict(first_position_residual_mm=(pos*1000).tolist(),
                          first_orientation_residual_deg=np.degrees(rot).tolist(),
                          first_position_residual_max_mm=float(np.max(pos)*1000),
                          first_orientation_residual_max_deg=float(np.degrees(np.max(rot))),
                          torso_correction_deg=np.degrees(out[3:7]-model[3:7]).tolist(),
                          base_correction=(out[:3]-model[:3]).tolist(),
                          joint_cumulative_rad=float(budget_joint), base_cumulative=float(budget_base),
                          budget_limit_reached=bool(budget_joint >= self.config['joint_cumulative_limit_rad']-eps
                                or budget_base >= self.config['base_cumulative_limit']-eps),
                          bounds_ok=limits_ok, slew_ok=step_ok, budget_ok=bool(budget_ok),
                          first_pose_ok=bool(pose_ok), gripper_ok=bool(gripper_ok))
            return ok, detail
        except (TypeError, ValueError, ArithmeticError, IndexError):
            return False, dict(reason='invalid_candidate_or_state')

    def commit(self, model_action, applied_action):
        """Consume only the final successfully dispatched intervention, never a proposal."""
        nominal = _vector(model_action, 23)
        applied = _vector(applied_action, 23)
        change = np.abs(applied[ACTION_IDS]-nominal[ACTION_IDS])
        joint_used = self._joint_used + float(change[3:].sum())
        base_used = self._base_used + float(change[:3].sum())
        if (joint_used > self.config['joint_cumulative_limit_rad'] + 1e-10
                or base_used > self.config['base_cumulative_limit'] + 1e-10):
            raise ValueError('dispatched intervention exceeds cumulative budget')
        self._joint_used, self._base_used = joint_used, base_used

    def propose(self, model_action, raw61, previous_final, chunk=None):
        """Return a verified first action, or None for an unchanged MODEL fallback."""
        start = perf_counter()
        deadline = start + self.config['solver_time_budget_ms'] / 1000
        detail = dict(mode=self.mode, horizon=1, solved=False, applied=False,
                      future_chunk_read=False,
                      budget_limit_reached=False, reason='not_solved')

        def check_time():
            if perf_counter() > deadline:
                raise _Deadline()

        def finish(candidate, reason):
            detail.update(reason=reason, solve_ms=(perf_counter()-start)*1000)
            return candidate, detail

        try:
            model = _vector(model_action, 23)
            joints, prev = self._state(raw61, previous_final)
            if self._torso_anchor is None:
                self._torso_anchor = joints[:4].copy()
            target = self._rollout(model[ACTION_IDS][None, :], joints)[0][0]
            if self.mode == FUTURE_MODE:
                # This is the *only* branch which reads or converts chunk.
                raw = np.asarray(chunk, dtype=np.float64)
                if raw.shape != (16, 23) or not np.isfinite(raw).all():
                    return finish(None, 'missing_or_invalid_native_chunk')
                h = self.config['H_plan']
                detail.update(horizon=h, future_chunk_read=True)
                raw_u = raw[:h, ACTION_IDS].copy()
                references, _ = self._rollout(raw_u, joints)
                references[0] = target
                nominal = raw_u
                nominal[0] = model[ACTION_IDS]
            else:
                h = 1
                nominal = model[ACTION_IDS][None, :].copy()
                references = [target]
            check_time()
            n = 21*h
            lo = np.tile(self._lower, (h, 1))
            hi = np.tile(self._upper, (h, 1))
            lo[0] = np.maximum(lo[0], prev-self._step_limit)
            hi[0] = np.minimum(hi[0], prev+self._step_limit)
            lo[0, 3:] = np.maximum(lo[0, 3:], joints-self._joint_rate)
            hi[0, 3:] = np.minimum(hi[0, 3:], joints+self._joint_rate)
            if np.any(lo > hi):
                return finish(None, 'incompatible_first_step_bounds')
            base_remaining = self.config['base_cumulative_limit'] - self._base_used
            joint_remaining = self.config['joint_cumulative_limit_rad'] - self._joint_used
            if min(base_remaining, joint_remaining) <= 0:
                detail['budget_limit_reached'] = True
                return finish(None, 'cumulative_budget_exhausted')
            seed = np.clip(nominal, lo, hi)
            for k in range(1, h):
                seed[k] = np.clip(seed[k], np.maximum(lo[k], seed[k-1]-self._step_limit),
                                 np.minimum(hi[k], seed[k-1]+self._step_limit))
            # Static all-zero motion is a global zero-cost certificate. It is
            # common in CPU sanity tests and avoids unnecessary optimizer work.
            if (np.all(nominal[:, :3] == 0) and np.all(nominal[:, 3:] == joints)
                    and np.array_equal(self._torso_anchor, joints[:4])
                    and self._norms(self._pose_error(nominal, joints, references)[0])[0].max() <= 1e-8):
                ok, physical = self.validate_candidate(model, raw61, previous_final, model)
                detail.update(physical)
                if ok:
                    check_time()
                    detail.update(solved=True, primary_max_normalized=0., secondary_cost=0.)
                    return finish(model.copy(), 'zero_motion_optimum')

            # Matrix for future native-command slew. First-step restrictions
            # are already in lo/hi, and actual measured joints are respected.
            D = np.zeros((21*(h-1), n))
            for k in range(h-1):
                D[k*21:(k+1)*21, k*21:(k+1)*21] = -np.eye(21)
                D[k*21:(k+1)*21, (k+1)*21:(k+2)*21] = np.eye(21)
            limits = np.tile(self._step_limit, h-1)
            remaining = np.array([base_remaining, joint_remaining])
            cache = dict(x=None, errors=None, jac=None)

            def evaluate(x):
                check_time()
                flat = x[:n]
                if cache['x'] is None or not np.array_equal(flat, cache['x']):
                    e, J = self._pose_error(flat.reshape(h, 21), joints, references, jacobian=True)
                    cache.update(x=flat.copy(), errors=e, jac=J)
                return cache['errors'], cache['jac']

            def expand(J, with_t):
                return np.c_[J, np.zeros(J.shape[0])] if with_t else J

            def constraint_list(with_t, primary_bound=None):
                constraints = [dict(type='eq', fun=lambda x: evaluate(x)[0][0],
                                    jac=lambda x: expand(evaluate(x)[1][0], with_t))]
                if h > 1:
                    constraints.append(dict(type='ineq',
                        fun=lambda x: np.r_[limits-D@x[:n], limits+D@x[:n]],
                        jac=lambda x: expand(np.r_[-D, D], with_t)))

                def budget(x):
                    check_time()
                    d = np.abs(x[:n].reshape(h, 21)-nominal)
                    return (remaining-np.array([d[:, :3].sum(), d[:, 3:].sum()])) / remaining

                def budget_jac(x):
                    z = -np.sign(x[:n].reshape(h, 21)-nominal)
                    j = np.zeros((2, h, 21))
                    j[0, :, :3] = z[:, :3]/remaining[0]
                    j[1, :, 3:] = z[:, 3:]/remaining[1]
                    return expand(j.reshape(2, n), with_t)

                constraints.append(dict(type='ineq', fun=budget, jac=budget_jac))
                if h > 1:
                    def future(x):
                        e, J = evaluate(x)
                        return self._norms(e[1:], J[1:])
                    if with_t:
                        constraints.append(dict(type='ineq', fun=lambda x: x[-1]-future(x)[0],
                            jac=lambda x: np.c_[-future(x)[1], np.ones(len(future(x)[0]))]))
                    elif primary_bound <= 1.000001e-6:
                        # A zero-primary solution is an exact future pose fit;
                        # use smooth equalities rather than a norm ball at zero.
                        constraints.append(dict(type='eq', fun=lambda x: evaluate(x)[0][1:].ravel(),
                            jac=lambda x: evaluate(x)[1][1:].reshape(-1, n)))
                    else:
                        constraints.append(dict(type='ineq', fun=lambda x: primary_bound-future(x)[0],
                                                jac=lambda x: -future(x)[1]))
                return constraints

            def secondary(x, gradient=False):
                check_time()
                u = x.reshape(h, 21)
                speed = np.diff(np.vstack((joints, u[:, 3:])), axis=0) / (self.kinematics.velocity*DT)
                drift = (u[:, 3:7]-self._torso_anchor) / self.config['joint_cumulative_limit_rad']
                # Normalized joint speeds plus body velocity cost, with the
                # same sign-free measured-torso hold penalty in both modes.
                cost = (np.sum(u[:, :3]**2)+np.sum(speed**2))/(21*h) + self.config['drift_weight']*np.mean(drift**2)
                if not gradient:
                    return float(cost)
                g = np.zeros_like(u)
                g[:, :3] = 2*u[:, :3]/(21*h)
                z = 2*speed/(self.kinematics.velocity*DT)/(21*h)
                g[:, 3:] = z
                g[:-1, 3:] -= z[1:]
                g[:, 3:7] += 2*self.config['drift_weight']*drift/(4*h*self.config['joint_cumulative_limit_rad'])
                return g.ravel()

            bounds = list(zip(lo.ravel(), hi.ravel()))
            options = dict(maxiter=self.config['solver_max_iterations'], ftol=1e-9)
            x = seed.ravel()
            primary = 0.0
            if h > 1:
                errors, _ = evaluate(x)
                initial_t = float(self._norms(errors[1:])[0].max())
                first = self._minimize(lambda z: float(z[-1]), np.r_[x, initial_t],
                        jac=lambda z: np.r_[np.zeros(n), 1.], bounds=bounds+[(0., None)],
                        constraints=constraint_list(True), method='SLSQP', options=options,
                        callback=lambda _: check_time())
                check_time()
                if not first.success or not np.isfinite(first.x).all():
                    return finish(None, 'primary_minimax_not_converged')
                x = first.x[:n]
                actual_primary = float(self._norms(evaluate(x)[0][1:])[0].max())
                if actual_primary > float(first.x[-1])+1e-6:
                    return finish(None, 'primary_minimax_verification_failed')
                primary = max(actual_primary, float(first.x[-1]))
                detail['primary_max_normalized'] = primary
            # Stage 2 does not trade a worse future fit for smoother motion.
            second = self._minimize(secondary, x, jac=lambda z: secondary(z, True),
                    bounds=bounds, constraints=constraint_list(False, primary+1e-6),
                    method='SLSQP', options=options, callback=lambda _: check_time())
            check_time()
            if not second.success or not np.isfinite(second.x).all():
                return finish(None, 'secondary_motion_not_converged')
            result = second.x.reshape(h, 21)
            actual_errors = self._pose_error(result, joints, references)[0]
            future_max = float(self._norms(actual_errors[1:])[0].max()) if h > 1 else 0.
            modification = np.abs(result-nominal)
            if (np.any(result < lo-1e-10) or np.any(result > hi+1e-10)
                    or np.any(np.abs(np.diff(result, axis=0)) > self._step_limit+1e-10)
                    or modification[:, :3].sum() > base_remaining+1e-10
                    or modification[:, 3:].sum() > joint_remaining+1e-10
                    or future_max > primary+1e-6):
                return finish(None, 'planned_sequence_verification_failed')
            candidate = model.copy()
            candidate[ACTION_IDS] = result[0]
            ok, physical = self.validate_candidate(model, raw61, previous_final, candidate)
            detail.update(physical)
            detail.update(primary_max_normalized=primary, future_max_normalized=future_max,
                          secondary_cost=float(second.fun))
            check_time()
            if not ok:
                return finish(None, 'first_step_nonlinear_verification_failed')
            detail['solved'] = True
            detail['applied'] = bool(np.any(candidate != model))
            return finish(candidate, 'verified')
        except _Deadline:
            return finish(None, 'solver_time_budget_exceeded')
        except Exception:
            # A broken solver / invalid kinematics must never replace MODEL
            # with a partially optimized command.
            return finish(None, 'kinematics_or_solver_error')
