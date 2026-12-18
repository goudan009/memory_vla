"""Opt-in, single-step R1Pro tracking feedback for the Task40 simulator.

The TE websocket exposes one decoded absolute action per tick. This pilot
uses K=1, local pose least squares and a bounded disturbance estimate. It
does not have the future action prefix or solve the paper's full K=8 QP.
Only proprioception, odometry and model output enter the controller. There
is no obstacle, force, grasp or task-state feedback and no collision guarantee.
"""
import hashlib
import math
from pathlib import Path
from time import perf_counter_ns
import xml.etree.ElementTree as ET

import numpy as np

ASSET = Path("/nvme3/datasets/b1k2026-assets/data/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf")
URDF_SHA = "b0d76760cbedfbcbe1ddc280380dd5f497bbca380313bc096d7239a2c50dae61"
NAMES = tuple([f"torso_joint{i}" for i in range(1, 5)] +
              [f"{s}_arm_joint{i}" for s in ("left", "right") for i in range(1, 8)])
ACT = np.array([*range(3, 14), *range(15, 22)])
SCALE = np.tile([.01, .01, .01, .08, .08, .08], 2)
IDENTITY = np.eye(3)


def _array(x, n):
    if hasattr(x, "detach"):
        x = x.detach().cpu().tolist()
    x = np.asarray(x, dtype=float)
    if x.shape != (n,) or not np.isfinite(x).all():
        raise ValueError(f"expected {n} finite control/state coordinates")
    return x


def _skew(a):
    x, y, z = a
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _rotation(axis, theta):
    a = _skew(axis)
    return IDENTITY + math.sin(theta)*a + (1 - math.cos(theta))*(a @ a)


def _log(r):
    v = .5*np.array([r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1]])
    sn = float(np.linalg.norm(v))
    angle = math.atan2(sn, .5*(r.trace()-1))
    if angle >= math.pi - .02:
        raise ValueError("TCP orientation outside the local rotation chart")
    return v*(angle/sn if sn > 1e-9 else 1.)


def _residual(target, actual):
    p, r = target[:2]
    x, a = actual[:2]
    # Left-trivialized error in the same world coordinates as the spatial J.
    return np.concatenate((p[0]-x[0], _log(r[0] @ a[0].T),
                            p[1]-x[1], _log(r[1] @ a[1].T)))


def _vector(node, key, default="0 0 0"):
    return _array((default if node is None else node.get(key, default)).split(), 3)


class R1Kinematics:
    """q = world x, y, yaw, torso4, left7, right7. Controls are body twist + dq."""
    base_cap = np.array([.75, .75, 1.])  # physical m/s, m/s, rad/s per normalized command

    def __init__(self, urdf=ASSET):
        raw = Path(urdf).read_bytes()
        if hashlib.sha256(raw).hexdigest() != URDF_SHA:
            raise ValueError("unverified R1Pro URDF")
        self._load(ET.fromstring(raw))

    def _load(self, root):
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        limits = np.full((18, 3), np.nan)
        self.chains = []
        for side, offset in (("left", 4), ("right", 11)):
            link = side + "_gripper_link"
            chain = []
            while link != "base_link":
                j = by_child[link]
                link = j.find("parent").get("link")
                xyz = _vector(j.find("origin"), "xyz")
                rpy = _vector(j.find("origin"), "rpy")
                r = _rotation(IDENTITY[2], rpy[2]) @ _rotation(IDENTITY[1], rpy[1]) @ _rotation(IDENTITY[0], rpy[0])
                if j.get("type") == "fixed":
                    chain.append((xyz, r, None, None, None))
                    continue
                idx = NAMES.index(j.get("name"))
                axis = _vector(j.find("axis"), "xyz", "1 0 0")
                if j.get("type") != "revolute" or np.linalg.norm(axis) < 1e-10:
                    raise ValueError("unexpected R1Pro revolute axis")
                axis /= np.linalg.norm(axis)
                limits[idx] = [float(j.find("limit").get(k)) for k in ("lower", "upper", "velocity")]
                a = _skew(axis)
                chain.append((xyz, r, idx+3, axis, (a, a@a)))
            chain.reverse()
            if [c[2] for c in chain if c[2] is not None] != [*range(3, 7), *range(offset+3, offset+10)]:
                raise ValueError("wrong R1Pro chain order")
            self.chains.append(chain)
        self.lower, self.upper, self.velocity = limits.T
        if not np.isfinite(limits).all() or np.any(self.lower >= self.upper) or np.any(self.velocity <= 0):
            raise ValueError("invalid URDF joint limits")

    @staticmethod
    def integrate(q, d):
        """Exact SE(2) exponential, d = dt * [body vx,vy,wz, joint velocity]."""
        q, d = _array(q, 21), _array(d, 21)
        z = q + d
        theta = q[2]+.5*d[2]
        c, s = math.cos(theta), math.sin(theta)
        k = math.sin(.5*d[2])/(.5*d[2]) if abs(d[2]) > 1e-9 else 1.
        z[:2] = q[:2]+k*np.array([c*d[0]-s*d[1], s*d[0]+c*d[1]])
        return z

    def fk(self, q):
        """Two positions, rotations and 12x21 world-frame geometric Jacobian."""
        q = _array(q, 21)
        base = np.array([q[0], q[1], 0.])
        rb = _rotation(IDENTITY[2], q[2])
        points, rotations = [], []
        jac = np.zeros((12, 21))
        for side, chain in enumerate(self.chains):
            p, r = base, rb
            j = jac[side*6:(side+1)*6]
            for xyz, origin, idx, axis, terms in chain:
                p = p + r@xyz
                r = r@origin
                if idx is not None:
                    j[:3, idx], j[3:, idx] = p, r@axis
                    a, aa = terms
                    r = r @ (IDENTITY + math.sin(q[idx])*a + (1-math.cos(q[idx]))*aa)
            p = p - .06*r[:, 2]
            j[:3, :2] = rb[:, :2]
            j[:3, 2], j[3:, 2] = base, IDENTITY[2]
            j[:3, 2:] = np.cross(j[3:, 2:].T, (p[:, None]-j[:3, 2:]).T).T
            points.append(p)
            rotations.append(r)
        return np.array(points), np.array(rotations), jac


def box_step(A, b, lo, hi):
    """Bounded local correction in rated step units. Includes zero in box.

    Minimize ||A*x-b||² + 0.1||x||². Fixed-work projected iteration,
    followed by nonlinear validation in the caller. No optimality claim.
    """
    if np.any(lo > 0) or np.any(hi < 0):
        raise ValueError("correction box excludes legal nominal action")
    H = A.T @ A + .1*np.eye(A.shape[1])
    g = A.T @ b
    eta = 1./np.max(np.sum(np.abs(H), axis=1))
    x = y = np.zeros_like(g)
    best, best_value = x, 0.
    for k in range(32):
        z = np.clip(y - eta*(H@y-g), lo, hi)
        value = z @ (H@z - 2*g)
        if value < best_value:
            best, best_value = z, value
        y = z + (k/(k+3.))*(z-x)
        x = z
    return best


class RecoveryController:
    """Per-environment, per-episode controller. Keep a separate instance for each."""
    def __init__(self, model, *, enabled=False, dt=1/30):
        if type(enabled) is not bool or not math.isfinite(dt) or not 0 < dt <= .1:
            raise ValueError("invalid recovery control settings")
        self.model, self.enabled, self.dt = model, enabled, dt
        self.rated = np.concatenate((model.base_cap, model.velocity))*dt
        self.reset()

    @classmethod
    def from_robot(cls, robot, *, enabled=False, dt=1/30):
        from .spatial_truth import runtime_joint_names
        names = runtime_joint_names(robot)
        if not names or len(names) != 28 or not set(NAMES).issubset(names):
            raise ValueError("recovery requires verified R1Pro runtime joint order")
        result = cls(R1Kinematics(), enabled=enabled, dt=dt)
        result.indices = np.array([names.index(n) for n in NAMES])
        return result

    def state(self, robot):
        q = _array(robot.get_joint_positions(), 28)
        p, quat = robot.get_position_orientation()
        x, y, z, w = _array(quat, 4)
        if abs(x*x+y*y+z*z+w*w-1.) > .002:
            raise ValueError("invalid odometry quaternion")
        yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        return np.concatenate((_array(p, 3)[:2], [yaw], q[self.indices]))

    def reset(self):
        self.previous = None
        self.tick = 0

    def nominal(self, q, action):
        q, a = _array(q, 21), _array(action, 23)
        d = np.concatenate((self.rated[:3]*a[:3], a[ACT]-q[3:]))
        return self.model.integrate(q, d)

    def step(self, action, robot):
        start = perf_counter_ns()
        if not self.enabled:
            return action, dict(enabled=False, horizon=1)
        out, info = self.correct(action, self.state(robot))
        if hasattr(action, "new_tensor"):
            out = action.new_tensor(out)
        elif isinstance(action, np.ndarray):
            out = out.astype(action.dtype)
        info["elapsed_ms"] = (perf_counter_ns()-start)*1e-6
        return out, info

    def correct(self, action, q, reference=None):
        """Return native action and diagnostic. Optional qref is for P1 replay only.

        In TE mode the previous raw target, frozen at its original timestamp,
        is compared with actual odometry and joint positions. The new action
        already carries absolute joint commands. Never sum those commands.
        """
        a, q = _array(action, 23), _array(q, 21)
        if not self.enabled:
            return a.copy(), dict(enabled=False, horizon=1)
        m = self.model
        self.tick += 1
        nom = self.nominal(q, a) if reference is None else _array(reference, 21)
        target = m.fk(nom)
        error = np.zeros(12) if self.previous is None else _residual(self.previous, m.fk(q))
        self.previous = target[:2]
        lo = np.maximum(-self.rated[3:], m.lower-q[3:])
        hi = np.minimum(self.rated[3:], m.upper-q[3:])
        if np.any(lo > hi):
            raise ValueError("measured joint position cannot return to bounds within one tick")
        low = np.concatenate((-self.rated[:3], lo))
        high = np.concatenate((self.rated[:3], hi))
        raw = np.concatenate((a[:3]*self.rated[:3], a[ACT]-q[3:]))
        anchor = np.clip(raw, low, high)
        clipped = bool(np.any(anchor != raw))
        # Bounded prior tracking bias, in world coordinates. No accumulation.
        # In replay use the supplied absolute next pose as sole reference.
        bias = np.zeros(12)
        if reference is None and np.max(np.abs(error/SCALE)) > .5:
            bias = np.clip(.35*error, -.4*SCALE, .4*SCALE)
        info = dict(enabled=True, tick=self.tick, horizon=1, bounded=clipped,
                    reference="te_one_tick" if reference is None else "replay",
                    previous_error=error.tolist(), bias=bias.tolist(),
                    applied=False, updated=False, nominal_base_command=a[:3].tolist())
        if not clipped and not bias.any() and reference is None:
            return a.copy(), info
        cur = m.fk(m.integrate(q, anchor))
        b = (_residual(target, cur)+bias)/SCALE
        # Linearize near the legal uncorrected reference. The exact body
        # integral and SO(3) residual are recomputed before accepting a step.
        A = cur[2] * self.rated[None, :] / SCALE[:, None]
        step = box_step(A, b, (low-anchor)/self.rated, (high-anchor)/self.rated)
        d = np.clip(anchor + step*self.rated, low, high)
        candidate = m.integrate(q, d)
        remaining = (_residual(target, m.fk(candidate))+bias)/SCALE
        old = float(b@b)
        new = float(remaining@remaining + .1*(step@step))
        accept = bool(np.isfinite(new) and new < old - 1e-10)
        if not accept:
            d = anchor
        out = a.copy()
        out[:3] = np.clip(d[:3]/self.rated[:3], -1., 1.)
        out[ACT] = np.clip(q[3:]+d[3:], m.lower, m.upper)
        if not np.isfinite(out).all() or np.any(np.abs(out[ACT]-q[3:]) > self.rated[3:]+1e-9):
            raise ValueError("invalid recovery command")
        info.update(applied=accept, updated=accept or clipped,
                    predicted_cost_before=old, predicted_cost_after=new if accept else old,
                    correction_rated=float(np.max(np.abs((d-anchor)/self.rated))))
        return out, info
