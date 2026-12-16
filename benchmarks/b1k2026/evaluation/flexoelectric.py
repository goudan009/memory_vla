"""Read-only lumped flexoelectric patch model for the pinned B1K2026 simulator.

Four ideal cantilever-equivalent sensing channels: one per R1Pro gripper finger.
The scalar load is a sum of pairwise net contact-force magnitudes, not measured
normal pressure, a force vector, or a resolved tactile array.
"""
from dataclasses import asdict, dataclass
from math import isfinite
import os

SCHEMA = "b1k_flexoelectric_patch_v1"
UPSTREAM = "a8247a8cc1633fe1ca0cc66aa07243d46c64f155"
FINGER_NAMES = tuple(f"{side}_gripper_finger_link{i}" for side in ("left", "right") for i in (1, 2))


@dataclass(frozen=True)
class Patch:
    # Illustrative, uncalibrated equivalent material and geometry in SI units.
    length_m: float = 0.005
    width_m: float = 0.01
    thickness_m: float = 0.001
    young_pa: float = 2e9
    mu_c_per_m: float = 1e-8

    def __post_init__(self):
        if not all(isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError("positive finite equivalent patch parameters required")

    def response(self, load_n):
        """Magnitude of ideal collected charge, before amplifier/leakage."""
        f = float(load_n)
        if not isfinite(f) or f < 0:
            raise ValueError("finite nonnegative load required")
        inertia = self.width_m * self.thickness_m ** 3 / 12
        curvature = f * self.length_m / (2 * self.young_pa * inertia)
        polarization = self.mu_c_per_m * curvature
        charge = polarization * self.width_m * self.length_m
        if not all(isfinite(v) for v in (curvature, polarization, charge)):
            raise ValueError("nonfinite patch response")
        return dict(charge_c=charge, curvature_inv_m=curvature,
                    polarization_c_m2=polarization)


def enabled():
    """Enabled on this research branch only; 0 disables extra sampling."""
    return os.environ.get("B1K_FLEXOELECTRIC", "1") == "1"


def _unavailable(reason):
    return dict(schema=SCHEMA, available=False, reason=reason)


def sample_matrix(robot_paths, row_paths, col_paths, force_matrix, cached_pairs, patch=Patch(), *, sensor_paths=None):
    """Convert a native last-physics-step force matrix (N) to link channels.

    Unknown/unreported links are never imputed as zero. Ignore robot self-contact
    in this v1; other reported bodies (including support surfaces) are included.
    Cached contacts without live force (e.g. sleeping rigid bodies) are unknown.
    """
    import torch
    paths = set(robot_paths)
    sensors = paths if sensor_paths is None else set(sensor_paths)
    if not sensors <= paths:
        raise ValueError("sensor paths must belong to robot")
    if tuple(force_matrix.shape) != (len(row_paths), len(col_paths), 3):
        raise ValueError("unexpected native force matrix shape")
    rows = {p: i for i, p in enumerate(row_paths)}
    cols = [i for i, p in enumerate(col_paths) if p not in paths]
    active = {a for a, b in cached_pairs if a in sensors and b not in paths}
    reported = sorted(sensors.intersection(rows))
    if not reported or not cols:
        return _unavailable("robot contact rows or external columns unavailable")
    # Move only one scalar and one validity flag per robot link to the CPU.
    subset = force_matrix[[rows[p] for p in reported]][:, cols, :]
    finite = torch.isfinite(subset).all(dim=-1).all(dim=-1)
    loads = torch.linalg.vector_norm(subset, dim=-1).sum(dim=-1)
    values = loads.detach().cpu().tolist()
    valid = finite.detach().cpu().tolist()
    channels = {}
    for p, load, ok in zip(reported, values, valid):
        if not ok or not isfinite(load):
            channels[p] = dict(available=False, reason="nonfinite native load")
        elif load == 0 and p in active:
            channels[p] = dict(available=False, reason="cached contact without live force")
        else:
            channels[p] = dict(available=True, load_n=load, **patch.response(load))
    return dict(schema=SCHEMA, available=any(c["available"] for c in channels.values()),
                source="PhysX last physics step", upstream_commit=UPSTREAM,
                calibration="illustrative_uncalibrated", parameters_si=asdict(patch),
                channels=channels, unreported_links=sorted(sensors.difference(rows)),
                self_contact_excluded=True)


def sample_robot(robot):
    """Read the existing scene-local PhysX view; never step or change physics.

    The private view and its maps are intentionally isolated here, verified
    against the pinned upstream source. API mismatch yields explicit unavailable.
    """
    try:
        import omnigibson as og
        from omnigibson.utils.usd_utils import RigidContactAPI as api
        ids = [i for i, scene in enumerate(og.sim.scenes) if scene is robot.scene]
        if len(ids) != 1:
            return _unavailable("logical robot scene unavailable")
        idx = ids[0]
        paths = set(robot.link_prim_paths)
        sensors = {p for p in paths if p.rsplit("/", 1)[-1] in FINGER_NAMES}
        if len(sensors) != 4 or {p.rsplit("/",1)[-1] for p in sensors} != set(FINGER_NAMES):
            return _unavailable("expected exactly four R1Pro gripper finger links")
        dt = float(og.sim.get_physics_dt())
        if not isfinite(dt) or dt <= 0:
            return _unavailable("invalid physics timestep")
        view = api._CONTACT_VIEW[idx]
        rows = api._ROW_IDX_TO_PATH[idx]
        cols = api._COL_IDX_TO_PATH[idx]
        pairs = api.get_contact_pairs(idx, query_set=sensors, with_set=None, current_only=True)
        # PhysX dt argument converts contact impulses to forces, not control dt.
        forces = view.get_contact_force_matrix(dt=dt)
        out = sample_matrix(paths, rows, cols, forces, pairs, sensor_paths=sensors)
        out["sensor_layout"] = "r1pro_gripper_four_patch_v1"
        out["physics_dt_s"] = dt
        return out
    except Exception as exc:
        return _unavailable(type(exc).__name__ + ": " + str(exc)[:200])
