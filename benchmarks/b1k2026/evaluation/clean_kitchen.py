"""Isolation for the native public Task40 worker (no physics steps or policy calls here)."""
from copy import deepcopy
import hashlib
import json
import math


# Post-settle tolerances, not changes to Task40 success thresholds.
POSITION_M = 0.02
ORIENTATION_RAD = math.radians(3)
REVOLUTE_RAD = math.radians(3)
PRISMATIC_M = 0.005
LINEAR_SPEED_M_S = 0.05
ANGULAR_SPEED_RAD_S = math.radians(10)


def _snapshot_id(objects):
    # Identify frozen physical state, not mutable instance metadata. Native
    # scene files use JSON lists or tensors depending on the save boundary.
    selected = {name: {k: state[k] for k in ("root_link", "joint_pos", "joint_vel") if k in state}
                for name, state in objects.items()}
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False,
                               default=lambda x: x.tolist())
    for piece in encoder.iterencode(selected):
        digest.update(piece.encode("utf-8"))
    return digest.hexdigest()


def restore_clean_kitchens(evaluator, indices):
    """Before *any* TRO overlay. Never read the upstream mutable reset file again."""
    states = evaluator.instance_eval_states
    if not hasattr(evaluator, "_workbench_clean_kitchens"):
        clean = {}
        # Freeze even initially inactive logical slots before shared physics can advance.
        for i in range(len(states)):
            scene = states[i].env_accessor.scene
            # Scene.initialize creates this via save(as_dict=True), already placed
            # in this logical scene's world frame. load_batch later overwrites it.
            saved = deepcopy(scene._initial_file)
            objects = saved["state"]["registry"]["object_registry"]
            if not objects or set(objects) != set(saved["objects_info"]["init_info"]):
                raise RuntimeError("incomplete original Task40 kitchen object inventory")
            clean[i] = (scene, saved, _snapshot_id(objects))
        evaluator._workbench_clean_kitchens = clean
        # The very first native cold batch is read-only: do not rewrite its
        # poses, wake sleeping bodies, or advance its physics clock. Subsequent
        # batches (including retries) always restore before applying a TRO.
        return
    for i in sorted(indices):
        scene, saved, _ = evaluator._workbench_clean_kitchens[i]
        if scene is not states[i].env_accessor.scene:
            raise RuntimeError("Task40 kitchen scene identity changed")
        # Hard restore includes registry topology, rigid roots, articulated DOFs,
        # semantic states, robot and systems. Unlike scene.reset it adds NO step.
        scene.restore(scene_file=deepcopy(saved), update_initial_file=False)
        # scene.objects is the non-system registry, not the TRO/BDDL object_scope.
        for obj in scene.objects:
            obj.keep_still()


def _vector(value, size):
    if hasattr(value, "tolist"):
        value = value.tolist()
    result = [float(v) for v in value]
    if len(result) != size or not all(map(math.isfinite, result)):
        raise ValueError("missing or nonfinite state vector")
    return result


def _unit_quat(q):
    values = _vector(q, 4)
    norm = math.hypot(*values)
    if not math.isclose(norm, 1.0, abs_tol=0.001):
        raise ValueError("invalid unit quaternion")
    return [x / norm for x in values]


def _velocity(value, n, limit):
    actual = _vector(value, n)
    error = math.hypot(*actual)
    return dict(expected=[0.0] * n, observed=actual, error=error, tolerance=limit, passed=error <= limit)


def _check_object(obj, saved):
    position, orientation = obj.root_link.get_position_orientation()
    p = _vector(saved["root_link"]["pos"], 3)
    actual = _vector(position, 3)
    q, observed_q = _unit_quat(saved["root_link"]["ori"]), _unit_quat(orientation)
    distance = math.dist(p, actual)
    # q and -q describe the same physical rotation.
    angle = 2 * math.acos(min(1.0, abs(sum(a*b for a, b in zip(q, observed_q)))))
    root = saved["root_link"]
    if ("lin_vel" in root) != ("ang_vel" in root):
        raise ValueError("incomplete native rigid velocity")
    velocity = None  # kinematic-only roots do not serialize a dynamic velocity
    if "lin_vel" in root:
        velocity = dict(linear_m_s=_velocity(obj.root_link.get_linear_velocity(), 3, LINEAR_SPEED_M_S),
                        angular_rad_s=_velocity(obj.root_link.get_angular_velocity(), 3, ANGULAR_SPEED_RAD_S))
    dofs = obj.n_dof
    target_q = _vector(saved.get("joint_pos", []), dofs)
    live_q = _vector(obj.get_joint_positions(), dofs) if dofs else []
    dq = _vector(obj.get_joint_velocities(), dofs) if dofs else []
    _vector(saved.get("joint_vel", []), dofs)
    joints = {}
    checked = set()
    for name, joint in obj.joints.items():
        if not joint.n_dof:
            continue
        indices = list(joint.dof_indices)
        if (len(indices) != joint.n_dof or len(set(indices)) != len(indices)
                or any(i in checked or not 0 <= i < dofs for i in indices)):
            raise ValueError("invalid DOF map: " + name)
        checked.update(indices)
        if joint.joint_type == "PrismaticJoint":
            unit, limit = "m", PRISMATIC_M
        elif joint.joint_type in {"RevoluteJoint", "SphericalJoint"}:
            unit, limit = "rad", REVOLUTE_RAD
        else:
            raise ValueError("unsupported joint type: " + name)
        expected, observed = [target_q[i] for i in indices], [live_q[i] for i in indices]
        error = max(abs(a-b) for a, b in zip(expected, observed))
        speed = _velocity([dq[i] for i in indices], len(indices),
                          LINEAR_SPEED_M_S if unit == "m" else ANGULAR_SPEED_RAD_S)
        joints[name] = dict(expected=expected, observed=observed, max_error=error,
                            unit=unit, tolerance=limit, velocity=speed, passed=error <= limit and speed["passed"])
    if checked != set(range(dofs)):
        raise ValueError("incomplete joint coverage")
    return dict(expected_position=p, observed_position=actual, position_error_m=distance,
                expected_orientation=q, observed_orientation=observed_q, orientation_error_rad=angle,
                velocity=velocity, joints=joints, passed=(distance <= POSITION_M and angle <= ORIENTATION_RAD
                                        and all(v["passed"] for v in (velocity or {}).values())
                                        and all(j["passed"] for j in joints.values())))


def inspect_background(evaluator, env_idx, tro):
    accessor = evaluator.instance_eval_states[env_idx].env_accessor
    _, saved, snapshot_id = evaluator._workbench_clean_kitchens[env_idx]
    objects = saved["state"]["registry"]["object_registry"]
    # Preserve the new instance's TRO, not every entity in the task scope:
    # a scope entity absent from this TRO must still match the clean kitchen.
    exclude = {accessor.robot.name}
    for key in tro.keys() - {"robot_poses"}:
        entity = accessor.object_scope[key]
        if not getattr(entity, "is_system", False):
            exclude.add(entity.name)
    live = {obj.name: obj for obj in accessor.scene.objects}
    checks = {}
    for name in sorted((set(objects) | set(live)) - exclude):
        if name not in live or name not in objects:
            checks[name] = dict(passed=False, error="missing live object" if name not in live else "unexpected object")
            continue
        try:
            checks[name] = _check_object(live[name], objects[name])
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            # Unknown state is not a valid reset. JSON-safe even for NaN input.
            checks[name] = dict(passed=False, error=str(exc))
    return dict(protocol="task40-clean-kitchen-v1", snapshot_id=snapshot_id, position_tolerance_m=POSITION_M,
                orientation_tolerance_rad=ORIENTATION_RAD, excluded_objects=sorted(exclude),
                objects=checks, passed=bool(checks) and all(row["passed"] for row in checks.values()))
