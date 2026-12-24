"""Native, policy-free A/B/C position-hold diagnostic for certified Task40 states."""

import hashlib
import json
import math
from pathlib import Path

MODE = "task40_in_situ_hold_v1"
PROTOCOL = "task40-in-situ-hold-v1"
METHODS = ("A", "B", "C")
CONTROL_STEPS = 120
DT = 1. / 30
DOOR_BEGIN, DOOR_END = 780, 1209
BAG_BEGIN, BAG_END = 1377, 1840
MAX_ACTIONS = 3 * CONTROL_STEPS + 3 * ((DOOR_END - DOOR_BEGIN) + CONTROL_STEPS) \
    + 3 * ((BAG_END - BAG_BEGIN) + CONTROL_STEPS) + (DOOR_END - DOOR_BEGIN)
SOURCE = "benchmarks/b1k2026/simulation/task40_in_situ_hold.py"
START_Q_ATOL = 2e-3
START_DQ_ATOL = 2e-2
START_DRIVE_ATOL = 1e-4
START_CONTROLLER_ATOL = 1e-6
APPLICABLE_GAINS = {"position": ("kp", "kd"), "velocity": ("kd",), "effort": ()}
GAIN_NOT_APPLICABLE = "not_applicable"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path, value):
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def max_action_budget(hold_steps):
    if type(hold_steps) is not int or hold_steps not in (120, 300):
        raise ValueError("only fixed 120-step and explicit 300-step holds are registered")
    return (DOOR_END - DOOR_BEGIN) + 3 * (DOOR_END - DOOR_BEGIN) \
        + 3 * (BAG_END - BAG_BEGIN) + 9 * hold_steps


def interaction_status(value):
    if value is None or type(value) is not bool:
        return "unobserved"
    return "held" if value else "lost"


def _finite_vector(value, length, field):
    if (not isinstance(value, (list, tuple)) or len(value) != length
            or any(type(item) not in (int, float) or not math.isfinite(item) for item in value)):
        raise ValueError(f"{field} is missing, nonfinite, or has the wrong shape")
    return [float(item) for item in value]


def _finite_scalar(value, field):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field} is missing or nonfinite")
    return float(value)


def _validate_tree(value, field):
    if isinstance(value, bool) or isinstance(value, str):
        return
    if type(value) in (int, float):
        if not math.isfinite(value):
            raise ValueError(f"{field} contains nonfinite controller state")
        return
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{field} contains an empty controller observation")
        for index, item in enumerate(value):
            _validate_tree(item, f"{field}[{index}]")
        return
    if isinstance(value, dict):
        if not value:
            raise ValueError(f"{field} contains an empty controller observation")
        for key, item in value.items():
            _validate_tree(item, f"{field}.{key}")
        return
    raise ValueError(f"{field} contains an unobserved controller value")


def _compare_tree(a, b, field, atol):
    if a is None:
        if b is not None:
            raise ValueError(f"paired {field} mismatch")
    elif isinstance(a, bool) or isinstance(a, str):
        if type(a) is not type(b) or a != b:
            raise ValueError(f"paired {field} mismatch")
    elif type(a) in (int, float):
        if (type(b) not in (int, float) or not math.isfinite(a) or not math.isfinite(b)
                or abs(float(a) - float(b)) > atol):
            raise ValueError(f"paired {field} mismatch")
    elif isinstance(a, (list, tuple)):
        if not isinstance(b, (list, tuple)) or len(a) != len(b):
            raise ValueError(f"paired {field} shape mismatch")
        for index, (x, y) in enumerate(zip(a, b)):
            _compare_tree(x, y, f"{field}[{index}]", atol)
    elif isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            raise ValueError(f"paired {field} fields mismatch")
        for key in a:
            _compare_tree(a[key], b[key], f"{field}.{key}", atol)
    else:
        raise ValueError(f"paired {field} contains unobserved values")


def validate_start_pair(starts, scenario):
    if not 1 <= len(starts) <= len(METHODS):
        raise ValueError("one to three measured A/B/C starts required")
    for index, start in enumerate(starts):
        if not isinstance(start, dict):
            raise ValueError("start state is unobserved")
        _finite_vector(start.get("actual_q"), 28, "actual_q")
        _finite_vector(start.get("actual_dq"), 28, "actual_dq")
        _finite_vector(start.get("initial_drive_target"), 28, "initial_drive_target")
        _finite_vector(start.get("initial_drive_velocity"), 28, "initial_drive_velocity")
        _finite_vector(start.get("gripper_command"), 2, "gripper_command")
        _finite_vector(start.get("robot_pose", {}).get("position"), 3, "robot_pose.position")
        _finite_vector(start.get("robot_pose", {}).get("quaternion"), 4, "robot_pose.quaternion")
        _finite_scalar(start.get("door_angle_rad"), "door_angle_rad")
        for arm in ("left", "right"):
            pose = start.get("tcp_world", {}).get(arm, {})
            _finite_vector(pose.get("position_m"), 3, f"tcp_world.{arm}.position_m")
            _finite_vector(pose.get("quaternion_xyzw"), 4, f"tcp_world.{arm}.quaternion_xyzw")
        _finite_vector(start.get("bag_pose", {}).get("position"), 3, "bag_pose.position")
        _finite_vector(start.get("bag_pose", {}).get("quaternion"), 4, "bag_pose.quaternion")
        state = start.get("controller_state")
        _validate_tree(state, "controller_state")
        if not isinstance(state, dict) or not {"groups", "joint_names"} <= state.keys():
            raise ValueError("controller_state is not observable")
        groups = state["groups"]
        required_groups = {"base", "trunk", "arm_left", "arm_right", "gripper_left", "gripper_right"}
        if (not isinstance(state["joint_names"], list) or len(state["joint_names"]) != 28
                or any(not isinstance(name, str) for name in state["joint_names"])
                or len(set(state["joint_names"])) != 28):
            raise ValueError("controller_state joint layout is unobserved")
        if not isinstance(groups, dict) or not required_groups <= groups.keys():
            raise ValueError("controller_state actuator groups are unobserved")
        for name in required_groups:
            group = groups[name]
            if (not isinstance(group, dict)
                    or not {"mode", "action", "dofs", "kp", "kd", "use_delta_commands"} <= group.keys()
                    or group["mode"] not in APPLICABLE_GAINS
                    or type(group["use_delta_commands"]) is not bool
                    or not isinstance(group["action"], list) or not isinstance(group["dofs"], list)
                    or not group["action"] or not group["dofs"]
                    or any(type(i) is not int or i < 0 for i in group["action"] + group["dofs"])):
                raise ValueError(f"controller_state group {name} is unobserved")
            for gain in ("kp", "kd"):
                field = f"controller_state.groups.{name}.{gain}"
                if gain in APPLICABLE_GAINS[group["mode"]]:
                    _finite_vector(group[gain], len(group["dofs"]), field)
                elif group[gain] != GAIN_NOT_APPLICABLE:
                    raise ValueError(f"{field} must be not applicable in {group['mode']} mode")
        if not isinstance(start.get("contact"), dict) or start["contact"].get("available") is not True:
            raise ValueError("contact state is unobserved")
        if not isinstance(start["contact"].get("pairs"), list):
            raise ValueError("contact pairs are unobserved")
        truth = start.get("truth")
        if not isinstance(truth, dict) or any(type(truth.get(key)) is not bool
                for key in ("held", "grasp_unknown", "on_bar", "open")):
            raise ValueError("Task40 interaction truth is unobserved")
        live_grasp = start.get("live_grasp")
        if not isinstance(live_grasp, dict) or set(live_grasp) != {"left", "right"}:
            raise ValueError("live assisted-grasp state is unobserved")
        if type(start.get("door_link_contact")) is not bool:
            raise ValueError("door-link contact is unobserved")
        if start.get("door_grasp") != {"left": "false", "right": "false"} and not (
                isinstance(start.get("door_grasp"), dict) and
                all(start["door_grasp"].get(arm) in ("true", "false") for arm in ("left", "right"))):
            raise ValueError("door grasp state is unobserved")
        if scenario == "no_non_ground_contact":
            if (any(not isinstance(pair, dict) or pair.get("kind") != "ground"
                    for pair in start["contact"]["pairs"])
                    or start["door_link_contact"] or truth["held"] or truth["grasp_unknown"]
                    or truth["open"] or not truth["on_bar"]
                    or any(start["door_grasp"][arm] != "false" for arm in ("left", "right"))):
                raise ValueError("no-contact start has observed non-ground interaction")
        elif scenario == "right_fingertip_door_contact":
            if not start["door_link_contact"] or start["door_grasp"]["right"] != "true":
                raise ValueError("door start lacks right-grasp and door-link contact")
        elif scenario == "bag_held_off_support":
            live = start.get("live_grasp")
            active = [arm for arm, value in (live or {}).items()
                if isinstance(value, dict) and value.get("enabled") is True and value.get("target_bag") is True]
            if (truth["grasp_unknown"] or not truth["held"] or truth["on_bar"] or len(active) != 1):
                raise ValueError("bag start lacks one observed native off-support grasp")
        else:
            raise ValueError("unregistered Task40 condition")
        if index == 0:
            continue
        ref = starts[0]
        for key, atol in (("actual_q", START_Q_ATOL), ("actual_dq", START_DQ_ATOL),
                ("initial_drive_target", START_DRIVE_ATOL),
                ("initial_drive_velocity", START_DRIVE_ATOL),
                ("gripper_command", START_CONTROLLER_ATOL),
                ("controller_state", START_CONTROLLER_ATOL),
                ("robot_pose", START_Q_ATOL), ("tcp_world", START_Q_ATOL),
                ("bag_pose", START_Q_ATOL), ("door_angle_rad", START_Q_ATOL)):
            _compare_tree(ref[key], start[key], key, atol)
        for key in ("contact", "truth", "door_link_contact", "door_grasp", "live_grasp"):
            _compare_tree(ref.get(key), start.get(key), key, 0.)
    return dict(passed=True, compared_starts=len(starts), scenario=scenario,
        tolerances=dict(q_rad=START_Q_ATOL, dq_rad_s=START_DQ_ATOL,
            drive=START_DRIVE_ATOL, controller=START_CONTROLLER_ATOL),
        unobserved_fields=[])


def hold_step_plan(method, initial_q, measured_q, previous_target, drive, positions,
                   base_velocity_indices, gripper_command):
    if (not isinstance(drive, dict) or len(drive.get("position_targets", ())) != 28
            or len(drive.get("velocity_targets", ())) != 28 or len(gripper_command) != 2):
        raise ValueError("complete hold drive and gripper state required")
    targets = _finite_vector(drive["position_targets"], 28, "position_targets")
    velocities = _finite_vector(drive["velocity_targets"], 28, "velocity_targets")
    grip = _finite_vector(gripper_command, 2, "gripper_command")
    if len(positions) != len(initial_q) or len(positions) != len(measured_q) or len(positions) != len(previous_target):
        raise ValueError("hold position layout mismatch")
    if len(set(positions)) != len(positions) or any(type(i) is not int or not 0 <= i < 28 for i in positions):
        raise ValueError("invalid hold position actuator indices")
    selected = position_target(method, initial_q, measured_q, previous_target)
    for index, value in zip(positions, selected):
        targets[index] = value
    for index in base_velocity_indices:
        if type(index) is not int or not 0 <= index < 28:
            raise ValueError("invalid base velocity actuator index")
        velocities[index] = 0.
    return dict(position_targets=targets, velocity_targets=velocities, target_positions=selected,
        gripper_command=grip)


def interaction_window_status(rows, scenario):
    unknown, losses, contact_losses, grasp_losses, invalid = [], [], [], [], []
    was_held = False
    was_contact = False
    for index, row in enumerate(rows, 1):
        tick = row.get("tick", index)
        if type(tick) is not int or tick < 0:
            raise ValueError("interaction tick is unobserved")
        contact_packet = row.get("contact")
        grasp = row.get("grasp", row.get("grasp_holding_verified"))
        grasp_state = interaction_status(grasp)
        is_unknown = (not isinstance(contact_packet, dict)
            or contact_packet.get("available") is not True
            or not isinstance(contact_packet.get("pairs"), list))
        if grasp_state == "unobserved":
            is_unknown = True
        if scenario == "right_fingertip_door_contact":
            door = row.get("door_link_contact")
            door_grasp = row.get("door_grasp")
            if type(door) is not bool or not isinstance(door_grasp, dict) or door_grasp.get("right") not in ("true", "false"):
                is_unknown = True
            if door is False and was_contact:
                losses.append(tick)
                contact_losses.append(tick)
            if door is True:
                was_contact = True
            if isinstance(door_grasp, dict) and door_grasp.get("right") == "false" and was_held:
                losses.append(tick)
                grasp_losses.append(tick)
            if isinstance(door_grasp, dict) and door_grasp.get("right") == "true":
                was_held = True
        elif scenario == "no_non_ground_contact":
            door = row.get("door_link_contact")
            door_grasp = row.get("door_grasp")
            if type(door) is not bool or not isinstance(door_grasp, dict) or any(
                    door_grasp.get(arm) not in ("true", "false") for arm in ("left", "right")):
                is_unknown = True
            elif door or door_grasp.get("right") == "true":
                invalid.append(tick)
            if isinstance(contact_packet, dict) and contact_packet.get("available") is True and any(
                    not isinstance(pair, dict) or pair.get("kind") != "ground"
                    for pair in contact_packet.get("pairs", [])):
                invalid.append(tick)
        elif scenario == "bag_held_off_support":
            truth = row.get("truth")
            if (not isinstance(truth, dict)
                    or any(type(truth.get(key)) is not bool for key in ("held", "grasp_unknown", "on_bar"))):
                is_unknown = True
            elif truth["on_bar"]:
                invalid.append(tick)
            if grasp_state == "lost" and was_held:
                losses.append(tick)
                grasp_losses.append(tick)
            if grasp_state == "held":
                was_held = True
        else:
            raise ValueError("unregistered Task40 condition")
        if is_unknown:
            unknown.append(tick)
    invalid_windows = sorted(set(unknown + invalid + losses))
    return dict(valid=not invalid_windows, unknown_ticks=unknown,
        invalid_ticks=invalid, confirmed_loss_ticks=sorted(set(losses)),
        confirmed_contact_loss_ticks=sorted(set(contact_losses)),
        confirmed_grasp_loss_ticks=sorted(set(grasp_losses)),
        invalid_window_ticks=invalid_windows)


def position_target(method, initial_q, measured_q, previous_target):
    """Select the arm/trunk position vector for one control tick.

    A holds the initially measured positions, B feeds back the latest measured
    positions, and C holds the drive target that was active before the hold.
    The caller supplies the measured vector anew on every B tick.
    """
    if method not in METHODS:
        raise ValueError("unknown in-situ hold controller")
    vectors = (initial_q, measured_q, previous_target)
    try:
        lengths = tuple(len(vector) for vector in vectors)
        values = tuple(tuple(float(value) for value in vector) for vector in vectors)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("finite joint position vectors required") from exc
    if not lengths[0] or len(set(lengths)) != 1:
        raise ValueError("joint position vector lengths must match")
    if any(not math.isfinite(value) for vector in values for value in vector):
        raise ValueError("finite joint position vectors required")
    selected = {"A": values[0], "B": values[1], "C": values[2]}[method]
    return list(selected)


def joint_drift_summary(rows, names, indices, joint_specs, *, dt=DT, tail_steps=30):
    """Keep peak/transient offset distinct from net and late-window drift."""
    if (len(rows) < tail_steps + 1 or len(names) != len(indices)
            or not isinstance(joint_specs, dict) or any(name not in joint_specs for name in names)
            or type(tail_steps) is not int or tail_steps < 2
            or type(dt) not in (int, float) or not math.isfinite(dt) or dt <= 0):
        raise ValueError("invalid drift summary window")
    qrows = [row.get("actual_q") for row in rows]
    if any(not isinstance(q, list) or not q for q in qrows):
        raise ValueError("complete measured joint positions required")
    if any(type(i) is not int or not 0 <= i < len(qrows[0]) for i in indices):
        raise ValueError("invalid joint drift index")
    if any(len(q) != len(qrows[0]) or any(not math.isfinite(float(v)) for v in q) for q in qrows):
        raise ValueError("finite fixed-layout joint samples required")
    start, tail = qrows[0], qrows[-tail_steps:]
    centered = [i - (tail_steps - 1) / 2 for i in range(tail_steps)]
    denominator = sum(i * i for i in centered)
    result = {}
    for name, index in zip(names, indices):
        definition = joint_specs[name]
        kind, continuous = definition.get("kind"), definition.get("continuous")
        if kind not in ("revolute", "prismatic") or type(continuous) is not bool:
            raise ValueError("joint type and continuity must come from native joint definitions")
        if continuous and kind != "revolute":
            raise ValueError("only a revolute joint can be continuous")
        offsets = [0.]
        for previous, current in zip(qrows[:-1], qrows[1:]):
            delta = float(current[index]) - float(previous[index])
            if continuous:
                delta = math.atan2(math.sin(delta), math.cos(delta))
            offsets.append(offsets[-1] + delta)
        late = [float(q[index]) for q in tail]
        if continuous:
            late = [offsets[len(rows) - tail_steps + i] for i in range(tail_steps)]
        mean = sum(late) / len(late)
        slope = sum(x * (v - mean) for x, v in zip(centered, late)) / denominator / dt
        result[name] = dict(net_offset_rad=offsets[-1],
            max_abs_offset_rad=max(abs(v) for v in offsets),
            late_30_net_offset_rad=offsets[-1] - offsets[-tail_steps],
            late_30_rate_rad_s=slope, unit="rad" if kind == "revolute" else "m",
            continuous_unwrapped=continuous, joint_kind=kind)
    return result


def _raw_identity(spec):
    requests = spec.get("requests")
    rows = requests.get("requests") if isinstance(requests, dict) else None
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("one registered Task40 raw source required")
    return rows[0]


def _compare_sources(door, bag):
    fields = ("source_episode_id", "raw_path", "raw_sha256", "raw_group", "source_action_length")
    a = _raw_identity(door)
    bag_requests = bag.get("requests")
    bag_rows = bag_requests.get("requests") if isinstance(bag_requests, dict) else None
    if bag_rows and (len(bag_rows) != 1 or any(a.get(key) != bag_rows[0].get(key) for key in fields)):
        raise ValueError("door and bag certifications do not bind the same raw Task40 source")
    if (a.get("source_episode_id") != 8180 or a.get("raw_sha256") != bag.get("raw_sha256")
            or any(bag.get(key) is None for key in ("raw_sha256", "action_sha256"))):
        raise ValueError("door and bag certifications do not bind the same raw Task40 source")
    if (door.get("seed") != bag.get("seed") or door.get("behavior_revision") != bag.get("behavior_revision")
            or door.get("registry_sha256") != bag.get("registry_sha256")
            or door.get("identity") != bag.get("identity")
            or door.get("simulation_gpu_uuid", door.get("gpu_uuid"))
            != bag.get("simulation_gpu_uuid", bag.get("gpu_uuid"))):
        raise ValueError("door and bag certifications do not bind one native scene/runtime")


def _door_scene_identity(door, capture, bag, resolved):
    # Direct captures lack a runtime identity. Bind the certified replay of
    # the same raw interval, not its separately captured snapshot bytes.
    bundle = resolved["bundle"]
    entry = bundle["entries"].get("skill_1", {})
    identity = entry.get("identity")
    direct = capture["entries"]["skill_1"]
    _require("skill_1" in resolved["certified"]
        and isinstance(identity, dict) and identity == bundle["identity"] == bag["identity"]
        and identity.get("registry_sha256") == door["registry_sha256"]
        and identity.get("behavior_revision") == capture["behavior_revision"] == door["behavior_revision"]
        and capture["raw_request"] == _raw_identity(door) == bundle["raw_request"]
        and direct["state_sha256"] == door["snapshot_sha256"]
        and entry.get("source") == dict(direct["source"], source_action_sha256=bag["action_sha256"]),
        "certified door scene, snapshot or action stream changed")
    return identity


def prepare(manager, request):
    """Bind the existing pre-door and certified off-table-bag sources."""
    from benchmarks.b1k2026.data.manifest import digest
    from . import p1_recovery
    from .task40_load_gateway import prepare as prepare_load
    from .task40_load_readback import load_frozen

    keys = {"kind", "mode", "gpu", "notes", "episode", "capture_job", "seed"}
    hold_steps = request.get("hold_steps", CONTROL_STEPS) if isinstance(request, dict) else None
    if isinstance(request, dict) and "hold_steps" in request:
        keys.add("hold_steps")
    budget = max_action_budget(hold_steps)
    if (not isinstance(request, dict) or set(request) != keys or request.get("mode") != MODE
            or request.get("kind") != "b1k2026_stage_restore" or request.get("episode") != 8180
            or request.get("capture_job") != p1_recovery.CAPTURE or request.get("seed") != 42
            or type(request.get("gpu")) is not int or request["gpu"] not in (0, 1)
            or not isinstance(request.get("notes"), str) or not 1 <= len(request["notes"].strip()) <= 500):
        raise ValueError("fixed Task40 in-situ hold request required")

    door_request = dict(request, mode=p1_recovery.MODE)
    door_request.pop("hold_steps", None)
    door_plan = p1_recovery.prepare(manager, door_request)
    load_request = dict(kind="b1k2026_stage_restore", mode="task40_load_readback_v1",
        gpu=request["gpu"], notes="Task40 in-situ hold: bind certified off-table bag state",
        episode=8180, seed=42, max_steps=600, phase="readback_only")
    bag_plan = prepare_load(manager, load_request)
    if len(door_plan.get("stages", ())) != 1 or len(bag_plan.get("stages", ())) != 1:
        raise ValueError("one certified source stage per condition is required")
    door, bag = door_plan["stages"][0]["spec"], bag_plan["stages"][0]["spec"]
    door_registry, door_capture = p1_recovery.capture(manager.root, door["certificate"]["sha256"])
    if door_registry != door.get("registry_sha256"):
        raise ValueError("registered pre-door capture changed between native preparations")
    resolved, _ = load_frozen(bag["readonly_project"], bag["certificate"], bag["certificate_sha256"])
    door = dict(door, identity=_door_scene_identity(door, door_capture["bundle"], bag, resolved))
    bag = dict(bag, registry_sha256=bag["identity"]["registry_sha256"],
               behavior_revision=bag["identity"]["behavior_revision"])
    _compare_sources(door, bag)

    files = list(dict.fromkeys(door_plan["source_files"] + bag_plan["source_files"] + [
        SOURCE, "benchmarks/b1k2026/simulation/paired_door_speed.py",
        "benchmarks/b1k2026/simulation/task40_load_readback.py",
        "benchmarks/b1k2026/simulation/semantic_trace.py",
        "benchmarks/b1k2026/simulation/stage_scene.py",
        "benchmarks/b1k2026/simulation/stage_states.py",
        "benchmarks/b1k2026/simulation/official_stage_store.py",
        "benchmarks/b1k2026/evaluation/spatial_truth.py",
        "benchmarks/b1k2026/evaluation/task40_predicates.py",
        "benchmarks/b1k2026/evaluation/isaac_stage_backend.py"]))
    source_sha256 = {}
    for item in (door.get("source_sha256", {}), bag.get("source_sha256", {})):
        for name, sha in item.items():
            if name in source_sha256 and source_sha256[name] != sha:
                raise ValueError("source changed between Task40 source bindings")
            source_sha256[name] = sha
    for name in files:
        current = digest(Path(manager.root) / name)
        if name in source_sha256 and source_sha256[name] != current:
            raise ValueError("source changed between native preparations")
        source_sha256[name] = current
    spec = dict(mode=MODE, protocol=PROTOCOL, modes=[MODE], seed=42, gpu=request["gpu"],
        hold_steps=hold_steps, max_actions=budget, requests=door["requests"], behavior_root=door["behavior_root"],
        python=door["python"], behavior_revision=door["behavior_revision"],
        registry_sha256=door["registry_sha256"], simulation_gpu_uuid=door["simulation_gpu_uuid"],
        certificate=door["certificate"], snapshot_sha256=door["snapshot_sha256"],
        door_source=door, bag_source=bag, source_sha256=source_sha256)
    argv = ["python3", "-m", "benchmarks.b1k2026.simulation.restore_probe",
            "--spec", "{run}/restore-spec.json", "--output", "{run}/restore.json"]
    gpu = door_plan["gpu"]
    return dict(config=dict(request, category="engineering_test", max_actions=budget,
        research_denominator_eligible=False, model_invoked=False),
        title="Task40 · 三状态原位保持 A/B/C 实测配对", gpu=gpu,
        required_free_mb=max(door_plan.get("required_free_mb", 0), bag_plan.get("required_free_mb", 0)),
        ready=bool(door_plan.get("ready") and bag_plan.get("ready")), source_files=files,
        stages=[dict(name=f"认证起点：无非地面接触 / 握门 / 持袋离台，各{hold_steps}步", argv=argv,
            report="restore.json", spec_file="restore-spec.json", spec=spec, steps=budget)])


def _door_grasp(robot, microwave):
    from omnigibson.controllers.controller_base import IsGraspingState
    result = {}
    for arm in ("left", "right"):
        state = robot.is_grasping(arm, candidate_obj=microwave)
        result[arm] = ("true" if state == IsGraspingState.TRUE else
                       "false" if state == IsGraspingState.FALSE else "unknown")
    return result


def _observable_controller_state(robot, controllers):
    from omnigibson.controllers import ControllerView
    groups = {}
    for key, group in controllers["groups"].items():
        control_group = group["group_key"]
        delta = ControllerView.get_use_delta_commands(control_group)
        if type(delta) is not bool:
            raise ValueError("controller delta-command mode is unobserved")
        mode = group["mode"]
        applicable = APPLICABLE_GAINS.get(mode)
        if applicable is None:
            raise ValueError(f"controller_state.groups.{key}.mode is unobserved")
        gains = {}
        for gain in ("kp", "kd"):
            value = group[f"isaac_{gain}"]
            field = f"controller_state.groups.{key}.{gain}"
            if gain in applicable:
                gains[gain] = _finite_vector(value, len(group["dofs"]), field)
            else:
                if value is not None:
                    raise ValueError(f"{field} must be unset in native {mode} mode")
                gains[gain] = GAIN_NOT_APPLICABLE
        groups[key] = dict(mode=mode, action=list(group["action"]),
            dofs=list(group["dofs"]), use_delta_commands=delta, **gains)
    return dict(joint_names=list(controllers["names"]), groups=groups)


def _joint_definitions(robot, controllers):
    from omnigibson.utils.constants import JointType
    result = {}
    for row in controllers["native_dof_metadata"]:
        name = row["name"]
        joint = robot.joints[name]
        if joint.joint_type == JointType.JOINT_REVOLUTE:
            kind = "revolute"
        elif joint.joint_type == JointType.JOINT_PRISMATIC:
            kind = "prismatic"
        else:
            raise ValueError("unknown native joint definition")
        limits = row["limits"]["position"]
        continuous = kind == "revolute" and limits == [None, None]
        result[name] = dict(kind=kind, continuous=continuous, limits=limits)
    return result


def _pose_sample(robot, observation, door_contact, door_grasp, microwave, drive,
                 controller_state, gripper_command, live_grasp):
    from .task40_load_readback import native_pose, vec
    from benchmarks.b1k2026.evaluation.spatial_truth import robot_contacts
    return dict(robot_pose=observation["robot_pose"],
        actual_q=vec(observation["joint_positions"], 28, "actual q unavailable"),
        actual_dq=vec(observation["joint_velocities"], 28, "actual dq unavailable"),
        initial_drive_target=vec(drive["position_targets"], 28, "drive target unavailable"),
        initial_drive_velocity=vec(drive["velocity_targets"], 28, "drive velocity unavailable"),
        controller_state=controller_state, gripper_command=vec(gripper_command, 2, "gripper command unavailable"),
        tcp_world={arm: native_pose(robot.get_eef_pose(arm)) for arm in ("left", "right")},
        door_angle_rad=(None if microwave is None else
            __import__("benchmarks.b1k2026.evaluation.isaac_stage_backend", fromlist=["microwave_door_readback"])
                .microwave_door_readback(microwave)["angle_rad"]),
        bag_pose=observation["object_poses"]["bag"], contact=robot_contacts(robot),
        door_link_contact=door_contact, door_grasp=door_grasp, truth=observation["truth"],
        live_grasp=live_grasp)


def _same_start(a, b, atol=2e-3):
    for field in ("actual_q", "actual_dq"):
        if len(a[field]) != len(b[field]) or max(abs(x-y) for x, y in zip(a[field], b[field])) > atol:
            return False
    for arm in ("left", "right"):
        x, y = a["tcp_world"][arm], b["tcp_world"][arm]
        if max(abs(p-q) for p, q in zip(x["position_m"], y["position_m"])) > atol:
            return False
        if max(abs(p-q) for p, q in zip(x["quaternion_xyzw"], y["quaternion_xyzw"])) > atol:
            return False
    for field in ("position", "quaternion"):
        if max(abs(x-y) for x, y in zip(a["robot_pose"][field], b["robot_pose"][field])) > atol:
            return False
def _replay(env, actions, start, count, record):
    for offset in range(count):
        _, _, terminated, truncated, _ = env.step(actions[start + offset])
        record["actual_physics"] = True
        record["control_steps"] += 1
        if bool(terminated[0]) or bool(truncated[0]):
            raise ValueError("Task40 source replay terminated before the in-situ start")


def _restore(store, env, entry, settings):
    env.reset()
    proof = store.probe_restore(entry, **{k: settings[k] for k in
        ("propagation_steps", "roundtrip_atol", "stability_atol")})
    if not proof["roundtrip"]["passed"] or not proof["stability"]["passed"]:
        raise ValueError("certified native state failed roundtrip or stability")
    return proof


def _held_state(readback, sim, robot, bag, observation):
    constraints = readback.constraint_packet(sim.stage, robot, bag)
    attached = {arm: bool(value and value["enabled"] and value["target_bag"])
        for arm, value in constraints.items()}
    if not readback.verify_grasp(observation, attached):
        raise ValueError("bag start is not a live assisted grasp off the support")
    return constraints


def _drives(robot):
    from .task40_load_readback import vec
    return dict(position_targets=vec(robot.get_joint_position_targets(normalized=False), 28,
                                      "initial drive target unavailable"),
                velocity_targets=vec(robot.get_joint_velocity_targets(normalized=False), 28,
                                      "initial drive velocity unavailable"))


def _hold_trial(*, env, robot, bag, sim, actions, start_action, controllers, scenario,
                method, initial, microwave, door, fingers, record, trace,
                hold_steps):
    from . import paired_door_speed
    from .task40_load_readback import constraint_packet, flush_monitor, make_hold_action, read_drives, vec

    positions = controllers["hold_positions"]
    frozen_action = actions[start_action]
    base_drive = _drives(robot)
    initial_q = [initial["actual_q"][i] for i in positions]
    held_target = [initial["initial_drive_target"][i] for i in positions]
    rows = [dict(tick=0, actual_q=list(initial["actual_q"]),
        actual_dq=list(initial["actual_dq"]), contact=initial["contact"],
        door_link_contact=initial["door_link_contact"], door_grasp=initial["door_grasp"],
        truth=initial["truth"], grasp=initial.get("grasp"))]
    grip_commands = frozen_action[[14, 22]].detach().cpu().tolist()
    first_grasp_loss = None
    first_door_contact_loss = None
    first_door_grasp_loss = None
    with flush_monitor(robot) as substeps:
        for tick in range(1, hold_steps + 1):
            measured = vec(robot.get_joint_positions(normalized=False), 28, "measured q unavailable")
            plan = hold_step_plan(method, initial_q, [measured[i] for i in positions],
                held_target, base_drive, positions, controllers["velocities"],
                frozen_action[[14, 22]].detach().cpu().tolist())
            target = plan["target_positions"]
            drive_for_command = plan
            action = make_hold_action(robot, frozen_action, drive_for_command, controllers)
            substeps.clear()
            _, _, terminated, truncated, _ = env.step(action)
            record["actual_physics"] = True
            record["control_steps"] += 1
            if bool(terminated[0]) or bool(truncated[0]):
                raise ValueError(f"native environment terminated during the {hold_steps}-step hold")
            drive = read_drives(robot, substeps, controllers)
            obs = __import__("benchmarks.b1k2026.simulation.semantic_trace",
                fromlist=["physical_observation"]).physical_observation(env, tick)
            door_contact = paired_door_speed.door_contact_state(
                    __import__("omnigibson.utils.usd_utils", fromlist=["RigidContactAPI"]).RigidContactAPI,
                    env.scene.idx, fingers, door)
            door_grasp = _door_grasp(robot, microwave)
            row = dict(scenario=scenario, method=method, tick=tick,
                env_command=vec(action, 23, "invalid environment action"), drive=drive,
                actual_q=vec(obs["joint_positions"], 28, "actual q unavailable"),
                actual_dq=vec(obs["joint_velocities"], 28, "actual dq unavailable"),
                tcp_world={arm: __import__("benchmarks.b1k2026.simulation.task40_load_readback",
                    fromlist=["native_pose"]).native_pose(robot.get_eef_pose(arm)) for arm in ("left", "right")},
                door_angle_rad=(None if microwave is None else __import__(
                    "benchmarks.b1k2026.evaluation.isaac_stage_backend",
                    fromlist=["microwave_door_readback"]).microwave_door_readback(microwave)["angle_rad"]),
                bag_pose=obs["object_poses"]["bag"], door_link_contact=door_contact,
                truth=obs["truth"], door_grasp=door_grasp, contact=__import__(
                    "benchmarks.b1k2026.evaluation.spatial_truth",
                    fromlist=["robot_contacts"]).robot_contacts(robot),
                live_grasp=None,
                gripper_command=action[[14, 22]].detach().cpu().tolist(),
                target_method=method, target_positions=target,
                projected_effort=drive["measured_projected_effort"],
                command_effort=drive["command_effort"])
            base_velocity = [drive["velocity_targets"][i] for i in controllers["velocities"]]
            if any(abs(value) > 1e-5 for value in base_velocity):
                raise ValueError("native base velocity target is not zero during position hold")
            row["base_velocity_target"] = base_velocity
            try:
                row["live_grasp"] = constraint_packet(sim.stage, robot, bag)
                row["live_grasp_readback_error"] = None
            except Exception as exc:
                row["live_grasp"] = None
                row["live_grasp_readback_error"] = type(exc).__name__
            attached = ({arm: bool(value and value.get("enabled") is True and value.get("target_bag") is True)
                for arm, value in row["live_grasp"].items()}
                if isinstance(row["live_grasp"], dict) and set(row["live_grasp"]) == {"left", "right"}
                else None)
            raw_grasp = None
            if scenario == "right_fingertip_door_contact":
                raw_grasp = {"true": True, "false": False}.get(door_grasp.get("right"))
            elif scenario == "no_non_ground_contact":
                if obs["truth"].get("grasp_unknown") is False and type(obs["truth"].get("held")) is bool:
                    raw_grasp = obs["truth"]["held"]
            elif obs["truth"].get("grasp_unknown") is False and type(obs["truth"].get("held")) is bool:
                if obs["truth"]["held"] and attached is not None and any(attached.values()):
                    raw_grasp = True
                elif not obs["truth"]["held"]:
                    raw_grasp = False
            row["grasp"] = raw_grasp
            if row["gripper_command"] != grip_commands:
                raise ValueError("paired gripper command changed within one trial")
            rows.append(row)
            window_status = interaction_window_status(rows, scenario)
            first_grasp_loss = (window_status["confirmed_grasp_loss_ticks"][0]
                if scenario == "bag_held_off_support" and window_status["confirmed_grasp_loss_ticks"] else None)
            first_door_contact_loss = (window_status["confirmed_contact_loss_ticks"][0]
                if scenario == "right_fingertip_door_contact" and window_status["confirmed_contact_loss_ticks"] else None)
            first_door_grasp_loss = (window_status["confirmed_grasp_loss_ticks"][0]
                if scenario == "right_fingertip_door_contact" and window_status["confirmed_grasp_loss_ticks"] else None)
            row["first_grasp_loss_tick"] = first_grasp_loss
            row["first_door_contact_loss_tick"] = first_door_contact_loss
            row["first_door_grasp_loss_tick"] = first_door_grasp_loss
            row["measurement_valid_so_far"] = window_status["valid"]
            row["unknown_measurement_ticks"] = window_status["unknown_ticks"]
            row["invalid_condition_ticks"] = window_status["invalid_ticks"]
            row["confirmed_contact_loss_ticks"] = window_status["confirmed_contact_loss_ticks"]
            row["confirmed_grasp_loss_ticks"] = window_status["confirmed_grasp_loss_ticks"]
            row["invalid_measurement_window_ticks"] = window_status["invalid_window_ticks"]
            trace.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if tick == 1 or tick % 30 == 0:
                _json(record["_output"], {k:v for k,v in record.items() if not k.startswith("_")})
    return rows, first_grasp_loss, first_door_contact_loss, first_door_grasp_loss, window_status


def run(spec, output, write):
    """Run only on the pinned native Workbench worker; never use a policy."""
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import seed_everything
    from omnigibson.object_states.open_state import _get_relevant_joints
    from omnigibson.utils.usd_utils import RigidContactAPI
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS
    from benchmarks.b1k2026.simulation.official_stage_store import OfficialSceneStore
    from benchmarks.b1k2026.simulation.semantic_trace import physical_observation
    from . import p1_recovery, paired_door_speed
    from .stage_scene import load_raw_scene
    from .task40_load_readback import load_frozen, controller_packet, native_api_preflight, constraint_packet
    from .stage_states import action_digest
    from .single_arm_pilot import gpu_available

    hold_steps = spec.get("hold_steps") if isinstance(spec, dict) else None
    budget = max_action_budget(hold_steps)
    record = dict(protocol=PROTOCOL, mode=MODE, passed=False, phase="source_validation",
        episode=8180, seed=42,
        actual_physics=False, execution_verified=False, model_invoked=False,
        policy_invoked=False, integrator_invoked=False, task_success_evaluated=False,
        control_hz=30, physics_hz=120, control_steps=0, method_order=list(METHODS),
        requested_steps_per_condition=hold_steps, total_step_budget=budget,
        results={}, start_checks={}, measurement_validity={},
        source_sha256=spec.get("source_sha256"),
        door_contact_scope="right fingertip to hinge-driven door link; handle surface not separately certified",
        _output=output)
    write(output, {k:v for k,v in record.items() if not k.startswith("_")})
    door_spec, bag_spec = spec.get("door_source"), spec.get("bag_source")
    if (spec.get("mode") != MODE or spec.get("protocol") != PROTOCOL or spec.get("modes") != [MODE]
            or spec.get("seed") != 42 or spec.get("max_actions") != budget
            or spec.get("hold_steps") != hold_steps
            or not isinstance(door_spec, dict) or not isinstance(bag_spec, dict)):
        raise ValueError("frozen in-situ Task40 protocol changed")
    _compare_sources(door_spec, bag_spec)
    if any(digest(Path(p1_recovery.ROOT) / name) != sha for name, sha in spec["source_sha256"].items()):
        raise ValueError("frozen in-situ source code changed after preview")
    native_api_preflight()
    _, observed_gpu_uuid = gpu_available(spec["gpu"], allow_shared=False)
    if observed_gpu_uuid != spec["simulation_gpu_uuid"]:
        raise ValueError("selected native simulator GPU identity changed")
    door_registry, door_resolved = p1_recovery.capture(p1_recovery.ROOT,
        door_spec["certificate"]["sha256"])
    bag_resolved, bag_entry = load_frozen(bag_spec["readonly_project"],
        bag_spec["certificate"], bag_spec["certificate_sha256"])
    door_bundle = door_resolved["bundle"]
    door_entry = door_bundle["entries"]["skill_1"]
    _require(door_registry == door_spec["registry_sha256"] and
        _door_scene_identity(door_spec, door_bundle, bag_spec, bag_resolved) == door_spec["identity"],
        "certified states are not one scene, action stream and registry")
    _require(door_entry["source"]["start_action_index"] == DOOR_BEGIN
        and door_entry["source"]["end_action_index_exclusive"] == DOOR_END
        and bag_entry["source"]["start_action_index"] == BAG_BEGIN
        and bag_entry["source"]["end_action_index_exclusive"] == BAG_END,
        "certified state frame boundaries differ from the fixed Task40 protocol")
    seed_everything(42)
    env, robot, identity, actions, _ = load_raw_scene(door_bundle["raw_request"],
        spec["behavior_root"], spec["registry_sha256"], spec["behavior_revision"])
    actual_action_sha256 = action_digest(actions)
    door_action_sha256 = door_entry["source"].get("source_action_sha256")
    if (identity != door_spec["identity"] or actual_action_sha256 != bag_spec["action_sha256"]
            or (door_action_sha256 is not None and actual_action_sha256 != door_action_sha256)
            or abs(og.sim.get_sim_step_dt() - DT) > 1e-8
            or abs(og.sim.get_physics_dt() - 1./120) > 1e-8):
        raise ValueError("native source, action or 30/120 Hz runtime identity changed")
    record["certified_sources"] = dict(episode=8180, seed=42,
        door_capture_job=door_spec["certificate"]["job"],
        door_capture_sha256=door_spec["certificate"]["sha256"],
        door_snapshot_sha256=door_entry["state_sha256"],
        bag_certificate=bag_spec["certificate"],
        bag_certificate_sha256=bag_spec["certificate_sha256"],
        bag_snapshot_sha256=bag_entry["state_sha256"],
        raw_sha256=door_bundle["raw_request"]["raw_sha256"],
        action_sha256=actual_action_sha256,
        registry_sha256=door_registry, behavior_revision=spec["behavior_revision"])
    controllers = controller_packet(robot)
    if len(controllers["hold_positions"]) != 18 or len(controllers["names"]) != 28:
        raise ValueError("approved R1Pro hold actuator layout changed")
    drift_names = ("torso_joint1", "torso_joint2", "torso_joint4", "left_arm_joint4",
        "left_arm_joint5", "right_arm_joint4", "right_arm_joint5")
    missing_drift_names = sorted(set(drift_names) - set(controllers["names"]))
    if missing_drift_names:
        raise ValueError("native joint layout lacks required drift metrics: " + ", ".join(missing_drift_names))
    joint_specs = _joint_definitions(robot, controllers)
    if any(joint_specs[name]["kind"] != "revolute" for name in drift_names):
        raise ValueError("required Task40 drift joints are not all native revolute joints")
    class DoorStore(OfficialSceneStore):
        def snapshot_path(self, entry):
            path = self.root / entry["capture_filename"]
            if (path.parent != self.root or path.is_symlink()
                    or digest(path) != p1_recovery.SNAPSHOT
                    or entry.get("state_sha256") != p1_recovery.SNAPSHOT):
                raise ValueError("registered pre-door snapshot identity changed")
            return path

    door_store = DoorStore(door_resolved["root"], og.sim, env, robot, identity)
    bag_store = OfficialSceneStore(bag_resolved["root"] / "snapshots", og.sim, env, robot, identity)
    microwave = env.scene.object_registry("name", OBJECTS["microwave"])
    bag = env.scene.object_registry("name", OBJECTS["bag"])
    if microwave is None or bag is None:
        raise ValueError("registered Task40 microwave or bag missing")
    side, joints, directions = _get_relevant_joints(microwave)
    if side or len(joints) != 1 or list(directions) != [1]:
        raise ValueError("registered microwave hinge identity changed")
    doors = [link for link in microwave.links.values() if str(link.prim_path) == str(joints[0].body1)]
    fingers = tuple(robot.finger_links["right"])
    if len(doors) != 1 or len(fingers) != 2:
        raise ValueError("right fingertip/door-link contact pair unresolved")
    door = doors[0]
    settings = door_bundle["settings"]

    # Find the first certified fingertip-to-door contact on the original raw action.
    record.update(phase="door_contact_discovery")
    write(output, {k:v for k,v in record.items() if not k.startswith("_")})
    _restore(door_store, env, door_entry, settings)
    contact_prefix = None
    for count in range(1, DOOR_END - DOOR_BEGIN + 1):
        _replay(env, actions, DOOR_BEGIN + count - 1, 1, record)
        matched = paired_door_speed.door_contact_state(RigidContactAPI, env.scene.idx, fingers, door)
        if matched is True and _door_grasp(robot, microwave).get("right") == "true":
            contact_prefix = count
            break
    if contact_prefix is None:
        raise ValueError("original Task40 source did not yield a verified right-arm door grasp and contact")
    record["door_contact_source_prefix_steps"] = contact_prefix
    write(output, {k:v for k,v in record.items() if not k.startswith("_")})

    trace_path = output.parent / "task40-in-situ-hold-trace.jsonl"
    record["trace_file"] = trace_path.name
    condition_specs = {
        "no_non_ground_contact": (door_store, door_entry, 0, "none"),
        "right_fingertip_door_contact": (door_store, door_entry, contact_prefix, "door"),
        "bag_held_off_support": (bag_store, bag_entry, BAG_END - BAG_BEGIN, "bag"),
    }
    count_starts = {key: [] for key in condition_specs}
    with trace_path.open("x", buffering=1) as trace:
        for scenario, (store, entry, replay_count, kind) in condition_specs.items():
            record["phase"] = scenario
            starts = []
            scenario_rows = {}
            for method in METHODS:
                proof = _restore(store, env, entry, settings if kind != "bag" else bag_resolved["bundle"]["settings"])
                if replay_count:
                    source_start = DOOR_BEGIN if kind == "door" else BAG_BEGIN
                    _replay(env, actions, source_start, replay_count, record)
                start_action = (DOOR_BEGIN if kind == "none" else
                    DOOR_BEGIN + replay_count - 1 if kind == "door" else BAG_END - 1)
                start = None
                try:
                    obs = physical_observation(env, 0)
                    contact = paired_door_speed.door_contact_state(RigidContactAPI, env.scene.idx, fingers, door)
                    door_grasp = _door_grasp(robot, microwave)
                    drive = _drives(robot)
                    controller_state = _observable_controller_state(robot, controllers)
                    grip = actions[start_action][[14, 22]].detach().cpu().tolist()
                    live_grasp = constraint_packet(og.sim.stage, robot, bag)
                    if kind == "none":
                        if (obs["truth"].get("held") is not False or
                                obs["truth"].get("grasp_unknown") is not False or
                                obs["truth"].get("open") is not False or
                                obs["truth"].get("on_bar") is not True):
                            raise ValueError("pre-door condition is not verified free of non-ground contact")
                    elif kind == "door" and (contact is not True or door_grasp.get("right") != "true"):
                        raise ValueError("replayed door start lacks right-arm assisted grasp and fingertip contact")
                    elif kind == "bag":
                        live_grasp = _held_state(__import__("benchmarks.b1k2026.simulation.task40_load_readback",
                            fromlist=["constraint_packet", "verify_grasp"]), og.sim, robot, bag, obs)
                    start = _pose_sample(robot, obs, contact, door_grasp, microwave, drive,
                        controller_state, grip, live_grasp)
                    start["grasp"] = (True if kind == "bag" else
                        {"true": True, "false": False}.get(door_grasp.get("right")) if kind == "door" else
                        False if obs["truth"].get("grasp_unknown") is False and obs["truth"].get("held") is False else None)
                except (KeyError, TypeError, ValueError, IndexError) as exc:
                    reason = str(exc) or type(exc).__name__
                    unobserved = [reason] if any(token in reason.lower() for token in
                        ("unobserved", "missing", "nonfinite", "unavailable")) else []
                    count_starts[scenario].append(dict(method=method, passed=False,
                        error=reason, unobserved_fields=unobserved, start_state=start))
                    record["start_checks"][scenario] = count_starts[scenario]
                    write(output, {k:v for k,v in record.items() if not k.startswith("_")})
                    raise
                try:
                    gate = validate_start_pair([*starts, start], scenario)
                except ValueError as exc:
                    reason = str(exc)
                    unobserved = [reason] if any(token in reason.lower() for token in
                        ("unobserved", "missing", "nonfinite", "unavailable")) else []
                    count_starts[scenario].append(dict(method=method, passed=False,
                        error=reason, unobserved_fields=unobserved, start_state=start,
                        initial_drive_target=start.get("initial_drive_target"),
                        initial_gripper_command=start.get("gripper_command"), start_action_index=start_action,
                        restore=proof))
                    record["start_checks"][scenario] = count_starts[scenario]
                    write(output, {k:v for k,v in record.items() if not k.startswith("_")})
                    raise
                starts.append(start)
                count_starts[scenario].append(dict(method=method, passed=True, pair_gate=gate,
                    start_state=start, initial_drive_target=drive["position_targets"],
                    initial_gripper_command=grip, start_action_index=start_action, restore=proof))
                record["start_checks"][scenario] = count_starts[scenario]
                write(output, {k:v for k,v in record.items() if not k.startswith("_")})
                rows, first_grasp_loss, first_door_contact_loss, first_door_grasp_loss, window_status = _hold_trial(env=env, robot=robot, bag=bag, sim=og.sim, actions=actions,
                    start_action=start_action, controllers=controllers, scenario=scenario,
                    method=method, initial=start, microwave=microwave, door=door,
                    fingers=fingers, record=record, trace=trace, hold_steps=hold_steps)
                drift_indices = [controllers["names"].index(name) for name in drift_names]
                scenario_rows[method] = dict(samples=len(rows)-1,
                    drift=joint_drift_summary(rows, drift_names, drift_indices, joint_specs),
                    final_q=rows[-1]["actual_q"], final_dq=rows[-1]["actual_dq"],
                    final_door_angle_rad=rows[-1]["door_angle_rad"],
                    final_bag_pose=rows[-1]["bag_pose"], first_grasp_loss_tick=first_grasp_loss,
                    first_door_contact_loss_tick=first_door_contact_loss,
                    first_door_grasp_loss_tick=first_door_grasp_loss,
                    measurement_validity=window_status)
                record["results"][scenario] = scenario_rows
                record["measurement_validity"].setdefault(scenario, {})[method] = window_status
                write(output, {k:v for k,v in record.items() if not k.startswith("_")})
            record["start_checks"][scenario] = count_starts[scenario]
            record["results"][scenario] = scenario_rows
            write(output, {k:v for k,v in record.items() if not k.startswith("_")})
    trace_sha = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    all_windows_valid = all(window.get("valid") is True
        for scenario in record["measurement_validity"].values() for window in scenario.values())
    record.update(phase="complete" if all_windows_valid else "complete_with_invalid_measurements",
        passed=all_windows_valid, execution_verified=True,
        control_strategy="native position targets only; no model or time integrator",
        trace_sha256=trace_sha, actual_trace_steps=len(METHODS) * len(condition_specs) * hold_steps,
        start_count_per_condition=1, additional_independent_starts=0,
        expansion_reason="only one certified native source state per requested condition is registered",
        joint_order=controllers["names"], joint_specs=joint_specs,
        base_zero_speed=True, gripper_command_paired=True,
        reason=None if all_windows_valid else "one or more interaction/contact measurement windows were unknown or invalid")
    record.pop("_output", None)
    write(output, record)
    return 0 if all_windows_valid else 1
