"""Contracts for the native Task40 in-situ position-hold diagnostic."""

import importlib
import pytest

from workbench.mcp.job_control import _in_situ_hold_budget_matches, _request_config
from workbench.mcp.workbench_client import WorkbenchError


MODE = "task40_in_situ_hold_v1"
REQUEST = {
    "kind": "b1k2026_stage_restore",
    "mode": MODE,
    "episode": 8180,
    "capture_job": "20261201-001920-c8eb0e81",
    "seed": 42,
    "gpu": 0,
    "notes": "Task40 position-hold A/B/C diagnostic",
}


def test_fixed_task40_hold_request_is_accepted_by_native_validation():
    actual = _request_config(
        "benchmark", {**REQUEST, "benchmark": "b1k2026", "device": "local"}
    )
    assert actual == REQUEST


@pytest.mark.parametrize("hold_steps,expected_actions", [(120, 4185), (300, 5805)])
def test_explicit_supported_hold_budgets_are_preview_bound(hold_steps, expected_actions):
    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")

    request = _request_config("benchmark", {**REQUEST, "hold_steps": hold_steps,
        "benchmark": "b1k2026", "device": "local"})

    assert request["hold_steps"] == hold_steps
    assert adapter.max_action_budget(hold_steps) == expected_actions
    assert _in_situ_hold_budget_matches(
        {"hold_steps": hold_steps}, {"hold_steps": hold_steps}, {"max_actions": expected_actions})
    assert not _in_situ_hold_budget_matches(
        {"hold_steps": hold_steps}, {"hold_steps": 120 if hold_steps == 300 else 300},
        {"max_actions": expected_actions})


@pytest.mark.parametrize("hold_steps", [0, 119, 121, 299, 301, True])
def test_unregistered_hold_budget_is_rejected(hold_steps):
    with pytest.raises(WorkbenchError):
        _request_config("benchmark", {**REQUEST, "hold_steps": hold_steps,
            "benchmark": "b1k2026", "device": "local"})


@pytest.mark.parametrize(
    "changes",
    [
        {"episode": 8181},
        {"seed": 43},
        {"capture_job": "20261201-001920-c8eb0e82"},
        {"gpu": 2},
        {"notes": " "},
    ],
)
def test_fixed_task40_hold_request_rejects_identity_or_resource_changes(changes):
    with pytest.raises(WorkbenchError):
        _request_config(
            "benchmark",
            {**REQUEST, **changes, "benchmark": "b1k2026", "device": "local"},
        )


def test_each_controller_uses_its_declared_position_source():
    name = "benchmarks.b1k2026.simulation.task40_in_situ_hold"
    assert importlib.util.find_spec(name) is not None
    adapter = importlib.import_module(name)
    initial_q = [1.0, 2.0, 3.0]
    measured_q = [1.1, 2.1, 3.1]
    previous_target = [0.9, 1.9, 2.9]

    assert adapter.position_target("A", initial_q, measured_q, previous_target) == initial_q
    assert adapter.position_target("B", initial_q, measured_q, previous_target) == measured_q
    assert adapter.position_target("C", initial_q, measured_q, previous_target) == previous_target


def test_feedback_target_tracks_each_measured_step_while_locked_targets_do_not():
    name = "benchmarks.b1k2026.simulation.task40_in_situ_hold"
    if importlib.util.find_spec(name) is None:
        pytest.fail("in-situ hold adapter is missing")
    adapter = importlib.import_module(name)
    initial_q = [1.0, 2.0]
    previous_target = [0.9, 1.9]
    q_step_1 = [1.1, 2.1]
    q_step_2 = [1.2, 2.2]

    assert adapter.position_target("B", initial_q, q_step_1, previous_target) == q_step_1
    assert adapter.position_target("B", initial_q, q_step_2, previous_target) == q_step_2
    assert adapter.position_target("A", initial_q, q_step_2, previous_target) == initial_q
    assert adapter.position_target("C", initial_q, q_step_2, previous_target) == previous_target


@pytest.mark.parametrize("method", ["unknown", "a", "D"])
def test_controller_policy_rejects_unregistered_method_names(method):
    name = "benchmarks.b1k2026.simulation.task40_in_situ_hold"
    if importlib.util.find_spec(name) is None:
        pytest.fail("in-situ hold adapter is missing")
    adapter = importlib.import_module(name)
    with pytest.raises(ValueError):
        adapter.position_target(method, [1.0], [1.1], [0.9])


def test_controller_policy_rejects_mismatched_or_nonfinite_joint_vectors():
    name = "benchmarks.b1k2026.simulation.task40_in_situ_hold"
    if importlib.util.find_spec(name) is None:
        pytest.fail("in-situ hold adapter is missing")
    adapter = importlib.import_module(name)
    with pytest.raises(ValueError):
        adapter.position_target("A", [1.0, 2.0], [1.1], [0.9, 1.9])
    with pytest.raises(ValueError):
        adapter.position_target("B", [1.0], [float("nan")], [0.9])


def test_native_restore_dispatch_routes_to_the_fixed_in_situ_adapter():
    from benchmarks.b1k2026.simulation import restore_probe, restore_workbench

    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    assert restore_probe.restore_adapter(MODE, {})[0] is adapter.run
    assert restore_workbench._PREPARERS[MODE] == ("task40_in_situ_hold", "prepare", ())


def test_joint_drift_summary_separates_peak_excursion_from_late_rate():
    name = "benchmarks.b1k2026.simulation.task40_in_situ_hold"
    adapter = importlib.import_module(name)
    rows = []
    for tick in range(121):
        q = [0.0, 0.0, 0.0, 0.0, 0.0]
        if tick == 20:
            q[0] = 0.08  # transient that returns to the starting angle
        if tick >= 90:
            q[4] = (tick - 90) * 0.001  # sustained 0.03 rad/s over final second
        rows.append({"actual_q": q})

    names = ["torso_joint1", "torso_joint2", "torso_joint4", "left_arm_joint5", "right_arm_joint5"]
    specs = {name: {"kind": "revolute", "continuous": False} for name in names}
    result = adapter.joint_drift_summary(rows, names, [0, 1, 2, 3, 4], specs)

    assert result["torso_joint1"]["max_abs_offset_rad"] == pytest.approx(0.08)
    assert result["torso_joint1"]["net_offset_rad"] == pytest.approx(0.0)
    assert result["torso_joint1"]["late_30_rate_rad_s"] == pytest.approx(0.0)
    assert result["right_arm_joint5"]["late_30_rate_rad_s"] == pytest.approx(0.03)


def _pair_start():
    tcp = {arm: {"position_m": [0.0, 0.0, 0.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
        for arm in ("left", "right")}
    groups = {name: {"mode": "velocity" if name == "base" else "position",
        "action": [i, i + 1, i + 2], "dofs": [i, i + 1, i + 2],
        "kp": "not_applicable" if name == "base" else [10.0] * 3,
        "kd": [1.0] * 3, "use_delta_commands": False}
        for i, name in enumerate(("base", "trunk", "arm_left", "arm_right", "gripper_left", "gripper_right"))}
    return {"actual_q": [0.0] * 28, "actual_dq": [0.0] * 28,
        "initial_drive_target": [0.0] * 28, "initial_drive_velocity": [0.0] * 28,
        "controller_state": {"joint_names": [f"j{i}" for i in range(28)], "groups": groups},
        "gripper_command": [0.2, 0.3], "robot_pose": {"position": [0.0, 0.0, 0.0],
            "quaternion": [0.0, 0.0, 0.0, 1.0]}, "tcp_world": tcp,
        "bag_pose": {"position": [1.0, 2.0, 3.0], "quaternion": [0.0, 0.0, 0.0, 1.0]},
        "door_angle_rad": 0.1, "door_link_contact": False,
        "door_grasp": {"left": "false", "right": "false"},
        "live_grasp": {"left": None, "right": None},
        "contact": {"available": True, "pairs": [{"kind": "ground"}]},
        "truth": {"held": False, "grasp_unknown": False, "on_bar": True, "open": False}}


def test_pair_gate_rejects_drive_target_or_gripper_mismatch():
    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    starts = [_pair_start(), _pair_start(), _pair_start()]
    starts[1]["initial_drive_target"][4] = 0.01
    with pytest.raises(ValueError, match="initial_drive_target"):
        adapter.validate_start_pair(starts, "no_non_ground_contact")


def test_pair_gate_accepts_native_velocity_controller_without_position_gain(monkeypatch):
    import sys
    from types import SimpleNamespace

    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    monkeypatch.setitem(sys.modules, "omnigibson.controllers", SimpleNamespace(
        ControllerView=SimpleNamespace(get_use_delta_commands=lambda key: False)))
    start = _pair_start()
    groups = {
        key: dict(group_key=key, mode=value["mode"], action=value["action"], dofs=value["dofs"],
                  isaac_kp=None if key == "base" else [10.0] * len(value["dofs"]),
                  isaac_kd=[1.0] * len(value["dofs"]))
        for key, value in start["controller_state"]["groups"].items()
    }
    packet = dict(names=start["controller_state"]["joint_names"], groups=groups)
    start["controller_state"] = adapter._observable_controller_state(None, packet)
    assert start["controller_state"]["groups"]["base"]["kp"] == "not_applicable"
    assert adapter.validate_start_pair([start, start], "no_non_ground_contact")["passed"]

    groups["trunk"]["isaac_kp"] = None
    with pytest.raises(ValueError, match=r"trunk\.kp"):
        adapter._observable_controller_state(None, packet)

    starts = [_pair_start(), _pair_start(), _pair_start()]
    starts[2]["gripper_command"][1] += 0.01
    with pytest.raises(ValueError, match="gripper_command"):
        adapter.validate_start_pair(starts, "no_non_ground_contact")


@pytest.mark.parametrize("mutate,field", [
    (lambda x: x["actual_q"].__setitem__(5, 0.003), "actual_q"),
    (lambda x: x["actual_dq"].__setitem__(5, 0.03), "actual_dq"),
    (lambda x: x["initial_drive_velocity"].__setitem__(5, 0.0002), "initial_drive_velocity"),
    (lambda x: x["controller_state"]["groups"]["trunk"]["kp"].__setitem__(0, 10.000002),
        "controller_state"),
])
def test_pair_gate_rejects_joint_and_controller_state_outside_tolerance(mutate, field):
    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    starts = [_pair_start(), _pair_start()]
    mutate(starts[1])

    with pytest.raises(ValueError, match=field):
        adapter.validate_start_pair(starts, "no_non_ground_contact")


@pytest.mark.parametrize("scenario,change", [
    ("right_fingertip_door_contact", {"door_link_contact": True,
        "door_grasp": {"left": "false", "right": "true"}}),
    ("bag_held_off_support", {"truth": {"held": True, "grasp_unknown": False,
        "on_bar": False, "open": False}, "live_grasp": {"left": {
            "enabled": True, "target_bag": True}, "right": None}}),
])
def test_pair_gate_accepts_observed_registered_interaction_scenarios(scenario, change):
    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    starts = []
    for _ in range(3):
        start = _pair_start()
        start.update(change)
        starts.append(start)

    assert adapter.validate_start_pair(starts, scenario)["passed"] is True


@pytest.mark.parametrize("mutation", [
    lambda x: x.pop("controller_state"),
    lambda x: x["controller_state"]["groups"]["base"].update(kp=[0.0] * 3),
    lambda x: x["controller_state"]["groups"]["trunk"].update(kp="not_applicable"),
    lambda x: x["controller_state"]["groups"]["base"]["kd"].__setitem__(0, float("nan")),
    lambda x: x["actual_q"].__setitem__(2, float("nan")),
    lambda x: x["contact"].update(available=False),
    lambda x: x.pop("door_angle_rad"),
    lambda x: x.update(door_grasp={"left": "false", "right": "unknown"}),
])
def test_pair_gate_marks_missing_or_invalid_observation_unusable(mutation):
    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    starts = [_pair_start(), _pair_start(), _pair_start()]
    mutation(starts[1])

    with pytest.raises(ValueError):
        adapter.validate_start_pair(starts, "no_non_ground_contact")


def test_hold_step_plan_refreshes_only_feedback_targets_and_zeroes_base():
    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    initial, measured_1, measured_2 = [0.0, 1.0], [0.1, 1.1], [0.2, 1.2]
    old_target = [0.3, 1.3]
    drive = {"position_targets": [0.0] * 28, "velocity_targets": [0.4, 0.5, 0.6] + [0.0] * 25}
    grip = [0.25, -0.5]

    first = adapter.hold_step_plan("B", initial, measured_1, old_target, drive,
        [3, 4], [0, 1, 2], grip)
    second = adapter.hold_step_plan("B", initial, measured_2, old_target, drive,
        [3, 4], [0, 1, 2], grip)
    locked = adapter.hold_step_plan("A", initial, measured_2, old_target, drive,
        [3, 4], [0, 1, 2], grip)
    previous = adapter.hold_step_plan("C", initial, measured_2, old_target, drive,
        [3, 4], [0, 1, 2], grip)

    assert first["position_targets"][3:5] == measured_1
    assert second["position_targets"][3:5] == measured_2
    assert locked["position_targets"][3:5] == initial
    assert previous["position_targets"][3:5] == old_target
    assert second["velocity_targets"][:3] == [0.0, 0.0, 0.0]
    assert second["gripper_command"] == grip


@pytest.mark.parametrize("status,want", [(None, "unobserved"), (False, "lost"), (True, "held")])
def test_interaction_status_does_not_conflate_missing_with_confirmed_loss(status, want):
    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    assert adapter.interaction_status(status) == want


def test_joint_drift_uses_joint_definitions_and_preserves_continuous_turns():
    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    names = ["torso_joint1", "torso_joint2", "torso_joint4", "left_arm_joint4",
        "left_arm_joint5", "right_arm_joint4", "right_arm_joint5"]
    rows = [{"actual_q": [tick * 0.01, 0.0, 0.0, tick * 0.01, 0.0,
        ((tick * 0.5 + 3.141592653589793) % (2.0 * 3.141592653589793)) - 3.141592653589793,
        tick * 0.01]} for tick in range(31)]
    rows[12]["actual_q"][4] = 0.2  # transient arm J5 excursion returns to zero
    specs = {name: {"kind": "revolute", "continuous": i == 5}
        for i, name in enumerate(names)}

    result = adapter.joint_drift_summary(rows, names, list(range(7)), specs, dt=1.0)

    assert set(result) == set(names)
    assert result["right_arm_joint4"]["net_offset_rad"] == pytest.approx(15.0)
    assert result["right_arm_joint4"]["continuous_unwrapped"] is True
    assert result["left_arm_joint5"]["max_abs_offset_rad"] == pytest.approx(0.2)
    assert result["left_arm_joint5"]["net_offset_rad"] == pytest.approx(0.0)


def test_contact_and_grasp_windows_mark_unknown_invalid_but_lost_measured():
    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    rows = [
        {"contact": {"available": True, "pairs": []}, "grasp": True,
         "truth": {"held": True, "grasp_unknown": False, "on_bar": False}},
        {"contact": {"available": False, "pairs": []}, "grasp": None,
         "truth": {"held": True, "grasp_unknown": False, "on_bar": False}},
        {"contact": {"available": True, "pairs": []}, "grasp": False,
         "truth": {"held": False, "grasp_unknown": False, "on_bar": False}},
    ]

    result = adapter.interaction_window_status(rows, "bag_held_off_support")

    assert result["valid"] is False
    assert result["unknown_ticks"] == [2]
    assert result["confirmed_loss_ticks"] == [3]
    assert result["invalid_window_ticks"] == [2, 3]


def test_door_window_separates_unknown_from_confirmed_contact_and_grasp_loss():
    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    rows = [
        {"tick": 0, "contact": {"available": True, "pairs": []}, "grasp": True,
         "door_link_contact": True, "door_grasp": {"left": "false", "right": "true"}},
        {"tick": 1, "contact": {"available": False, "pairs": []}, "grasp": None,
         "door_link_contact": None, "door_grasp": {"left": "unknown", "right": "unknown"}},
        {"tick": 2, "contact": {"available": True, "pairs": []}, "grasp": False,
         "door_link_contact": False, "door_grasp": {"left": "false", "right": "false"}},
    ]

    result = adapter.interaction_window_status(rows, "right_fingertip_door_contact")

    assert result["unknown_ticks"] == [1]
    assert result["confirmed_contact_loss_ticks"] == [2]
    assert result["confirmed_grasp_loss_ticks"] == [2]
    assert result["invalid_window_ticks"] == [1, 2]


@pytest.mark.parametrize("hold_steps,expected_steps", [(120, 4185), (300, 5805)])
def test_prepare_binds_both_certified_conditions_to_one_raw_scene(monkeypatch, hold_steps, expected_steps):
    from benchmarks.b1k2026.simulation import p1_recovery, task40_load_gateway, task40_load_readback

    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    raw = {
        "source_episode_id": 8180,
        "raw_path": "/registered/task40.hdf5",
        "raw_sha256": "a" * 64,
        "raw_group": "data/demo_8180",
        "source_action_length": 3322,
    }
    identity = {"scene_sha256": "b" * 64, "controller_sha256": "c" * 64,
        "behavior_revision": "d" * 40, "registry_sha256": "e" * 64}
    door_spec = {
        "requests": {"requests": [raw]}, "seed": 42, "behavior_revision": "d" * 40,
        "registry_sha256": "e" * 64,
        "simulation_gpu_uuid": "GPU-registered", "gpu": 0,
        "certificate": {"job": REQUEST["capture_job"], "sha256": "f" * 64},
        "snapshot_sha256": "1" * 64, "behavior_root": "/registered/behavior",
        "python": "/registered/python", "source_sha256": {},
    }
    bag_spec = {
        "seed": 42, "episode": 8180, "behavior_revision": "d" * 40,
        "registry_sha256": "e" * 64, "identity": identity, "gpu_uuid": "GPU-registered",
        "certificate": "20261220-195216-a834b2ad", "certificate_sha256": "2" * 64,
        "snapshot_sha256": "3" * 64, "raw_sha256": raw["raw_sha256"],
        "action_sha256": "4" * 64, "source_sha256": {}, "readonly_project": "/registered",
    }
    gpu = {"index": 0, "name": "RTX 4090", "free_mb": 20000}
    plan = lambda spec: {"gpu": gpu, "ready": True, "required_free_mb": 16000,
        "source_files": [adapter.SOURCE], "stages": [{"spec": spec}]}
    monkeypatch.setattr(p1_recovery, "prepare", lambda manager, request: plan(door_spec))
    source = dict(raw, occurrence_id="skill_1", start_action_index=780, end_action_index_exclusive=1209)
    capture = {"raw_request": raw, "behavior_revision": "d" * 40,
        "entries": {"skill_1": {"state_sha256": "1" * 64, "source": source}}}
    monkeypatch.setattr(p1_recovery, "capture", lambda root, expected: ("e" * 64, {"bundle": capture}))
    certified = {"state_sha256": "5" * 64, "identity": identity.copy(),
        "source": dict(source, source_action_sha256="4" * 64)}
    resolved = {"certified": {"skill_1": {}}, "bundle": {"identity": identity, "raw_request": raw,
        "entries": {"skill_1": certified}}}
    monkeypatch.setattr(task40_load_readback, "load_frozen", lambda project, cert, sha: (resolved, {}))
    monkeypatch.setattr(task40_load_gateway, "prepare", lambda manager, request: plan(bag_spec))

    result = adapter.prepare(type("Manager", (), {"root": adapter.Path(__file__).resolve().parents[1]})(),
        {**REQUEST, "hold_steps": hold_steps})

    assert result["stages"][0]["steps"] == expected_steps == adapter.max_action_budget(hold_steps)
    assert result["stages"][0]["spec"]["hold_steps"] == hold_steps
    assert str(hold_steps) in result["stages"][0]["name"]
    assert result["stages"][0]["spec"]["door_source"] == dict(door_spec, identity=identity)
    assert result["stages"][0]["spec"]["bag_source"] == bag_spec
    assert result["config"]["research_denominator_eligible"] is False

    for change in ({"identity": None}, {"identity": dict(identity, scene_sha256="6" * 64)},
                   {"source": dict(source, source_action_sha256="7" * 64)},
                   {"source": dict(certified["source"], start_action_index=781)}):
        resolved["bundle"]["entries"]["skill_1"] = dict(certified, **change)
        with pytest.raises(ValueError, match="certified door"):
            adapter.prepare(type("Manager", (), {"root": adapter.Path(__file__).resolve().parents[1]})(),
                {**REQUEST, "hold_steps": hold_steps})


def test_prepare_rejects_bag_certificate_with_different_raw_source():
    adapter = importlib.import_module("benchmarks.b1k2026.simulation.task40_in_situ_hold")
    door = {"requests": {"requests": [{"source_episode_id": 8180, "raw_path": "x",
        "raw_sha256": "a" * 64, "raw_group": "g", "source_action_length": 3322}]},
        "seed": 42, "behavior_revision": "d" * 40, "registry_sha256": "e" * 64,
        "identity": {"id": "one"}, "simulation_gpu_uuid": "GPU-1"}
    bag = {"seed": 42, "behavior_revision": "d" * 40, "registry_sha256": "e" * 64,
        "identity": {"id": "one"}, "gpu_uuid": "GPU-1", "raw_sha256": "b" * 64,
        "action_sha256": "f" * 64}

    with pytest.raises(ValueError, match="same raw Task40 source"):
        adapter._compare_sources(door, bag)
