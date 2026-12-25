"""Lightweight CPU unit tests for stage_native RawEvaluator robot/camera settings."""
import json
from types import SimpleNamespace

import pytest

from benchmarks.b1k2026.evaluation.stage_job import execute_stage_plan
from benchmarks.b1k2026.evaluation.stage_native import (
    EVAL_BASE_LINK_MASS,
    EVAL_HEAD_HORIZONTAL_APERTURE,
    apply_robot_eval_settings,
    make_raw_evaluator_class,
    read_robot_eval_settings,
)
from test_b1k2026_stage_runner import FixtureBackend


class FakeSim:
    def __init__(self):
        self.playing = True
        self.events = []

    def stop(self):
        self.playing = False
        self.events.append("stop")

    def play(self):
        self.playing = True
        self.events.append("play")


class GuardedBaseLink:
    """Enforces OmniGibson's rule that mass writes require sim.stop()."""

    def __init__(self, sim, mass=47.63):
        self._sim = sim
        self._mass = mass

    @property
    def mass(self):
        return self._mass

    @mass.setter
    def mass(self, value):
        if self._sim.playing:
            raise RuntimeError("base_footprint_link.mass must be written while sim is stopped")
        self._mass = float(value)


class FakeHeadSensor:
    def __init__(self, horizontal_aperture=20.995):
        self.horizontal_aperture = float(horizontal_aperture)


class FakeBatchedEvaluator:
    """Minimal mirror of BatchedEvaluator.__init__ lifecycle."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.robot_name = None
        self.robot_eval_config = {}
        self.env = self.load_env(cfg.get("env_wrapper", {}))
        robot = self.env.robots[0][0]
        self.instance_eval_states = [
            SimpleNamespace(env_accessor=SimpleNamespace(robot=robot))
        ]
        self.robot_camera_names = {
            role: f"{robot.name}::{sensor}"
            for role, sensor in self.robot_eval_config["camera_sensor_names"].items()
        }
        self._apply_robot_eval_settings()

    def _apply_robot_eval_settings(self):
        raise AssertionError("RawEvaluator must apply settings via helper")


def _make_fake_env(sim, *, model="r1pro", initial_mass=47.63, initial_aperture=20.995):
    sensor_key = "robot_r1:zed_link:Camera:0"
    robot = SimpleNamespace(
        name="robot_r1",
        model=model,
        base_footprint_link=GuardedBaseLink(sim, mass=initial_mass),
        sensors={sensor_key: FakeHeadSensor(horizontal_aperture=initial_aperture)},
    )
    roles = {
        "head": sensor_key,
        "left_wrist": "robot_r1:left_realsense_link:Camera:0",
        "right_wrist": "robot_r1:right_realsense_link:Camera:0",
    }
    env = SimpleNamespace(robots=[[robot]])
    return env, robot, roles, sensor_key


@pytest.mark.parametrize("model_name", ["r1pro", "R1Pro", "r1"])
def test_raw_evaluator_applies_head_aperture_and_base_mass(model_name):
    sim = FakeSim()
    env, robot, roles, sensor_key = _make_fake_env(sim, model=model_name)

    RawEvaluator = make_raw_evaluator_class(
        FakeBatchedEvaluator,
        env=env,
        robot=robot,
        roles=roles,
        sim=sim,
    )
    evaluator = RawEvaluator({"env_wrapper": {}})

    assert sim.events == ["stop", "play"]
    assert sim.playing is True
    assert robot.base_footprint_link.mass == pytest.approx(EVAL_BASE_LINK_MASS)
    assert robot.sensors[sensor_key].horizontal_aperture == pytest.approx(EVAL_HEAD_HORIZONTAL_APERTURE)
    assert evaluator.robot_eval_settings["base_footprint_link_mass"] == pytest.approx(250.0)
    assert evaluator.robot_eval_settings["head_horizontal_aperture"] == pytest.approx(40.0)
    assert evaluator.robot_eval_settings["head_camera_sensor"] == sensor_key
    assert evaluator.load_metrics(None) == []

    live = read_robot_eval_settings(robot, sensor_key)
    assert live == dict(
        head_camera_sensor=sensor_key,
        head_horizontal_aperture=40.0,
        base_footprint_link_mass=250.0,
    )


def test_apply_robot_eval_settings_fails_loud_when_head_sensor_missing():
    sim = FakeSim()
    env, robot, roles, sensor_key = _make_fake_env(sim)
    del robot.sensors[sensor_key]

    RawEvaluator = make_raw_evaluator_class(
        FakeBatchedEvaluator,
        env=env,
        robot=robot,
        roles=roles,
        sim=sim,
    )
    with pytest.raises(ValueError, match="head camera sensor missing"):
        RawEvaluator({"env_wrapper": {}})
    # Even if head camera lookup fails after stop/play, sim must remain playing.
    assert sim.playing is True


def test_apply_robot_eval_settings_detects_ignored_write():
    sim = FakeSim()
    env, robot, roles, sensor_key = _make_fake_env(sim)

    class StickySensor:
        @property
        def horizontal_aperture(self):
            return 20.995

        @horizontal_aperture.setter
        def horizontal_aperture(self, _value):
            pass

    robot.sensors[sensor_key] = StickySensor()
    evaluator = SimpleNamespace(
        instance_eval_states=[SimpleNamespace(env_accessor=SimpleNamespace(robot=robot))],
        robot_camera_names={"head": f"robot_r1::{sensor_key}"},
    )
    with pytest.raises(ValueError, match="horizontal_aperture mismatch"):
        apply_robot_eval_settings(evaluator, sim)


def test_stage_job_records_robot_eval_settings_metadata(tmp_path):
    plan = dict(
        protocol="diagnostic-stage-v1",
        units=[
            dict(
                unit_id="u1-attempt1-seed42",
                source_episode_id=8180,
                state_ref="native-state:bound",
                execution="independent",
                stages=[dict(stage_id="a", occurrence_id="a", goal_ref="a", prompt="task")],
                budgets={"a": 4},
                hold_steps=1,
                seed=42,
                attempt=1,
            )
        ],
    )
    extra = dict(
        head_horizontal_aperture=40.0,
        base_footprint_link_mass=250.0,
        robot_eval_settings=dict(
            head_camera_sensor="robot_r1:zed_link:Camera:0",
            head_horizontal_aperture=40.0,
            base_footprint_link_mass=250.0,
        ),
    )
    summary = execute_stage_plan(
        tmp_path,
        plan,
        FixtureBackend({"a": 2}),
        initialize_unit=lambda _: None,
        finalize_unit=lambda _: None,
        record_extra=lambda _unit: extra,
    )
    assert summary["remaining_units"] == 0
    payload = json.loads((tmp_path / "stage_diagnostics.json").read_text())
    record = payload["records"][0]
    assert record["head_horizontal_aperture"] == pytest.approx(40.0)
    assert record["base_footprint_link_mass"] == pytest.approx(250.0)
    assert record["robot_eval_settings"]["head_horizontal_aperture"] == pytest.approx(40.0)
    assert record["robot_eval_settings"]["base_footprint_link_mass"] == pytest.approx(250.0)
