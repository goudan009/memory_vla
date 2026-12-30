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


@pytest.mark.parametrize('fault', [None, 'seed', 'budget', 'pose', 'contact_source','binding','process'])
def test_base_pose_worker_rechecks_frozen_request_before_native_import(tmp_path, monkeypatch, fault):
    from benchmarks.b1k2026.evaluation import stage_native as worker
    from benchmarks.b1k2026.evaluation import stage_bundle as bundle
    from benchmarks.b1k2026.evaluation.stage_runner import BASE_POSE_CAPTURE, BASE_POSE_CHECKPOINT
    from benchmarks.b1k2026.data.manifest import digest
    from pathlib import Path
    pose=dict(forward_m=.1,left_m=0.,yaw_deg=0.)
    selection=dict(execution='independent',stage_ids=['task040_8f4e844fcf43'])
    request=dict(task='make_microwave_popcorn',engineering_only=True,native_diagnostics=False,
        use_existing_policy=True,capture_job_id=BASE_POSE_CAPTURE,checkpoint_sha256=BASE_POSE_CHECKPOINT,
        stage_budget_steps=858,seed=42,rollouts=1,stage_base_pose=pose)
    plan=dict(stage_base_pose=pose,selection=selection,registry_sha256='registry',
        engineering_only=True,research_denominator_eligible=False,task_prompt='task',
        checkpoint_sha256=BASE_POSE_CHECKPOINT,bundle_job=BASE_POSE_CAPTURE,
        units=[dict(stage_base_pose=pose,seed=42,source_episode_id=8180,budgets={'door':858})],
        source_sha256={name:digest(worker.ROOT/name) for name in bundle.EXECUTION_SOURCES+bundle.BASE_POSE_SOURCES})
    if fault == 'seed': plan['units'][0]['seed']=43
    if fault == 'budget': plan['units'][0]['budgets']={'door':859}
    if fault == 'pose': plan['units'][0]['stage_base_pose']=dict(pose,yaw_deg=5.)
    if fault == 'contact_source': plan['source_sha256'].pop(bundle.BASE_POSE_SOURCES[0])
    from test_mcp_job_control import base_pose_policy_fixture
    from benchmarks.b1k2026.evaluation.stage_runner import base_pose_binding
    import benchmarks.b1k2026.evaluation.stage_runner as runner
    job=dict(stage_plan=plan,policy_identity=base_pose_policy_fixture(),research_denominator_eligible=False,
        checkpoint_sha256=BASE_POSE_CHECKPOINT,request=request)
    job['stage_base_pose_sha256']=base_pose_binding(job)
    (tmp_path/'job.json').write_text(json.dumps(job))
    spec=dict(stage_plan=plan,host='a100',port=5585,stage_base_pose_sha256=job['stage_base_pose_sha256'])
    if fault=='binding':spec['stage_base_pose_sha256']='a'*64
    def verify(*a):
        if fault=='process':raise ValueError('CPU changed process')
    monkeypatch.setattr(runner,'verify_base_pose_policy',verify)
    monkeypatch.setattr(bundle,'catalog_root',lambda root:tmp_path)
    monkeypatch.setattr(worker,'ROOT',Path(__file__).resolve().parents[1])
    from benchmarks.b1k2026.stages.registry import StageRegistry
    monkeypatch.setattr(StageRegistry,'load',lambda path:SimpleNamespace(sha256='registry'))
    def reached(*a,**kw): raise RuntimeError('CPU reached source loader, no simulator imported')
    monkeypatch.setattr(bundle,'load_plan_source',reached)
    expected='source loader' if fault is None else 'source binding' if fault == 'contact_source' else 'base pose disagrees'
    if fault=='binding':expected='preview binding changed'
    if fault=='process':expected='CPU changed process'
    with pytest.raises(RuntimeError if fault is None else ValueError,match=expected):
        worker.run(spec,tmp_path)


@pytest.mark.parametrize('remote',[False,True])
def test_base_pose_policy_registered_readback_and_terminal_changes(tmp_path,monkeypatch,remote):
    """Run actual verifier code against CPU-only inventory, no SSH/network/GPU."""
    from copy import deepcopy
    from contextlib import redirect_stdout
    import io
    import subprocess
    from test_mcp_job_control import base_pose_policy_fixture
    from benchmarks.b1k2026.evaluation.stage_runner import verify_base_pose_policy
    from benchmarks.b1k2026.evaluation.stage_native import base_pose_terminal_policy_metadata
    import benchmarks.b1k2026.inference.workbench as services
    import benchmarks.b1k2026.evaluation.runner as runner
    policy=base_pose_policy_fixture()
    if remote:
        policy['external_verifier']=dict(ssh_host='mock-only',source='/frozen-adapter',project=str(tmp_path))
    path=tmp_path/'outputs/shared/web_launch/native_inference_jobs.json'
    path.parent.mkdir(parents=True)
    row=dict(policy['external_process'],state='ready',serve_spec=deepcopy(policy),
             checkpoint_sha256=policy['checkpoint_sha256'],adapter_source='/frozen-adapter')
    monkeypatch.setattr(services,'process_ticks',lambda pid:456 if pid==123 else None)
    health=[]
    monkeypatch.setattr(runner,'_health',lambda *a,**k:health.append(True))
    if remote:
        def fake_ssh(args,**kwargs):
            assert args[:2]==['ssh','-o']
            try:
                stream=io.StringIO()
                with redirect_stdout(stream):
                    exec(compile(kwargs['input'],'<registered remote verifier CPU fixture>','exec'),{})
                return SimpleNamespace(returncode=0,stdout=stream.getvalue(),stderr='')
            except Exception as exc:
                return SimpleNamespace(returncode=1,stdout='',stderr=str(exc))
        monkeypatch.setattr(subprocess,'run',fake_ssh)
    path.write_text(json.dumps([row]))
    verify_base_pose_policy(policy,tmp_path)
    assert health==[True]
    assert base_pose_terminal_policy_metadata(policy,tmp_path)==dict(stage_base_pose_policy_verified=True)
    for key,value in (('control_mode','receeding_horizon'),('rtc',True),('execution_steps',4),
            ('adapter_source','/other'),('source',{'revision':'other'}),('language',{'mode':'other'}),
            ('checkpoint_sha256','a'*64),('port',5586),('host','other')):
        bad=deepcopy(row);bad['serve_spec'][key]=value
        path.write_text(json.dumps([bad]))
        with pytest.raises(ValueError):verify_base_pose_policy(policy,tmp_path)
        invalid=base_pose_terminal_policy_metadata(policy,tmp_path)
        assert invalid['valid'] is False and invalid['sequence_success'] is False
        assert invalid['stage_base_pose_policy_verified'] is False
    for key,value in (('pid',124),('start_ticks',457),('state','stopped')):
        bad=deepcopy(row);bad[key]=value
        path.write_text(json.dumps([bad]))
        with pytest.raises(ValueError):verify_base_pose_policy(policy,tmp_path)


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
