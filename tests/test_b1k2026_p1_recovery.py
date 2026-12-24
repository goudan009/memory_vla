"""P1 request, pose, timing and comparability contracts without simulator startup."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pytest

from benchmarks.b1k2026.data.manifest import digest
from benchmarks.b1k2026.evaluation import evaluator, fast_evaluator
from benchmarks.b1k2026.simulation import p1_recovery as p
from benchmarks.b1k2026.simulation import restore_probe, restore_workbench, single_arm_pilot
from workbench.mcp.job_control import _preview_digest, _request_config
from workbench.mcp.workbench_client import WorkbenchError


FAST_SOURCE = 'benchmarks/b1k2026/evaluation/fast_evaluator.py'
P1_REQUEST = dict(kind=restore_workbench.KIND, mode=p.MODE, gpu=0, seed=42,
                  episode=8180, capture_job=p.CAPTURE, notes='P1 CPU contract')


@pytest.fixture
def p1_plan(monkeypatch):
    revision = restore_workbench.B1K2026_BEHAVIOR_REVISION
    monkeypatch.setattr(single_arm_pilot, 'gpu_available', lambda *args, **kwargs: (
        {'index': 0, 'free_mb': 20000}, 'GPU-test'))
    monkeypatch.setattr(p, 'capture', lambda root: ('a' * 64, {'sha256': 'b' * 64, 'bundle': {
        'behavior_revision': revision, 'raw_request': {'source_episode_id': 8180}}}))
    monkeypatch.setattr(restore_workbench.B1K2026EvaluationMixin, '_v12_config', lambda: dict(
        behavior_root=p.ROOT, behavior_python=Path(sys.executable)))
    monkeypatch.setattr(restore_workbench.subprocess, 'check_output', lambda *args, **kwargs: revision)
    return lambda request: restore_workbench.prepare(SimpleNamespace(root=p.ROOT), request)


@pytest.mark.parametrize('profile', ['roboscope_threads', 'roboscope_threads_viewport'])
def test_p1_profile_only_extends_the_native_source_plan(p1_plan, profile):
    baseline = p1_plan(P1_REQUEST)
    assert _request_config('benchmark', P1_REQUEST) == P1_REQUEST
    request = dict(P1_REQUEST, isaac_performance_profile=profile)
    assert _request_config('benchmark', request) == request
    profiled = p1_plan(request)
    assert profiled['config'].pop('isaac_performance_profile') == profile
    assert profiled['source_files'].pop() == FAST_SOURCE
    spec = profiled['stages'][0]['spec']
    assert spec.pop('isaac_performance_profile') == profile
    assert spec['source_sha256'].pop(FAST_SOURCE) == digest(p.ROOT / FAST_SOURCE)
    assert spec['max_actions'] == 592
    assert profiled == baseline and p1_plan(P1_REQUEST) == baseline


@pytest.mark.parametrize('mode,profile', [
    (p.MODE, 'off'), (p.MODE, 'unknown'), (p.MODE, None),
    ('official_snapshot_smoke', 'roboscope_threads'),
])
def test_p1_profile_rejects_unregistered_mode_or_value(p1_plan, mode, profile):
    request = dict(P1_REQUEST, mode=mode, isaac_performance_profile=profile)
    with pytest.raises(WorkbenchError, match='registered opt-in'):
        _request_config('benchmark', request)
    with pytest.raises(ValueError, match='registered opt-in'):
        p1_plan(request)


def test_p1_profile_preview_binds_profile_frozen_source_and_runtime_identity(p1_plan):
    def pair(profile):
        request = dict(P1_REQUEST, isaac_performance_profile=profile)
        return request, p1_plan(request)

    request, plan = pair('roboscope_threads')
    first = _preview_digest('benchmark', request, {'plan': plan})
    assert first != _preview_digest('benchmark', *pair('roboscope_threads_viewport'))
    changed = deepcopy(plan)
    changed['stages'][0]['spec']['source_sha256'][FAST_SOURCE] = 'c' * 64
    assert first != _preview_digest('benchmark', request, changed)
    del changed['stages'][0]['spec']['source_sha256'][FAST_SOURCE]
    with pytest.raises(WorkbenchError, match='P1 preview'):
        _preview_digest('benchmark', request, changed)
    for key, value in [('isaac_performance_profile', 'roboscope_threads_viewport'),
                       ('max_actions', 591), ('seed', 43), ('gpu', 1)]:
        changed = deepcopy(plan)
        changed['stages'][0]['spec'][key] = value
        with pytest.raises(WorkbenchError, match='P1 preview'):
            _preview_digest('benchmark', request, changed)


@pytest.mark.parametrize('profile', [None, 'roboscope_threads'])
def test_p1_native_worker_uses_canonical_wrapper_with_optional_profile(
        p1_plan, profile, monkeypatch, tmp_path, capsys):
    request = dict(P1_REQUEST, isaac_performance_profile=profile) if profile else P1_REQUEST
    spec = p1_plan(request)['stages'][0]['spec']
    events = []
    isaac = SimpleNamespace(SimulationApp=lambda config: events.append(config))

    def configure(output):
        launch = isaac.SimulationApp

        def canonical(config):
            events.append('canonical')
            return launch(config)

        isaac.SimulationApp = canonical

    monkeypatch.setattr(evaluator, 'configure_simulation_app', configure)
    for name in ('preload_cffi', 'preload_numba', 'preload_transport'):
        monkeypatch.setattr(evaluator, name, lambda: None)
    og = SimpleNamespace(shutdown=lambda *, due_to_signal: events.append(('shutdown', due_to_signal)))
    modules = {'isaacsim': isaac, 'carb.settings': SimpleNamespace(get_settings=lambda: {}),
               'h5py': object(), 'torch': object(), 'omnigibson': og,
               'omnigibson.macros': SimpleNamespace(gm=SimpleNamespace())}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    def run(spec, output, write):
        isaac.SimulationApp({'headless': True})
        return 0

    monkeypatch.setattr(p, 'run', run)
    assert restore_probe.worker(spec, tmp_path / 'restore.json', p.MODE) == 0
    expected = {'headless': True}
    if profile:
        expected.update(limit_cpu_threads=3, extra_args=['--/persistent/physics/numThreads=2'])
    assert events == ['canonical', expected, ('shutdown', True)]
    assert ('ROBOSCOPE_ISAAC_PROFILE' in capsys.readouterr().out) == bool(profile)


@pytest.mark.parametrize('mode,source_sha', [(p.MODE, None), (p.MODE, '0' * 64),
                                           ('official_snapshot_smoke', digest(p.ROOT / FAST_SOURCE))])
def test_p1_worker_rejects_unbound_source_or_wrong_mode(mode, source_sha, tmp_path):
    spec = dict(isaac_performance_profile='roboscope_threads',
                source_sha256={FAST_SOURCE: source_sha} if source_sha else {})
    with pytest.raises(ValueError, match='source-bound P1'):
        restore_probe.worker(spec, tmp_path / 'restore.json', mode)


@pytest.mark.parametrize("profile", fast_evaluator.PROFILES)
def test_isaac_profile_changes_only_explicit_startup_settings(profile):
    config = {"headless": True, "renderer": "RaytracedLighting", "extra_args": ["--preserve"]}
    tuned = fast_evaluator.isaac_runtime_config(config, profile)
    expected = config.copy()
    if profile != "off":
        expected.update(limit_cpu_threads=3, extra_args=["--preserve", "--/persistent/physics/numThreads=2"])
    if profile == "roboscope_threads_viewport":
        expected["disable_viewport_updates"] = True
        expected["extra_args"].append("--/app/runLoops/rendering_0/rateLimitEnabled=False")
    assert tuned == expected
    assert (tuned is config) == (profile == "off")
    assert config["extra_args"] == ["--preserve"]
    assert fast_evaluator.isaac_runtime_config(tuned, profile) == tuned


@pytest.mark.parametrize("overrides", [
    {"headless": False},
    {"limit_cpu_threads": 3.0},
    {"disable_viewport_updates": False},
    {"extra_args": "--unstructured"},
    {"extra_args": ["--/persistent/physics/numThreads=4"]},
    {"extra_args": ["--/plugins/carb.tasking.plugin/threadCount=3"]},
    {"extra_args": ["--/plugins/omni.tbb.globalcontrol/maxThreadCount=3"]},
    {"extra_args": ["--/app/runLoops/rendering_0/rateLimitEnabled=True"]},
])
def test_isaac_profile_rejects_conflicts(overrides):
    with pytest.raises(ValueError):
        fast_evaluator.isaac_runtime_config({"headless": True, **overrides}, "roboscope_threads_viewport")


@pytest.mark.parametrize("profile", fast_evaluator.PROFILES)
def test_fast_evaluator_delegates_cli_and_preserves_wrapper_order(profile, monkeypatch, capsys):
    events = []
    app = object()
    config = {"headless": True}

    def launch(config, *, experience):
        events.append(("launch", config, experience))
        return app

    isaacsim = SimpleNamespace(SimulationApp=launch)
    settings = SimpleNamespace(get_settings=lambda: {
        "/persistent/physics/numThreads": 2,
        "/plugins/carb.tasking.plugin/threadCount": 3,
        "/app/runLoops/rendering_0/rateLimitEnabled": False,
    })

    def configure(output, startup_profile=None):
        events.append(("configure", output, startup_profile))
        inner = isaacsim.SimulationApp

        def canonical(config, **kwargs):
            events.append("canonical-before")
            result = inner(config, **kwargs)
            events.append("canonical-after")
            return result

        isaacsim.SimulationApp = canonical

    def native_main():
        events.append(tuple(sys.argv))
        evaluator.configure_simulation_app("output", startup_profile="timing")
        assert isaacsim.SimulationApp(config, experience="native.kit") is app

    monkeypatch.setitem(sys.modules, "isaacsim", isaacsim)
    monkeypatch.setitem(sys.modules, "carb.settings", settings)
    monkeypatch.setattr(evaluator, "configure_simulation_app", configure)
    monkeypatch.setattr(evaluator, "main", native_main)
    monkeypatch.setattr(sys, "argv", ["fast", "--b1k2026-isaac-profile", profile, "--mode", "public_test"])
    fast_evaluator.main()

    assert events == [
        ("fast", "--mode", "public_test"), ("configure", "output", "timing"),
        "canonical-before", ("launch", fast_evaluator.isaac_runtime_config(config, profile), "native.kit"),
        "canonical-after",
    ]
    stdout = capsys.readouterr().out
    if profile == "off":
        assert evaluator.configure_simulation_app is configure and stdout == ""
    else:
        prefix, payload = stdout.split(" ", 1)
        assert prefix == "ROBOSCOPE_ISAAC_PROFILE"
        assert json.loads(payload) == dict(profile=profile, physx_threads=2, kit_threads=3, render_rate_limited=False)


def test_fast_evaluator_requires_explicit_profile(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["fast", "--mode", "public_test"])
    with pytest.raises(SystemExit) as exc:
        fast_evaluator.main()
    assert exc.value.code == 2


class PilotTests(unittest.TestCase):
    def test_frozen_request(self):
        r = dict(kind='b1k2026_stage_restore',mode=p.MODE,seed=42,gpu=0,
                 episode=8180,capture_job=p.CAPTURE,notes='两构型恢复')
        p.validate(r)
        for changes in [dict(episode=8000),dict(gpu=False),dict(seed=0),dict(capture_job='x'),
                        dict(notes=' '),dict(max_steps=50)]:
            with self.assertRaises(ValueError):
                p.validate(dict(r,**changes))
        self.assertEqual(p.MAX_STEPS,592)

    def test_two_hands_and_quaternion_sign(self):
        a = np.zeros((2,7))
        a[:,6] = 1.
        b = -a
        b[0,1] = .02
        b[1,5:] = np.sin(.1),np.cos(.1)
        dist,angle = p.errors(a,b)
        self.assertAlmostEqual(dist,.02)
        self.assertAlmostEqual(angle,.2)

    def test_control_pulse_not_a_state_edit(self):
        cmd = np.arange(23.)
        q = np.arange(21.)/100
        for t in range(p.LENGTH):
            np.testing.assert_array_equal(cmd,p.intervene(cmd,t,False,q))
            trial = p.intervene(cmd,t,True,q)
            np.testing.assert_array_equal(trial[:15],cmd[:15])
            self.assertEqual(trial[22],cmd[22])
            np.testing.assert_array_equal(trial[15:22],q[14:] if 8<=t<16 else cmd[15:22])
        np.testing.assert_array_equal(cmd,np.arange(23.))

    def test_timing_and_ineffective_perturbation(self):
        rows = [(0.,0.)]*p.LENGTH
        zero = p.summarize(rows)
        self.assertTrue(zero['nominal_ok'])
        self.assertIsNone(zero['recovery_ticks'])
        rows[15:18] = [(.03,.04)]*3
        self.assertEqual(p.summarize(rows)['recovery_ticks'],3)
        rows[-1] = (.045,.02)
        self.assertIsNone(p.summarize(rows)['recovery_ticks'])

    def test_no_motion_or_changing_grasp_excluded(self):
        poses = np.zeros((p.RECORD+1,2,7))
        actions = np.ones((p.RECORD,23))
        with self.assertRaises(ValueError):
            p.choose_window(poses,actions)
        poses[34,1,1] = .1
        self.assertEqual(p.choose_window(poses,actions),18)
        actions[:,22] = -1
        with self.assertRaises(ValueError):
            p.choose_window(poses,actions)

    def test_alt_has_same_two_tcp_poses(self):
        # Analytic redundant model. Last axis can move while both hands track.
        class Model:
            velocity = np.ones(18)
            lower = -np.ones(18)
            upper = np.ones(18)
            base_cap = np.array([.75,.75,1.])

            def fk(self, q):
                J = np.eye(12,21,k=3)
                return (np.stack([q[3:6],q[9:12]]),
                        np.stack([np.eye(3)]*2), J)
        model = Model()
        trajectory = np.zeros((41,21))
        trajectory[:,9] = np.linspace(0.,.1,41)
        candidate = p.alternative(model,trajectory)
        self.assertGreater(np.linalg.norm(candidate[0,-7:]),.045)
        for q,r in zip(candidate,trajectory):
            self.assertLess(np.linalg.norm(p.relative_error(model.fk(q),model.fk(r))),1.e-6)
        cmd = p.drive(model,trajectory[0],candidate[-1])
        np.testing.assert_array_equal(cmd[[14,22]],[1.,1.])
        self.assertLessEqual(np.max(abs(cmd[15:22])),p.DT)


if __name__=='__main__':
    unittest.main()
