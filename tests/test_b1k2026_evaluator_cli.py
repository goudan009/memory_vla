"""Exercise the real evaluator's CLI without loading Isaac or a policy."""
import json
import sys
from types import SimpleNamespace

import pytest

from benchmarks.b1k2026.evaluation import evaluator, fast_evaluator
from benchmarks.b1k2026.evaluation.evaluator import parse_wrapper_args
from benchmarks.b1k2026.evaluation.full_scene_protocol import validate_paired_instance_seeds


def test_evaluator_cli_without_paired_seed_table():
    args, upstream = parse_wrapper_args(["--b1k2026-seed", "42", "--mode", "public_test"])
    assert args.b1k2026_seed == 42
    assert args.b1k2026_paired_instance_seeds is None
    assert upstream == ["--mode", "public_test"]


def test_evaluator_cli_with_paired_seed_table():
    mapping = {str(i): i + 100 for i in range(301, 311)}
    args, upstream = parse_wrapper_args(["--b1k2026-seed", "42",
        "--b1k2026-paired-instance-seeds", json.dumps(mapping),
        "--task-name", "make_microwave_popcorn"])
    assert validate_paired_instance_seeds(range(301, 311), args.b1k2026_paired_instance_seeds) == mapping
    assert upstream == ["--task-name", "make_microwave_popcorn"]


def test_evaluator_cli_rejects_malformed_seed_json():
    with pytest.raises(SystemExit):
        parse_wrapper_args(["--b1k2026-seed", "42",
                            "--b1k2026-paired-instance-seeds", "{broken"])


def test_paired_worker_uses_only_approved_first_ten_of_twenty_and_never_wraps():
    import pytest
    from benchmarks.b1k2026.evaluation.full_scene_protocol import (
        paired_task40_instances, paired_rollout_seed, rollout_instances)
    upstream = range(301,321)
    frozen = {str(n):760000+n for n in range(301,311)}
    selected, mapping = paired_task40_instances(upstream, frozen)
    allocated = [rollout_instances(selected,[301+worker],step,2,distinct=True)[0]
                 for worker in (0,1) for step in range(5)]
    assert sorted(allocated) == list(range(301,311)) and len(allocated)==len(set(allocated))
    assert paired_rollout_seed(rollout_instances(selected,[301],0,1,distinct=True),mapping)==760301
    assert [paired_rollout_seed([i],mapping) for i in allocated]==[760000+i for i in allocated]
    with pytest.raises(ValueError,match='cannot repeat'):
        rollout_instances(selected,[301],5,2,distinct=True)
    with pytest.raises(ValueError,match='native public instance order'):
        paired_task40_instances([302,301,*range(303,321)],frozen)
    with pytest.raises(ValueError,match='every public instance'):
        paired_task40_instances(upstream,{**frozen,'311':760311})
    assert rollout_instances(upstream,[301],10,1) == [311]  # Unpaired protocol unchanged.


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
