"""Opt-in RoboScope-inspired Isaac settings; canonical evaluator is unchanged.

Settings approach inspired by RoboScope #190 (upstream Apache-2.0).
"""
import argparse
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import sys

PROFILES = ("off", "roboscope_threads", "roboscope_threads_viewport")
READBACK_FILE = "isaac_performance_readback.json"
_THREAD_SETTINGS = {
    "physx_threads": ("/persistent/physics/numThreads", 2),
    "kit_threads": ("/plugins/carb.tasking.plugin/threadCount", 3),
    "tbb_threads": ("/plugins/omni.tbb.globalcontrol/maxThreadCount", 3),
}


def _settings_for(profile):
    if profile == "roboscope_threads_viewport":
        return dict(_THREAD_SETTINGS, render_rate_limited=("/app/runLoops/rendering_0/rateLimitEnabled", False))
    return _THREAD_SETTINGS


def _snapshot(profile, actual):
    failures = {}
    for name, (_, expected) in _settings_for(profile).items():
        value = actual[name]
        if value is None:
            failures[name] = "missing_or_unreadable"
        elif type(value) is not type(expected) or value != expected:
            failures[name] = "unexpected_value_or_type"
    return dict(actual=actual, failures=failures, passed=not failures)


def _actual_settings(profile):
    try:
        from carb.settings import get_settings

        settings = get_settings()
    except Exception:
        settings = None
    actual = {}
    for name, (key, _) in _settings_for(profile).items():
        try:
            value = settings.get(key) if settings is not None else None
        except Exception:
            value = None
        actual[name] = value[:64] if type(value) is str else value if type(value) in (int, bool) else None
    return actual


def load_performance_readback(output, profile, source_sha256):
    """Project the bounded native evidence onto the aggregate's fixed schema."""
    try:
        with (output / READBACK_FILE).open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            return None
        receipt = json.loads(raw)
        if receipt.get("profile") != profile or receipt.get("fast_evaluator_sha256") != source_sha256:
            return None
        result = dict(profile=profile, fast_evaluator_sha256=source_sha256)
        for phase in ("startup", "completion"):
            if phase == "completion" and phase not in receipt:
                break
            actual = receipt[phase]["actual"]
            if set(actual) != set(_settings_for(profile)) or any(
                value is not None and type(value) not in (int, bool, str) for value in actual.values()
            ):
                return None
            result[phase] = _snapshot(profile, actual)
        return result
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RecursionError):
        return None


def isaac_runtime_config(config, profile="off"):
    if profile == "off":
        return config
    if profile not in PROFILES or not isinstance(config, dict) or config.get("headless") is not True:
        raise ValueError("explicit headless Isaac performance profile required")
    tuned = dict(config)
    if "limit_cpu_threads" in tuned and (type(tuned["limit_cpu_threads"]) is not int or tuned["limit_cpu_threads"] != 3):
        raise ValueError("explicit Kit thread setting conflicts with profile")
    tuned["limit_cpu_threads"] = 3
    existing = tuned.get("extra_args", [])
    if not isinstance(existing, list) or not all(isinstance(x, str) for x in existing):
        raise ValueError("Isaac extra_args must be a sequence of strings")
    extra = list(existing)
    if any(arg.partition("=")[0] in {"--/plugins/carb.tasking.plugin/threadCount", "--/plugins/omni.tbb.globalcontrol/maxThreadCount"} for arg in extra):
        raise ValueError("explicit raw Kit thread setting conflicts with profile")
    overrides = {"--/persistent/physics/numThreads": "2"}
    if profile == "roboscope_threads_viewport":
        if "disable_viewport_updates" in tuned and tuned["disable_viewport_updates"] is not True:
            raise ValueError("explicit viewport setting conflicts with profile")
        tuned["disable_viewport_updates"] = True
        overrides["--/app/runLoops/rendering_0/rateLimitEnabled"] = "False"
    for key, value in overrides.items():
        option = f"{key}={value}"
        old = [arg for arg in extra if arg.partition("=")[0] == key]
        if old and old != [option]:
            raise ValueError(f"conflicting Isaac argument for {key}: {old}")
        if not old:
            extra.append(option)
    tuned["extra_args"] = extra
    return tuned


def install_performance_profile(evaluator_module, profile):
    if profile == "off":
        return
    if profile not in PROFILES:
        raise ValueError("unknown Isaac performance profile")
    original_configure = evaluator_module.configure_simulation_app
    if getattr(original_configure, "_performance_profile", None) is not None:
        raise RuntimeError("performance profile already installed")
    receipt = dict(profile=profile, fast_evaluator_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    output_path = None

    def readback(phase):
        snapshot = _snapshot(profile, _actual_settings(profile))
        receipt[phase] = snapshot
        temporary = output_path.with_suffix(".pending")
        temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output_path)
        if not snapshot["passed"]:
            raise RuntimeError(f"Isaac performance {phase} readback failed: {snapshot['failures']}")

    def finish():
        if not receipt.get("startup", {}).get("passed"):
            raise RuntimeError("Isaac performance startup readback missing or failed")
        readback("completion")

    @wraps(original_configure)
    def configure(output, *args, **kwargs):
        import isaacsim

        nonlocal output_path
        output_path = Path(output) / READBACK_FILE
        launch = isaacsim.SimulationApp

        @wraps(launch)
        def profiled(config=None, *app_args, **app_kwargs):
            result = launch(isaac_runtime_config(config, profile), *app_args, **app_kwargs)
            readback("startup")
            return result

        isaacsim.SimulationApp = profiled
        return original_configure(output, *args, **kwargs)

    configure._performance_profile = profile
    evaluator_module.configure_simulation_app = configure
    return finish


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--b1k2026-isaac-profile", choices=PROFILES, required=True)
    wrapper, other = parser.parse_known_args(sys.argv[1:])
    sys.argv[:] = [sys.argv[0], *other]
    from . import evaluator

    install_performance_profile(evaluator, wrapper.b1k2026_isaac_profile)
    evaluator.main()


if __name__ == "__main__":
    main()
