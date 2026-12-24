"""Opt-in RoboScope-inspired Isaac settings; canonical evaluator is unchanged.

Settings approach inspired by RoboScope #190 (upstream Apache-2.0).
"""
import argparse
from functools import wraps
import json
import sys

PROFILES = ("off", "roboscope_threads", "roboscope_threads_viewport")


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

    @wraps(original_configure)
    def configure(*args, **kwargs):
        import isaacsim

        launch = isaacsim.SimulationApp

        @wraps(launch)
        def profiled(config=None, *app_args, **app_kwargs):
            result = launch(isaac_runtime_config(config, profile), *app_args, **app_kwargs)
            from carb.settings import get_settings

            settings = get_settings()
            print("ROBOSCOPE_ISAAC_PROFILE " + json.dumps({
                "profile": profile,
                "physx_threads": settings.get("/persistent/physics/numThreads"),
                "kit_threads": settings.get("/plugins/carb.tasking.plugin/threadCount"),
                "render_rate_limited": settings.get("/app/runLoops/rendering_0/rateLimitEnabled"),
            }), flush=True)
            return result

        isaacsim.SimulationApp = profiled
        return original_configure(*args, **kwargs)

    configure._performance_profile = profile
    evaluator_module.configure_simulation_app = configure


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
