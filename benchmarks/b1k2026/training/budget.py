"""Separate the optimizer scheduler horizon from the actual execution limit."""


def execution_budget(plan, pause_target=None):
    horizon = plan.get("optimizer_steps")
    configured = (plan.get("schedule_resume") or {}).get("stop_after_step", plan.get("request", {}).get("stop_after_steps"))
    planned = min(horizon, configured) if type(configured) is int and configured > 0 and type(horizon) is int else horizon
    target = min(planned, pause_target) if type(pause_target) is int and pause_target > 0 and type(planned) is int else planned
    return dict(max_steps=target, planned_stop_steps=planned, scheduler_max_steps=horizon)
