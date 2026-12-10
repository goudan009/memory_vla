"""Dependency-free native diagnostic sampling contract."""
SCHEMA = "native-inference-diagnostics-v1"
CAPABILITY = SCHEMA
MAX_SAMPLES = 32

def config(value):
    if value is None or value is False:
        return None
    if not isinstance(value, dict) or not {"stride","max_samples"} <= set(value) <= {"stride","max_samples","action_sensitivity"}:
        raise ValueError("native_diagnostics requires stride and max_samples")
    if type(value["stride"]) is not int or not 1 <= value["stride"] <= 10000:
        raise ValueError("diagnostic stride must be 1–10000 control steps")
    if type(value["max_samples"]) is not int or not 1 <= value["max_samples"] <= MAX_SAMPLES:
        raise ValueError("diagnostic max_samples must be 1–32 per episode")
    if "action_sensitivity" in value and value["action_sensitivity"] is not True:
        raise ValueError("action_sensitivity must be explicitly true or omitted")
    return dict(value)



# Default routine research profile, using the existing v1 wire protocol.
# A 32-sample episode can hold at most 31 intervals after the initial frame.
# Stage jobs favour finer temporal resolution; full tasks favour coverage.
def routine_config(*, stage=False, horizon=None):
    import math
    stride=30 if stage else 120
    if type(horizon) is int and horizon>0:
        # Round upward to an existing control-step interval; no changes
        # to actions, timeouts or the native forward cadence.
        stride=max(stride,math.ceil(max(0,horizon-1)/31))
        stride=min(10000,math.ceil(stride/10)*10)
    return dict(stride=stride,max_samples=32)


def evaluation_config(request, serve, *, existing, stage=False, continuation=None):
    """New ordinary jobs capture by default; frozen jobs retain exact policy.

    Legacy explicitly isolated observers are mutually exclusive. An ordinary
    old service is not silently treated as diagnostics-enabled.
    """
    special=any(serve.get(k) for k in ("spatial_diagnostics","residual_diagnostic","behavior_seed","visual_grounding")) or request.get("diagnostic_capture") is True
    if continuation is not None:
        selected=config(continuation.get("native_diagnostics"))
    else:
        selected=config(request.get("native_diagnostics",False if special else routine_config(stage=stage)))
    if selected and special:
        raise ValueError("do not combine native diagnostic sampling with isolated diagnostic services")
    if selected and existing and serve.get("native_diagnostics_capability")!=CAPABILITY:
        raise ValueError("常规科研评估需要支持 L2/L3 的新版推理服务；请重新启动同权重推理服务，或显式关闭诊断作为纯基线")
    return selected
