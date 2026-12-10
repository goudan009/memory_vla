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


