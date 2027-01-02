"""Dependency-free settings shared by the full Task40 client, service and workbench."""
GRIPPER = "task40_gripper_open_confirm_ticks"
K16 = "task40_k16_ack"
WB = "task40_wb_avoidance"
KEYS = (GRIPPER, K16, WB)


def controls(record):
    """Return both effective values for an opt-in; absence means the legacy path."""
    ticks = record.get(GRIPPER, 0)
    k16 = record.get(K16, False)
    if type(ticks) is not int or ticks not in (0, 2, 3):
        raise ValueError(f"{GRIPPER} must be 0, 2 or 3")
    if type(k16) is not bool:
        raise ValueError(f"{K16} must be a boolean")
    mode = record.get(WB, "off")
    if mode not in ("off", "v1"):
        raise ValueError(f"{WB} must be off or v1")
    if mode == "v1":
        return {GRIPPER: ticks, K16: k16, WB: mode}
    return {GRIPPER: ticks, K16: k16} if ticks or k16 else None


def server_controls(record):
    """Legacy wire identity: never require client geometry on the policy service."""
    return controls({k: record[k] for k in (GRIPPER, K16) if k in record})


def stage_k16_request(kind, record):
    """Translate only the public K16-alone switch on an independent stage.
    Full-task requests and legacy stage_chunk_ack callers keep their protocol.
    """
    if record.get(WB) == "off":
        record = {k: v for k,v in record.items() if k != WB}
    if record.get(WB) == "v1" and "stage_selection" in record:
        raise ValueError("whole-body avoidance is full-task only")
    scope = record.get("stage_selection")
    if (kind != "evaluation" or not isinstance(scope, dict) or scope.get("execution") != "independent"
            or record.get(K16) is not True):
        return record
    if controls(record)[GRIPPER] or "stage_chunk_ack" in record or "execution_steps" in record:
        raise ValueError("select only one independent stage K16 execution mode")
    return {**{k:v for k,v in record.items() if k not in KEYS},
            "stage_chunk_ack": True, "execution_steps": 16}


def validate_request(kind, record):
    selected = controls(record)
    if record.get(WB) == "v1" and (kind != "evaluation" or record.get("device","local") != "local"):
        raise ValueError("whole-body avoidance is a local evaluation-client setting")
    if selected is None:
        return None
    conflicts = {"stage_selection", "stage_chunk_ack", "gripper_te_mode", "action_mux",
                 "execution_steps", "recovery_mode", "stage_base_pose", "behavior_seed",
                 "visual_grounding", "residual_diagnostic", "kinematic_runtime", "resume_from",
                 "local_full_three", "benchmark_branch", "benchmark_commit"}
    if (record.get("task") != "make_microwave_popcorn" or conflicts.intersection(record)
            or record.get("method_family") == "ACT" or record.get("diagnostic_capture")
            or record.get("spatial_diagnostics")
            or record.get("language_mode", "task_description") != "task_description"):
        raise ValueError("full Task40 controls require an isolated original-task GR00T evaluation")
    if kind == "inference" and record.get("lifecycle", "temporary") != "temporary":
        raise ValueError("full Task40 controls require a temporary inference service")
    if kind == "evaluation" and (record.get("protocol") != "b1k2026_websocket"
            or record.get("model_role") != "self_trained" or record.get("engineering_only") is not True
            or record.get("use_existing_policy") is not True or record.get("native_diagnostics", False) is not False):
        raise ValueError("full Task40 controls require a ready engineering-only policy, native diagnostics off")
    return selected


def verify_service(spec, expected, *, stage_chunk=False):
    if stage_chunk:
        from .evaluation.stage_runner import validate_stage_chunk_service
        if expected is not None:
            raise ValueError("independent stage cannot also use full-task interventions")
        validate_stage_chunk_service(spec)
        return
    if server_controls(spec) != server_controls(expected or {}):
        raise ValueError("full Task40 policy/evaluation settings mismatch")
    if expected is None:
        return
    k16 = expected[K16]
    if (spec.get("task_name") != "make_microwave_popcorn" or spec.get("method") != "self_trained"
            or spec.get("rtc") is not False or spec.get("session_isolation") != "connection-v1"
            or (spec.get("language") or {}).get("mode") != "task_description"
            or not (spec.get("language") or {}).get("text_prompt")
            or (spec.get("checkpoint") or {}).get("physical_action_dim") != 23
            or (k16 and (spec.get("checkpoint") or {}).get("valid_action_steps") != 16)
            or (spec.get("control_mode"), spec.get("execution_steps")) !=
                (("receeding_horizon", 16) if k16 else ("temporal_ensemble", None))
            or any(spec.get(k) is not None for k in ("behavior_seed", "action_mux", "gripper_te_mode",
                       "stage_chunk_ack", "kinematic_runtime", "spatial_diagnostics", "residual_diagnostic",
                       "visual_grounding"))
            or (server_controls(expected) and spec.get("native_diagnostics_capability") is not None)):
        raise ValueError("full Task40 control service identity is incompatible")


def cli_flags(selected):
    if not selected:
        return []
    args = ["--task40-k16-ack"] if selected[K16] else []
    if selected[GRIPPER]:
        args.extend(["--task40-gripper-open-confirm-ticks", str(selected[GRIPPER])])
    if selected.get(WB) == "v1":
        args.extend(["--task40-wb-avoidance", "v1"])
    return args
