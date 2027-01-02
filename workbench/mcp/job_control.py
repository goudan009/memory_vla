"""Bounded native B1K-2026 job control; no CloudCLI or shell execution."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePosixPath
from typing import Any

import httpx

try:
    from .workbench_client import (
        WorkbenchClient, WorkbenchError, _job_id, _jobs_from_payload,
        _normalise_training_job, _normalise_inference_job,
        _normalise_evaluation_job, _normalise_result,
    )
except ImportError:
    from workbench_client import (
        WorkbenchClient, WorkbenchError, _job_id, _jobs_from_payload,
        _normalise_training_job, _normalise_inference_job,
        _normalise_evaluation_job, _normalise_result,
    )

ROUTES = {"training": "/api/training", "inference": "/api/inference",
          "evaluation": "/api/launch", "benchmark": "/api/benchmarks"}
DEVICES = {"training": "a100", "inference": "a100", "evaluation": "local", "benchmark": "local"}
ALLOWED = {
    "training": set("""version run_id initiator notes engineering_only
        base_checkpoint base_sha256 data_manifest finetune gpu_index seed
        gradient_checkpointing minimum_free_mib pause_after_steps benchmark
        gpus microbatch effective_batch video_backend decode_only_used_frames
        training preflight_only accept_preflight formal_training_number
        stop_after_steps supersedes_run enqueue depends_on observation_stride
        sampling_phase data_preparation_workers data_prefetch_shards
        video_decode_threads stage_selection gpu_sharing_group performance_only
        sampling_mode kinematic_geometry geometry_acceptance checkpoint_steps
        calibration_decision paired_baseline whole_body_fk agent_plan device
        action_representation auto_resume_preflight auto_evaluation kinematic_visual action_normalization velocity_lookahead""".split()),
    "inference": set("""checkpoint gpu_index port source_dir python_path task
        language_mode spatial_diagnostics residual_diagnostic behavior_seed
        visual_grounding lifecycle execution_steps action_mux gripper_te_mode stage_chunk_ack task40_k16_ack task40_gripper_open_confirm_ticks benchmark device""".split()),
    "evaluation": set("""version protocol task instance rollouts seed gpu_index
        policy_host policy_port run_tag notes record_video wait_for_gpu attempt
        language_mode model_role checkpoint checkpoint_sha256 engineering_only
        benchmark use_existing_policy num_envs policy_endpoints instances environment_gpus
        video_steps_per_render engineering_smoke engineering_id
        diagnostic_capture native_diagnostics stage_selection stage_budget_steps door_condition capture_job_id recovery_mode execution_steps action_mux device benchmark_branch benchmark_commit paired_instance_seeds local_full_three environment_rollouts stage_gripper_intervention stage_base_pose navigation_observation_mode gripper_te_mode stage_chunk_ack task40_k16_ack task40_gripper_open_confirm_ticks task40_wb_avoidance""".split()),
}
# The official LeRobot ACT engineering baseline has an independent native
# contract. Never pass GR00T recipe/diagnostic fields to ACT or vice versa.
ACT_RUN_ID = re.compile(r"b1k2026__act__task40__engineering\d{3,}")
ACT_ALLOWED = {
    "training": set("""method_family version benchmark device task dataset checkpoint
        run_id initiator agent_plan notes enqueue steps batch_size num_workers
        video_backend learning_rate save_freq log_freq seed gpu_index""".split()),
    "inference": set("""method_family benchmark device checkpoint gpu_index port
        task lifecycle""".split()),
    "evaluation": set("""method_family version benchmark device protocol task
        instance rollouts seed gpu_index policy_host policy_port use_existing_policy
        video_steps_per_render record_video notes attempt model_role language_mode
        engineering_only checkpoint checkpoint_sha256""".split()),
}


def _is_act(row: dict[str, Any]) -> bool:
    spec = row.get("serve_spec")
    spec = spec if isinstance(spec, dict) else {}
    return (row.get("method_family") == "ACT" or row.get("version") == "ACT"
            or row.get("model_role") == "act" or row.get("method") == "act"
            or spec.get("method_family") == "ACT")


# Only registered native B1K diagnostics, not arbitrary benchmark commands.
BENCHMARK_KINDS = {"b1k2026_stage_restore", "b1k2026_action_diagnostic", "b1k2026_offline_diagnostic"}
BENCHMARK_ID = re.compile(r"\d{8}-\d{6}-[a-f0-9]{8}")
from benchmarks.b1k2026.simulation.runtime_pool import WARM_AA_MODE

RESTORE_FIELDS = set("""kind mode gpu notes episode max_actions certification capture_job
    expected_frame0_contract_sha256 frame0_prefix_reference
    phase seed max_steps snapshot_sha256 lock_mode attempt model port positive_job
    paired_job host unit_id checkpoint_sha256 observation_job frame stage_id offsets_cm clearance_m report_id split hold_steps
    mass_scale pair positive_job positive_sha256 allow_idle_blender allow_a3_concurrency isaac_performance_profile""".split())
PAIRED_DOOR_SPEED = "task40_paired_door_speed"
IN_SITU_HOLD = "task40_in_situ_hold_v1"
EXPERT_DOOR_SE3 = "task40_expert_door_se3"
EXPERT_DOOR_SE3_PROTOCOL = "task40-expert-door-se3-v1"
EXPERT_SE3_CANDIDATE = "task40_expert_se3_candidate"
EXPERT_SE3_CANDIDATE_PROTOCOL = "task40-expert-se3-candidate-v1"
EXPERT_RESTORE_MODES = (EXPERT_DOOR_SE3, EXPERT_SE3_CANDIDATE)
EXPERT_DOOR_SE3_REFERENCE = "2f19af96950a37d78785290cd6fa04ebb4de8940ff39a826c05e79982013aa09"
EXPERT_DOOR_SE3_FRAMES = (780, 1209)
RESTORE_MODES = {
    "p1_recovery", PAIRED_DOOR_SPEED, IN_SITU_HOLD, *EXPERT_RESTORE_MODES,
    "motion_tactile_replay", "task40_load_readback_v1",
    "control_scope_source", "control_scope_replay", "parameterized_stage_eval", "target_shift_v004", "grasp_follow_v007", "visual_pathway_v005", "single_arm_pilot", "behavior_earlier_policy",
    "behavior_earlier_positive", "behavior_policy_takeover", "behavior_train_readback",
    "native_spatial_capture", "native_geometry_capture", "both", "legacy_initial_state",
    "native_scene_action_rebuild", "native_stage_certification", "official_state_capture",
    "official_snapshot_smoke", "official_visual_replay", "official_stage_certification",
    "official_stage_calibration", "official_stage_failure_trace",
    "native_frame0_full_replay", "native_frame0_prefix_replay",
}
FRAME0_FULL = "native_frame0_full_replay"
FRAME0_PREFIX = "native_frame0_prefix_replay"


def _frame0_bound(config):
    return config.get("mode") in (FRAME0_FULL,FRAME0_PREFIX) or config.get("frame0_prefix_reference") is True


BENCHMARK = "b1k2026"
PROJECT = PurePosixPath("/nvme3/projects/memory_vla")
MAX_BODY = 8192


def _fail(message: str, code: str = "invalid_job_request") -> WorkbenchError:
    return WorkbenchError(code, message)


def _kind(kind: str) -> str:
    if kind not in ROUTES:
        raise _fail("kind must be training, inference, evaluation or benchmark")
    return kind


def _in_situ_hold_budget_matches(config: dict[str, Any], spec: dict[str, Any], bound: dict[str, Any]) -> bool:
    hold_steps = config.get("hold_steps", 120)
    if type(hold_steps) is not int or hold_steps not in (120, 300):
        return False
    from benchmarks.b1k2026.simulation.task40_in_situ_hold import max_action_budget
    return (spec.get("hold_steps") == hold_steps
            and bound.get("max_actions") == max_action_budget(hold_steps))


def _json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _benchmark_config(request: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise _fail("explicit native benchmark request required")
    config = dict(request)
    # Strict native BenchmarkManager schemas do not take benchmark/device.
    if config.pop("benchmark", BENCHMARK) != BENCHMARK or config.pop("device", "local") != "local":
        raise _fail("benchmark must be native b1k2026 on a local GPU")
    if type(config.get("gpu")) is not int or config["gpu"] < 0:
        raise _fail("explicit local benchmark GPU required")
    if "isaac_performance_profile" in config:
        from benchmarks.b1k2026.evaluation.fast_evaluator import PROFILES
        if (config.get("kind") != "b1k2026_stage_restore" or config.get("mode") != "p1_recovery"
                or config["isaac_performance_profile"] not in PROFILES[1:]):
            raise _fail("Isaac performance profile requires P1 recovery and a registered opt-in profile")
    if config.get("kind") == "b1k2026_offline_diagnostic":
        from benchmarks.b1k2026.diagnostics.offline_workbench import validate_request
        try:
            validated = validate_request(config)
        except ValueError as exc:
            raise _fail(str(exc)) from exc
        if len(_json(validated)) > MAX_BODY:
            raise _fail("native request exceeds 8192 bytes")
        return validated
    if config.get("kind") != "b1k2026_stage_restore":
        raise _fail("start supports registered restore and offline diagnostic modes; legacy action diagnostics read/stop only")
    if config.get("mode") == WARM_AA_MODE:
        from benchmarks.b1k2026.simulation.task40_load_readback import warm_readback_request
        try:
            warm_readback_request(config)
        except ValueError as exc:
            raise _fail(str(exc)) from exc
        if (config["repeat"] == 1) == ("cold_job" in config):
            raise _fail("warm validation requires the exact completed cold-only job")
        return config
    if set(config) - RESTORE_FIELDS or config.get("mode") not in RESTORE_MODES:
        raise _fail("unsupported native restore mode or fields")
    prefix_capture="frame0_prefix_reference" in config
    if prefix_capture and (config.get("frame0_prefix_reference") is not True
                           or config.get("mode")!="official_state_capture" or config.get("episode")!=8180):
        raise _fail("dense prefix reference requires explicit official capture of episode 8180")
    if prefix_capture or config.get("mode")==FRAME0_PREFIX:
        from benchmarks.b1k2026.simulation.restore_probe import prefix_reference_limit
        try:prefix_reference_limit(config.get("max_actions"))
        except ValueError as exc:raise _fail(str(exc)) from exc
    expected_frame0 = config.get("expected_frame0_contract_sha256")
    if expected_frame0 is not None and (not _frame0_bound(config)
            or not isinstance(expected_frame0, str) or not re.fullmatch(r"[a-f0-9]{64}", expected_frame0)):
        raise _fail("frame-0 contract SHA256 is only valid for native frame-0 replay")
    base_fields = {"kind", "mode", "gpu", "notes", "episode", "capture_job", "seed"}
    allowed_fields = base_fields | ({"hold_steps"} if config.get("mode") == IN_SITU_HOLD else set())
    if config.get("mode") in (PAIRED_DOOR_SPEED, IN_SITU_HOLD, *EXPERT_RESTORE_MODES) and (
        set(config) not in (base_fields, allowed_fields)
        or config["gpu"] not in ((0,) if config["mode"] in EXPERT_RESTORE_MODES else (0, 1))
        or type(config["episode"]) is not int or config["episode"] != 8180
        or config["capture_job"] != "20261201-001920-c8eb0e81"
        or type(config["seed"]) is not int or config["seed"] != 42
        or not isinstance(config["notes"], str) or not 1 <= len(config["notes"].strip()) <= 500
        or (config.get("mode") == IN_SITU_HOLD and "hold_steps" in config
            and (type(config["hold_steps"]) is not int or config["hold_steps"] not in (120, 300)))
    ):
        raise _fail("fixed Task40 paired diagnostic requires the registered capture, seed 42 and one local 4090")
    if "allow_a3_concurrency" in config and config.get("mode") != "task40_load_readback_v1":
        raise _fail("allow_a3_concurrency is only valid for the registered A3 mass comparison")
    if config.get("mode") == "task40_load_readback_v1":
        from benchmarks.b1k2026.simulation.task40_load_readback import spec_request
        try:
            spec_request(config)
        except ValueError as exc:
            raise _fail(str(exc)) from exc
    # The native typed prepare() remains authoritative for mode-specific
    # schemas, snapshot identity, resource ownership and scientific budgets.
    if len(_json(config)) > MAX_BODY:
        raise _fail("native request exceeds 8192 bytes")
    return config


def _benchmark_row(value: dict[str, Any]) -> dict[str, Any]:
    row = value.get("job", value)
    if not isinstance(row, dict):
        raise _fail("invalid benchmark row", "invalid_response")
    return row


def _benchmark_allowed(row: dict[str, Any]) -> bool:
    return (row.get("kind") in BENCHMARK_KINDS
            and row.get("legacy") is not True
            and isinstance(row.get("id"), str)
            and BENCHMARK_ID.fullmatch(row["id"]) is not None)


def _request_config(kind: str, request: dict[str, Any]) -> dict[str, Any]:
    kind = _kind(kind)
    if kind == "benchmark":
        return _benchmark_config(request)
    if not isinstance(request, dict):
        raise _fail("explicit native job request required")
    act = request.get("method_family") == "ACT"
    if not act and _is_act(request):
        raise _fail("ACT requests require explicit method_family=ACT")
    if set(request) - (ACT_ALLOWED[kind] if act else ALLOWED[kind]):
        raise _fail("unsupported native job fields")
    config = dict(request)
    if config.get("benchmark", BENCHMARK) != BENCHMARK:
        raise _fail("only native b1k2026 is supported")
    allowed_devices = ("local", "a6000") if kind == "evaluation" else (DEVICES[kind],)
    if config.get("device", DEVICES[kind]) not in allowed_devices:
        raise _fail("training/inference use a100; evaluation uses local or a6000")
    config.update(
        benchmark=BENCHMARK,
        device=config.get("device", DEVICES[kind]),
    )
    if kind in ('inference', 'evaluation'):
        from benchmarks.b1k2026.task40_controls import validate_request, stage_k16_request
        try:
            config = stage_k16_request(kind, config)
            validate_request(kind, config)
        except ValueError as exc:
            raise _fail(str(exc)) from exc
    if kind in ('inference','evaluation') and 'stage_chunk_ack' in config:
        if kind == 'evaluation':
            from benchmarks.b1k2026.evaluation.stage_runner import validate_stage_chunk_request
            try:
                validate_stage_chunk_request(config,config.get('stage_selection'))
            except (ValueError,TypeError,KeyError) as exc:
                raise _fail(str(exc)) from exc
        elif (config['stage_chunk_ack'] is not True or type(config.get('execution_steps')) is not int
                or config['execution_steps'] != 16 or config.get('lifecycle','temporary') != 'temporary'
                or config.get('task') != 'make_microwave_popcorn'
                or set(config) & {'action_mux','gripper_te_mode','behavior_seed','residual_diagnostic','spatial_diagnostics','visual_grounding'}):
            raise _fail('stage chunk requires isolated temporary K16 inference')
    if kind in ('inference', 'evaluation') and 'gripper_te_mode' in config:
        from benchmarks.b1k2026.inference.action_chunk import gripper_te_identity
        try:
            mode = gripper_te_identity(config)
            if kind == 'evaluation':
                from benchmarks.b1k2026.inference.workbench import validate_gripper_te_eval_request
                validate_gripper_te_eval_request(config, config.get('stage_selection'))
            elif (mode is not None and (config.get('task') != 'make_microwave_popcorn'
                    or config.get('lifecycle', 'temporary') != 'temporary'
                    or set(config) & {'action_mux', 'execution_steps', 'spatial_diagnostics',
                                       'residual_diagnostic', 'behavior_seed', 'visual_grounding'})):
                raise ValueError('gripper TE requires a temporary isolated Task40 inference service')
        except (ValueError, TypeError) as exc:
            raise _fail(str(exc)) from exc
    if kind in ('inference', 'evaluation') and 'action_mux' in config:
        from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
        try:
            mux = normalize_action_mux_config(config['action_mux'])
        except ValueError as exc:
            raise _fail(str(exc)) from exc
        if mux is None:
            config.pop('action_mux')
        else:
            if 'execution_steps' in config:
                raise _fail('Action Mux cannot combine cached action chunks')
            config['action_mux'] = mux
    if kind == "training":
        initiator = config.get("initiator", "agent")
        if initiator not in ("agent", "user") or (act and initiator != "agent"):
            raise _fail("unsupported training initiator")
        config["initiator"] = initiator
        if initiator == "agent":
            if (not isinstance(config.get("agent_plan"), dict)
                    or set(config["agent_plan"]) != {"version", "node"}):
                raise _fail("training requires agent_plan {version,node}")
        elif "agent_plan" in config:
            raise _fail("user training must not impersonate an agent plan")
        pattern = ACT_RUN_ID if act else re.compile(r"b1k2026__v0__v(?:00|01|02|03|04)__train\d{3,}(?:__preflight\d{3,})?")
        if not pattern.fullmatch(str(config.get("run_id", ""))):
            raise _fail("explicit canonical training run_id required")
        if not config.get("gpus") and type(config.get("gpu_index")) is not int:
            raise _fail("explicit training GPU selection required")
        if "velocity_lookahead" in config and (act or config.get("version") != "V_0_4" or "__v04__" not in config["run_id"]):
            raise _fail("velocity lookahead requires independent V0.4 identity")
        if act and (config.get("version") != "ACT" or config.get("task") != 40
                    or config.get("checkpoint") != "from_scratch"
                    or config.get("enqueue") is not False
                    or type(config.get("gpu_index")) is not int
                    or type(config.get("steps")) is not int or config["steps"] <= 0):
            raise _fail("ACT requires a single-GPU Task40 from-scratch engineering request")
    if kind == "inference":
        if type(config.get("gpu_index")) is not int or type(config.get("port")) is not int:
            raise _fail("explicit inference GPU and port required")
        if act and config.get("task") != 40:
            raise _fail("ACT inference currently supports Task40 only")
        if "execution_steps" in config:
            from benchmarks.b1k2026.inference.action_chunk import validate_execution_steps
            try:
                validate_execution_steps(config["execution_steps"])
            except ValueError as exc:
                raise _fail(str(exc)) from exc
    if kind == 'evaluation' and 'stage_base_pose' in config:
        from benchmarks.b1k2026.evaluation.stage_runner import validate_base_pose_request
        selection = config.get('stage_selection') or {}
        try:
            config['stage_base_pose'] = validate_base_pose_request(config,
                execution=selection.get('execution'), stage_ids=selection.get('stage_ids'))
        except (ValueError, TypeError, AttributeError) as exc:
            raise _fail(str(exc)) from exc
    if kind == "evaluation" and "navigation_observation_mode" in config:
        from benchmarks.b1k2026.evaluation.stage_runner import validate_navigation_window_request
        selection=config.get("stage_selection")
        if not isinstance(selection,dict) or selection.get("language")!="task" or config.get("device")!="local":
            raise _fail("navigation observation requires exact local Task40 task-language selection")
        try:
            validate_navigation_window_request(config,execution=selection.get("execution"),stage_ids=selection.get("stage_ids") or [])
        except (ValueError,TypeError) as exc:raise _fail(str(exc)) from exc
    if kind == "evaluation" and "stage_gripper_intervention" in config:
        from benchmarks.b1k2026.evaluation.stage_runner import validate_stage_gripper_scope
        selection = config.get("stage_selection")
        if (config.get("stage_gripper_intervention") is None or not isinstance(selection, dict)
                or config.get("task") != "make_microwave_popcorn"
                or config.get("device") != "local" or config.get("engineering_only") is not True
                or config.get("native_diagnostics") is not False or not config.get("capture_job_id")
                or config.get("use_existing_policy") is not True
                or any(config.get(k) is not None for k in ("action_mux", "execution_steps", "door_condition", "recovery_mode", "benchmark_branch", "benchmark_commit"))
                or config.get("diagnostic_capture")):
            raise _fail("stage gripper intervention requires captured local engineering-only open-door with no other intervention")
        try:
            config["stage_gripper_intervention"] = validate_stage_gripper_scope(
                config["stage_gripper_intervention"], execution=selection.get("execution"),
                stage_ids=selection.get("stage_ids") or [])
        except (ValueError, TypeError) as exc:
            raise _fail(str(exc)) from exc
    if kind == "evaluation":
        from workbench.jobs.evaluation_registration import LOCAL_FULL_THREE, validate_local_full_three
        if LOCAL_FULL_THREE in config:
            try:
                validate_local_full_three(config)
            except ValueError as exc:
                raise _fail(str(exc)) from exc
        elif "environment_rollouts" in config:
            mux = config.get("action_mux")
            from benchmarks.b1k2026.task40_controls import controls
            selected = controls(config)
            if (config.get("engineering_only") is not True or not selected
                    and (not isinstance(mux, dict) or mux.get("enabled") is not True)):
                raise _fail("environment_rollouts requires local_full_three or an explicit full Task40 or Action Mux engineering comparison")
            from benchmarks.b1k2026.evaluation.full_scene_protocol import validate_mux_task40_allocation
            try:
                validate_mux_task40_allocation(config, full=config.get("stage_selection") is None)
            except ValueError as exc:
                raise _fail(str(exc)) from exc
        if "execution_steps" in config:
            from benchmarks.b1k2026.inference.action_chunk import validate_execution_steps
            try:
                validate_execution_steps(config["execution_steps"])
            except ValueError as exc:
                raise _fail(str(exc)) from exc
            if config.get("native_diagnostics") is not False or config.get("engineering_only") is not True or (config.get("stage_selection") is not None and config.get("stage_chunk_ack") is not True):
                raise _fail("action chunk engineering evaluation requires explicit native_diagnostics=false and no stage selection")
        if config.get("protocol") != "b1k2026_websocket":
            raise _fail("native b1k2026_websocket protocol required")
        if config.get("use_existing_policy") is not True:
            raise _fail("start inference first; evaluate only an existing ready policy")
        if type(config.get("gpu_index")) is not int:
            raise _fail("explicit evaluation GPU required")
        if type(config.get("rollouts")) is not int or not 1 <= config["rollouts"] <= 100:
            raise _fail("explicit rollout budget between 1 and 100 required")
        if type(config.get("seed")) is not int:
            raise _fail("explicit evaluation seed required")
        if not isinstance(config.get("policy_host"), str) or type(config.get("policy_port")) is not int:
            raise _fail("explicit policy host and port required")
        if act and (config.get("version") != "ACT"
                    or config.get("task") != "make_microwave_popcorn"
                    or config.get("model_role") != "act" or config.get("language_mode") != "none"
                    or config.get("engineering_only") is not True
                    or not isinstance(config.get("checkpoint"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", str(config.get("checkpoint_sha256", "")))):
            raise _fail("ACT evaluation requires exact Task40 engineering checkpoint identity")
    if len(_json(config)) > MAX_BODY:
        raise _fail("native request exceeds 8192 bytes")
    return config


def _identity(kind: str, row: dict[str, Any]) -> str:
    if kind == "benchmark":
        row = _benchmark_row(row)
        return row["id"] if _benchmark_allowed(row) else "unknown"
    if kind == "inference":
        pid, ticks = row.get("pid"), row.get("start_ticks")
        if type(pid) is int and pid > 0 and str(ticks).isdigit() and int(ticks) > 0:
            return f"{pid}:{ticks}"
        return "unknown"
    identity = _job_id(row)
    if (kind == "training" and identity == "unknown" and not _is_act(row)
            and ACT_RUN_ID.fullmatch(str(row.get("run_id", "")))):
        return row["run_id"]
    return identity


def _evaluation_reference(row: dict[str, Any]) -> str:
    raw = row.get("output") or row.get("folder")
    if not isinstance(raw, str):
        raise _fail("evaluation has no recorded output")
    path = PurePosixPath(raw)
    if path.is_absolute():
        try:
            path = path.relative_to(PROJECT)
        except ValueError:
            raise _fail("evaluation output is outside the project") from None
    pattern = (
        r"Output/B1k2026/engineering/act-workbench-integration/runs/b1k2026__act__task40__engineering\d{3,}/evaluations/step\d{6,}/task040/eval\d+"
        if _is_act(row) else r"Output/B1k2026/v0/v(?:00|01|02|03|04)/.+/eval/task\d{3}/eval\d+"
    )
    if ".." in path.parts or not re.fullmatch(pattern, str(path)):
        raise _fail("evaluation is not a canonical native task output")
    return str(path)


def _checkpoint_hash(kind: str, value: dict[str, Any]) -> Any:
    if kind == "inference":
        spec = value.get("serve_spec") or {}
        return value.get("checkpoint_sha256") or spec.get("checkpoint_sha256")
    if kind == "evaluation":
        plan = value.get("plan") or {}
        return value.get("checkpoint_sha256") or plan.get("checkpoint_sha256")
    return None


def _preview_digest(kind: str, config: dict[str, Any], receipt: dict[str, Any]) -> str:
    native = receipt.get("plan") if isinstance(receipt.get("plan"), dict) else receipt
    identity = {"checkpoint_sha256": _checkpoint_hash(kind, receipt)}
    if kind == 'evaluation':
        from benchmarks.b1k2026.evaluation.full_scene_protocol import aa_service_binding, validate_aa_evaluation
        try:
            binding = aa_service_binding(native.get('policy_identity'))
            if binding is not None:
                validate_aa_evaluation(config, native['policy_identity'], stage=bool(native.get('stage_protocol')),
                                       continuation=native.get('resume_from'))
                if (native.get('research_denominator_eligible') is not False
                        or native.get('engineering_only') is not True or native.get('rollouts') != 10
                        or (native.get('request') or {}).get('paired_instance_seeds') != config['paired_instance_seeds']):
                    raise ValueError('A/A engineering identity or ten-scene pairing mismatch')
        except ValueError as exc:
            raise _fail(str(exc)) from exc
        if binding != native.get('aa_service_sha256'):
            raise _fail('A/A native preview service identity mismatch')
        if binding is not None:
            identity['aa_service_sha256'] = binding
    if kind in ("inference", "evaluation"):
        from benchmarks.b1k2026.task40_controls import controls, verify_service
        selected = controls(config)
        policy = native.get("serve_spec" if kind == "inference" else "policy_identity") or {}
        try:
            verify_service(policy, selected, stage_chunk=kind == 'evaluation' and config.get('stage_chunk_ack') is True)
            if selected:
                if kind == "evaluation" and (native.get("task40_controls") != selected
                        or controls(native.get("evaluator") or {}) != selected
                        or native.get("research_denominator_eligible") is not False):
                    raise ValueError("full Task40 controls lost in native evaluation preview")
                if kind == "evaluation" and selected.get("task40_wb_avoidance") == "v1" and any(
                        controls(child.get("eval_spec") or {}) != selected
                        for child in native.get("parallel_environments", ())):
                    raise ValueError("whole-body avoidance lost in a native evaluation worker")
                services = native.get("policy_identities") or [policy]
                for service in services:
                    verify_service(service, selected)
                identity["task40_controls"] = [dict(settings=selected, endpoint=s.get("external_process"),
                    source=s.get("adapter_source"), checkpoint_sha256=s.get("checkpoint_sha256")) for s in services]
        except ValueError as exc:
            raise _fail(str(exc), "invalid_response") from exc
    if kind in ("inference","evaluation") and config.get("stage_chunk_ack") is True:
        from benchmarks.b1k2026.evaluation.stage_runner import validate_stage_chunk_service,stage_chunk_binding
        try:
            if kind == "inference":
                spec=native["serve_spec"]
                validate_stage_chunk_service(spec)
                identity["stage_chunk"]={k:spec[k] for k in ("stage_chunk_ack","execution_steps","adapter_source","source")}
            else:
                frozen=stage_chunk_binding(native)
                if native.get("stage_chunk_sha256")!=frozen:
                    raise ValueError("stage chunk digest mismatch")
                identity["stage_chunk"]=frozen
        except (KeyError,TypeError,ValueError) as exc:
            raise _fail(str(exc),"invalid_response") from exc
    if kind in ("inference", "evaluation") and "gripper_te_mode" in config:
        from benchmarks.b1k2026.inference.action_chunk import gripper_te_identity
        from benchmarks.b1k2026.inference.workbench import GRIPPER_TE_CHECKPOINT
        policy = native.get("serve_spec") if kind == "inference" else native.get("policy_identity")
        expected = gripper_te_identity(config)
        if (not isinstance(policy, dict) or expected is None
                or gripper_te_identity(policy) != expected
                or policy.get("checkpoint_sha256") != GRIPPER_TE_CHECKPOINT
                or policy.get("control_mode") != "temporal_ensemble"
                or policy.get("execution_steps") is not None
                or policy.get("session_isolation") != "connection-v1"
                or policy.get("rtc") is not False or not policy.get("gripper_te_output")
                or (kind == "evaluation" and
                    (native.get("gripper_te_mode") != expected
                     or native.get("research_denominator_eligible") is not False))):
            raise _fail("gripper TE native preview lost immutable execution identity", "invalid_response")
        identity["gripper_te"] = {k: policy.get(k) for k in
            ("gripper_te_mode", "gripper_te_output", "adapter_source", "external_process", "source")}

    if kind == 'evaluation' and config.get('stage_base_pose') is not None:
        stage = native.get('stage_plan')
        if (not isinstance(stage, dict) or stage.get('stage_base_pose') != config['stage_base_pose']
                or stage.get('checkpoint_sha256') != config['checkpoint_sha256']
                or stage.get('bundle_job') != config['capture_job_id']
                or not stage.get('source_sha256') or not stage.get('bundle_sha256')
                or len(stage.get('units', [])) != config['rollouts']
                or any(u.get('stage_base_pose') != config['stage_base_pose']
                    or u.get('seed') != config['seed']+i or not u.get('state_ref')
                    or list((u.get('budgets') or {}).values()) != [858]
                    for i,u in enumerate(stage['units']))):
            raise _fail('base pose native preview identity missing or changed', 'invalid_response')
        # Bind the whole resolved plan (snapshot, sources, budgets and seeds),
        # not volatile resource readback. Start prepares again and compares it.
        from benchmarks.b1k2026.evaluation.stage_runner import base_pose_binding
        try:
            binding=base_pose_binding(native)
        except (ValueError,TypeError,KeyError) as exc:
            raise _fail('base pose native policy binding incomplete','invalid_response') from exc
        if native.get('stage_base_pose_sha256')!=binding:
            raise _fail('base pose native binding mismatch','invalid_response')
        identity['stage_base_pose_plan'] = binding
    if kind == "evaluation" and "navigation_observation_mode" in config:
        from benchmarks.b1k2026.evaluation.stage_runner import NAVIGATION_WINDOW, REAL_NAV_ANCHOR, NAVIGATION_BUDGETS, NAVIGATION_STAGES, navigation_window_binding
        from benchmarks.b1k2026.evaluation.stage_bundle import EXECUTION_SOURCES, BASE_POSE_SOURCES
        mode=config["navigation_observation_mode"]
        plan=native.get("stage_plan") or {}
        selection=plan.get("selection") or {}
        units=plan.get("units") or []
        policy=native.get("policy_identity") or {}
        is_sha=lambda x:isinstance(x,str) and re.fullmatch(r"[0-9a-f]{64}",x)
        source=plan.get("source_sha256") or {}
        if (native.get("navigation_observation_mode")!=mode or plan.get("navigation_observation_mode")!=mode
                or native.get("research_denominator_eligible") is not False or native.get("engineering_smoke") is not False
                or native.get("engineering_only") is not True or plan.get("engineering_only") is not True
                or plan.get("research_denominator_eligible") is not False or plan.get("environments")
                or plan.get("bundle_job")!=config.get("capture_job_id")
                or plan.get("registry_sha256")!=(config.get("stage_selection") or {}).get("registry_sha256")
                or plan.get("checkpoint_sha256")!=identity["checkpoint_sha256"]
                or not all(is_sha(plan.get(k)) for k in ("registry_sha256","bundle_sha256","checkpoint_sha256"))
                or set(source)!=set(EXECUTION_SOURCES+(BASE_POSE_SOURCES if mode==REAL_NAV_ANCHOR else ())) or not all(is_sha(v) for v in source.values())
                or selection!=dict(stage_ids=list(NAVIGATION_STAGES),execution="continuous",language="task")
                or not plan.get("task_prompt") or policy.get("control_mode")!="temporal_ensemble" or policy.get("execution_steps") is not None
                or (policy.get("language") or {}).get("mode")!="task_description"
                or (policy.get("language") or {}).get("text_prompt")!=plan.get("task_prompt")
                or not isinstance(units,list) or len(units)!=config.get("rollouts")):
            raise _fail("navigation observation preview lost exact frozen scope","invalid_response")
        for repeat,unit in enumerate(units):
            stages=unit.get("stages") or []
            budgets=unit.get("budgets") or {}
            if (unit.get("seed")!=(config["seed"]+repeat)%2**32
                    or unit.get("attempt")!=config.get("attempt",1)
                    or unit.get("navigation_observation_mode")!=mode or unit.get("engineering_only") is not True
                    or [s.get("stage_id") for s in stages]!=list(NAVIGATION_STAGES)
                    or not all(s.get("prompt")==plan["task_prompt"] and s.get("goal_ref") for s in stages)
                    or [budgets.get(s.get("occurrence_id")) for s in stages]!=list(NAVIGATION_BUDGETS)
                    or len(budgets)!=2 or not unit.get("state_ref")):
                raise _fail("navigation observation preview unit identity mismatch","invalid_response")
        try:binding=navigation_window_binding(native)
        except (ValueError,TypeError,KeyError) as exc:raise _fail("navigation observation native binding incomplete","invalid_response") from exc
        if native.get("navigation_observation_sha256")!=binding:
            raise _fail("navigation observation native binding mismatch","invalid_response")
        identity["navigation_observation"]=binding
    if kind == "evaluation" and config.get("local_full_three") is True:
        from workbench.jobs.evaluation_registration import LOCAL_FULL_THREE_SHA, local_full_three_binding
        try:
            binding = local_full_three_binding(config, native, native.get("local_full_three_resource"),
                                               native.get("local_full_three_sources"))
        except (KeyError, TypeError, ValueError) as exc:
            raise _fail("invalid local_full_three native preview", "invalid_response") from exc
        if native.get(LOCAL_FULL_THREE_SHA) != binding:
            raise _fail("local_full_three native preview SHA mismatch", "invalid_response")
        identity[LOCAL_FULL_THREE_SHA] = binding
    if kind == "training":
        if "auto_evaluation" in receipt:
            identity["auto_evaluation"] = receipt["auto_evaluation"]
        for key in ("recipe_sha256", "data_manifest_sha256", "source_revision"):
            if native.get(key) is not None:
                identity[key] = native[key]
    if kind == "benchmark":
        # Stable scientific identities, not GPU usage or live service logs.
        identity["stages"] = []
        if config.get("mode") == "p1_recovery" and "isaac_performance_profile" in config:
            from benchmarks.b1k2026.simulation.p1_recovery import MAX_STEPS

            stages = native.get("stages") or []
            spec = (stages[0].get("spec") or {}) if len(stages) == 1 else {}
            profile = config["isaac_performance_profile"]
            source = spec.get("source_sha256")
            fast_sha = (source.get("benchmarks/b1k2026/evaluation/fast_evaluator.py")
                        if isinstance(source, dict) else None)
            if (spec.get("isaac_performance_profile") != profile or spec.get("modes") != ["p1_recovery"]
                    or type(spec.get("max_actions")) is not int or spec["max_actions"] != MAX_STEPS
                    or type(spec.get("seed")) is not int or spec["seed"] != config.get("seed")
                    or type(spec.get("gpu")) is not int or spec["gpu"] != config.get("gpu")
                    or not isinstance(fast_sha, str) or not re.fullmatch(r"[a-f0-9]{64}", fast_sha)):
                raise _fail("P1 preview lacks the requested profile, source hash, budget, seed or GPU",
                            "invalid_response")
            identity["p1_performance"] = {key: spec[key] for key in
                                          ("isaac_performance_profile", "max_actions", "seed", "gpu")}
        for stage in native.get("stages", []):
            spec = stage.get("spec") or {}
            policy = spec.get("policy") or {}
            identity["stages"].append({
                "name": stage.get("name"),
                "source_sha256": spec.get("source_sha256"),
                "checkpoint_sha256": spec.get("checkpoint_sha256"),
                "snapshot_sha256": spec.get("snapshot_sha256"),
                "certificate": spec.get("certificate"),
                "policy_process": {k: policy.get(k) for k in
                    ("pid", "start_ticks", "checkpoint_sha256", "port")},
            })
            if spec.get("dataset_manifest_sha256") is not None:
                identity["stages"][-1]["dataset_manifest_sha256"] = spec["dataset_manifest_sha256"]
            mode = config.get("mode")
            if mode == "task40_load_readback_v1":
                from benchmarks.b1k2026.simulation.task40_load_readback import preview_binding
                try:
                    identity["stages"][-1]["load_protocol_sha256"] = preview_binding(config, spec)
                except (TypeError, ValueError) as exc:
                    raise _fail(str(exc), "invalid_response") from exc
            if mode == WARM_AA_MODE:
                from benchmarks.b1k2026.simulation.task40_load_readback import (
                    warm_readback_request, preview_binding, _batch_units, ACTION_STEPS, HOLD_STEPS,
                )
                frozen = native.get("config") or {}
                reference = frozen.get("independent_cold")
                try:
                    binding = preview_binding(warm_readback_request(config),spec)
                except (TypeError,ValueError) as exc:
                    raise _fail(str(exc),"invalid_response") from exc
                if (len(native.get("stages",[]))!=1 or frozen.get("mode")!=mode
                        or frozen.get("engineering_smoke") is not True or frozen.get("research_denominator_eligible") is not False
                        or frozen.get("native_readback_spec")!=spec or frozen.get("execution_commit")!=spec.get("execution_commit")
                        or not spec.get("gateway_source_sha256") or frozen.get("units")!=list(_batch_units(config["repeat"]))
                        or not isinstance(frozen.get("runtime_sources"),dict) or not frozen["runtime_sources"]
                        or stage.get("steps")!=config["repeat"]*(ACTION_STEPS+HOLD_STEPS)
                        or (config["repeat"]==1 and reference is not None)
                        or (config["repeat"]>1 and (not isinstance(reference,dict) or reference.get("job_id")!=config.get("cold_job")
                            or not all(isinstance(reference.get(k),str) and re.fullmatch(r"[a-f0-9]{64}",reference[k])
                                       for k in ("report_sha256","trace_sha256"))))):
                    raise _fail("same-scene preview missing the exact registered native protocol","invalid_response")
                identity["stages"][-1].update(load_protocol_sha256=binding,independent_cold=reference,
                                              units=frozen["units"],runtime_sources=frozen["runtime_sources"])
            if mode in (PAIRED_DOOR_SPEED, IN_SITU_HOLD, *EXPERT_RESTORE_MODES):
                requests = spec.get("requests")
                raw = requests.get("requests") if isinstance(requests, dict) else None
                raw = raw[0] if isinstance(raw, list) and len(raw) == 1 else None
                source = spec.get("source_sha256")
                is_digest = lambda v: isinstance(v, str) and re.fullmatch(r"[a-f0-9]{64}", v) is not None
                bound = {k: spec.get(k) for k in ("max_actions", "seed", "behavior_revision",
                                                  "registry_sha256", "simulation_gpu_uuid")}
                runner = {PAIRED_DOOR_SPEED: "paired_door_speed", IN_SITU_HOLD: "task40_in_situ_hold",
                          EXPERT_DOOR_SE3: "expert_door_se3",
                          EXPERT_SE3_CANDIDATE: "expert_se3_candidate"}[mode]
                if (spec.get("modes") != [mode] or spec.get("gpu") != config["gpu"]
                        or bound["seed"] != config["seed"]
                        or type(bound["max_actions"]) is not int or bound["max_actions"] < 1
                        or not all(isinstance(bound[k], str) and bound[k]
                                   for k in ("behavior_revision", "registry_sha256", "simulation_gpu_uuid"))
                        or not isinstance(raw, dict) or type(raw.get("source_episode_id")) is not int
                        or raw.get("source_episode_id") != config["episode"]
                        or not is_digest(raw.get("raw_sha256"))
                        or not is_digest(spec.get("snapshot_sha256"))
                        or not isinstance(spec.get("certificate"), dict)
                        or spec["certificate"].get("job") != config["capture_job"]
                        or not is_digest(spec["certificate"].get("sha256"))
                        or not isinstance(source, dict)
                        or not is_digest(source.get(f"benchmarks/b1k2026/simulation/{runner}.py"))):
                    raise _fail("fixed door preview missing an exact simulator, snapshot or hardware identity",
                                "invalid_response")
                if mode == IN_SITU_HOLD:
                    door = spec.get("door_source")
                    bag = spec.get("bag_source")
                    bag_certificate = bag.get("certificate") if isinstance(bag, dict) else None
                    hold_steps = config.get("hold_steps", 120)
                    if (spec.get("protocol") != "task40-in-situ-hold-v1"
                            or not _in_situ_hold_budget_matches(config, spec, bound)
                            or not isinstance(door, dict) or not isinstance(bag, dict)
                            or not isinstance(door.get("certificate"), dict)
                            or door["certificate"].get("job") != config["capture_job"]
                            or not is_digest(door["certificate"].get("sha256"))
                            or not is_digest(door.get("snapshot_sha256"))
                            or bag_certificate != "20261220-195216-a834b2ad"
                            or not is_digest(bag.get("certificate_sha256"))
                            or not is_digest(bag.get("snapshot_sha256"))
                            or bag.get("seed") != 42 or bag.get("episode") != 8180
                            or bag.get("raw_sha256") != raw.get("raw_sha256")
                            or not is_digest(bag.get("action_sha256"))
                            or bag.get("registry_sha256") != bound["registry_sha256"]
                            or bag.get("identity") != door.get("identity")
                            or bag.get("behavior_revision") != bound["behavior_revision"]
                            or not is_digest(source.get("benchmarks/b1k2026/simulation/task40_in_situ_hold.py"))):
                        raise _fail("in-situ preview does not bind both certified Task40 states and one native source",
                                    "invalid_response")
                    bound.update(protocol=spec["protocol"],
                        door_snapshot_sha256=door.get("snapshot_sha256"),
                        bag_snapshot_sha256=bag.get("snapshot_sha256"),
                        bag_certificate=bag_certificate, bag_certificate_sha256=bag.get("certificate_sha256"),
                        paired_raw_sha256=bag.get("raw_sha256"), bag_action_sha256=bag.get("action_sha256"))
                if mode in EXPERT_RESTORE_MODES:
                    protocol = spec.get("protocol")
                    reference = spec.get("reference_sha256")
                    frames = spec.get("frame_interval")
                    expert = {k: spec.get(k) for k in ("expert_certificate_sha256", "expert_action_sha256")}
                    runtime = spec.get("expert_runtime_identity")
                    exact = {"behavior_revision", "omnigibson_version", "asset_revision",
                             "scene_sha256", "controller_sha256", "registry_sha256"}
                    if (not isinstance(runtime, dict) or set(runtime) != exact
                            or not isinstance(runtime.get("behavior_revision"), str)
                            or not re.fullmatch(r"[a-f0-9]{40}", runtime["behavior_revision"])
                            or runtime["behavior_revision"] != bound["behavior_revision"]
                            or runtime["registry_sha256"] != bound["registry_sha256"]
                            or runtime["omnigibson_version"] != "3.9.3-post2"
                            or not all(is_digest(runtime[k]) for k in ("asset_revision", "scene_sha256",
                                                                       "controller_sha256", "registry_sha256"))):
                        raise _fail("expert SE(3) preview lacks the certified scene/controller identity",
                                    "invalid_response")
                    if (not all(is_digest(v) for v in expert.values())
                            or protocol != (EXPERT_SE3_CANDIDATE_PROTOCOL if mode == EXPERT_SE3_CANDIDATE
                                            else EXPERT_DOOR_SE3_PROTOCOL)
                            or reference != EXPERT_DOOR_SE3_REFERENCE
                            or frames != list(EXPERT_DOOR_SE3_FRAMES)
                            or bound["max_actions"] != EXPERT_DOOR_SE3_FRAMES[1] - EXPERT_DOOR_SE3_FRAMES[0]):
                        raise _fail("expert SE(3) preview does not bind the exact 429-step source",
                                    "invalid_response")
                    if mode == EXPERT_SE3_CANDIDATE and (
                            spec["certificate"].get("candidate_native_cpu_ready") is not True
                            or spec.get("python") != "/nvme3/envs/b1k2026-sim/bin/python"
                            or not all(is_digest(source.get(f"benchmarks/b1k2026/simulation/{module}.py"))
                                       for module in ("expert_door_se3", "expert_se3_candidate_screen"))):
                        raise _fail("single-candidate preview must bind the original replay and fixed CPU screen",
                                    "invalid_response")
                    bound.update(protocol=protocol, reference_sha256=reference, frame_interval=frames,
                                 expert_runtime_identity=runtime, **expert)
                identity["stages"][-1]["fixed_inputs"] = dict(bound, raw_sha256=raw["raw_sha256"])
        if _frame0_bound(config):
            stages = native.get("stages") or []
            spec = (stages[0].get("spec") or {}) if len(stages) == 1 else {}
            binding = spec.get("frame0_contract_sha256")
            frozen = dict(spec)
            frozen.pop("frame0_contract_sha256", None)
            capture = spec.get("frame0_capture")
            candidate = capture.get("candidate") if isinstance(capture, dict) else None
            raw = spec.get("requests", {}).get("requests", [])
            source = spec.get("source_sha256")
            official_source = spec.get("official_source")
            row = raw[0] if isinstance(raw, list) and raw else {}
            mode=config.get("mode")
            capture_only=config.get("frame0_prefix_reference") is True
            expected_budget=3322 if mode==FRAME0_FULL else config.get("max_actions")
            is_digest=lambda value:isinstance(value,str) and re.fullmatch(r"[a-f0-9]{64}",value) is not None
            if (not is_digest(binding) or hashlib.sha256(_json(frozen)).hexdigest() != binding
                    or spec.get("modes") != [mode] or spec.get("max_actions") != expected_budget
                    or spec.get("seed") != 42 or spec.get("gpu") != config.get("gpu")
                    or not isinstance(row, dict) or row.get("source_episode_id") != 8180
                    or row.get("start_action_index") != 0 or row.get("source_action_length") != 3322
                    or not isinstance(source, dict)
                    or not isinstance(spec.get("behavior_revision"), str)
                    or not isinstance(spec.get("registry_sha256"), str)
                    or not isinstance(official_source, dict)
                    or official_source.get("same_as_audited_raw") is not True):
                raise _fail("frame-0 preview lacks one exact frozen capture/source contract", "invalid_response")
            if capture_only:
                if spec.get("frame0_prefix_reference") is not True or capture is not None:
                    raise _fail("official prefix capture preview lacks exact reference budget","invalid_response")
            elif (not isinstance(capture,dict) or capture.get("job_id")!=config.get("capture_job")
                    or not is_digest(capture.get("report_sha256"))
                    or not is_digest(capture.get("parent_report_sha256"))
                    or not isinstance(candidate,dict) or not is_digest(candidate.get("sha256"))):
                raise _fail("frame-0 preview lacks one exact frozen capture/source contract", "invalid_response")
            if mode==FRAME0_PREFIX and (not is_digest(capture.get("prefix_reference_sha256"))
                    or not is_digest(capture.get("full_source_action_sha256"))
                    or capture.get("prefix_reference_rows")!=expected_budget+1):
                raise _fail("frame-0 prefix preview lacks exact dense reference contract","invalid_response")
            identity["frame0_contract_sha256"] = binding
        if not identity["stages"] or (config.get("mode") in (PAIRED_DOOR_SPEED, IN_SITU_HOLD, *EXPERT_RESTORE_MODES)
                                      and len(identity["stages"]) != 1):
            raise _fail("native benchmark preview has incorrect stage count", "invalid_response")
    return hashlib.sha256(_json({"kind": kind, "request": config,
                                "identity": identity})).hexdigest()


def _summary(kind: str, row: dict[str, Any]) -> dict[str, Any]:
    if kind == "benchmark":
        config = row.get("config") or {}
        state = row.get("status") or row.get("state")
        result = {
            "kind": "benchmark", "benchmark_kind": row.get("kind"),
            "name": row.get("title"), "mode": config.get("mode"),
            "device": "local", "gpu": config.get("gpu"),
            "state": state, "active": state in ("starting", "running", "stopping"),
            "created_at": row.get("created_at"),
            "progress": {k: row.get(k) for k in ("completed", "total", "step", "steps")},
            "config": config,
        }
    elif kind == "training":
        result = _normalise_training_job(row, device=DEVICES[kind])
    elif kind == "inference":
        result = _normalise_inference_job(row, device=DEVICES[kind])
        result.update(pid=row.get("pid"), start_ticks=row.get("start_ticks"))
    else:
        result = _normalise_evaluation_job(row)
        result["metrics"] = _normalise_result(row)["metrics"]
    if kind in ("inference", "evaluation"):
        identity = row.get("serve_spec") if kind == "inference" else row.get("policy_identity")
        identity = identity if isinstance(identity, dict) else row
        if identity.get("control_mode") is not None:
            result["control_mode"] = identity["control_mode"]
        if identity.get("execution_steps") is not None:
            result["execution_steps"] = identity["execution_steps"]
        if identity.get("gripper_te_mode") is not None:
            result["gripper_te_mode"] = identity["gripper_te_mode"]
    result["id"] = _identity(kind, row)
    if isinstance(row.get("log_tail"), str):
        result["log_tail"] = row["log_tail"][-12000:]
    for key in ("worker_alive", "error", "stop_after_step", "log"):
        if key in row:
            result[key] = row[key]
    return result


class JobControl:
    def __init__(self, workbench: WorkbenchClient) -> None:
        self.workbench = workbench

    async def _post(self, kind: str, action: str, config: dict[str, Any], *,
                    submission_key: str | None = None) -> dict[str, Any]:
        # No caller-provided URL, route, shell command, or deletion operation.
        _kind(kind)
        valid = {"preview", "start", "pause" if kind == "evaluation" else "stop"}
        if kind == "training":
            valid.update(("resume", "sync", "cancel", "auto-evaluation/attach", "auto-evaluation/cancel", "auto-evaluation/recover",
                          "validation-preview", "validation-start", "validation-stop"))
        if kind == "benchmark":
            valid.update(("publish-stage-bundle", "queue"))
        if action not in valid:
            raise _fail("unsupported job operation")
        read_only = (action in ("preview", "validation-preview") or
                     (action == "queue" and config.get("action") in ("preview", "list", "detail")) or
                     (action in ("resume", "auto-evaluation/attach", "auto-evaluation/recover", "publish-stage-bundle")
                      and config.get("preview") is True))
        body = _json(config)
        if len(body) > MAX_BODY:
            raise _fail("native request exceeds 8192 bytes")
        try:
            async with httpx.AsyncClient(base_url=self.workbench.base_url,
                    timeout=120.0, trust_env=False, follow_redirects=False) as client:
                headers={"Content-Type":"application/json"}
                if submission_key is not None:
                    headers["Idempotency-Key"]=submission_key
                response = await client.post(ROUTES[kind] + "/" + action,content=body,headers=headers)
        except httpx.HTTPError as exc:
            raise _fail("Native response unavailable; inspect job inventory before retrying.",
                        "workbench_unreachable" if read_only else "submission_unknown") from exc
        try:
            value = response.json()
        except ValueError as exc:
            raise _fail("Invalid native JSON; inspect job inventory before retrying.",
                        "invalid_response" if read_only else "submission_unknown") from exc
        # Native Workbench mutations return 202 Accepted as well as 200 OK.
        # An accepted request is not proof that the worker is ready or stopped.
        accepted = (200,) if action in ("preview", "validation-preview") else (200, 202)
        if response.status_code in accepted:
            if not isinstance(value, dict) or not value or value.get("error") or value.get("ok") is False:
                message = value.get("error") if isinstance(value, dict) else None
                raise WorkbenchError(
                    "invalid_response" if read_only else "submission_unknown",
                    str(message or "Invalid native acceptance receipt; inspect inventory before retrying.")[:2000],
                    status=response.status_code)
            return value
        message = value.get("error") if isinstance(value, dict) else None
        # Unexpected 2xx and 5xx may still follow a real mutation. Never auto-retry.
        uncertain = response.is_success or response.status_code >= 500
        code = "submission_unknown" if not read_only and uncertain else "native_rejected"
        raise WorkbenchError(code, str(message or f"Native HTTP {response.status_code}")[:2000],
                             status=response.status_code)

    async def _rows(self, kind: str, *, job_id: str | None = None) -> list[dict[str, Any]]:
        kind = _kind(kind)
        params = {} if kind == "benchmark" else {"benchmark": BENCHMARK}
        if kind not in ("evaluation", "benchmark"):
            params["device"] = DEVICES[kind]
        if kind == "evaluation" and job_id is not None:
            params.update(job_id=job_id, coverage="0")
        value = await self.workbench._request(ROUTES[kind] + "/jobs", params=params)
        if isinstance(value, dict) and (value.get("device_errors") or value.get("error")):
            raise _fail("Native inventory incomplete; no action taken", "inventory_unavailable")
        rows = _jobs_from_payload(value, kind)
        return [row for row in rows if _benchmark_allowed(row)] if kind == "benchmark" else rows

    async def list_benchmarks(self, limit: int = 30, mode: str | None = None) -> dict[str, Any]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise _fail("limit must be 1..100")
        if mode is not None and (not isinstance(mode, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", mode)):
            raise _fail("invalid mode filter")
        rows = [_summary("benchmark", row) for row in await self._rows("benchmark")
                if mode is None or (row.get("config") or {}).get("mode") == mode]
        rows.sort(key=lambda row: (row["active"], row.get("created_at") or ""), reverse=True)
        return {"ok": True, "status": "ok", "total": len(rows),
                "active_count": sum(row["active"] for row in rows),
                "jobs": rows[:limit], "truncated": len(rows) > limit}

    async def _find(self, kind: str, job_id: str) -> dict[str, Any]:
        if not job_id or job_id == "unknown":
            raise _fail("exact native job identity required")
        rows = await self._rows(kind, job_id=job_id) if kind == "evaluation" else await self._rows(kind)
        matches = [r for r in rows if _identity(kind, r) == job_id]
        if len(matches) != 1:
            raise _fail("Job identity absent or ambiguous; refresh inventory", "job_not_unique")
        return matches[0]

    async def _check_policy(self, config: dict[str, Any]) -> dict | None:
        from benchmarks.b1k2026.evaluation.full_scene_protocol import aa_policy_identity
        identities = []
        endpoints = config.get("policy_endpoints") or [
            {"host": config["policy_host"], "port": config["policy_port"]}]
        if not isinstance(endpoints, list) or not endpoints or len(endpoints) > 4:
            raise _fail("one to four explicit existing policy endpoints required")
        rows = await self._rows("inference")
        for endpoint in endpoints:
            if not isinstance(endpoint, dict) or set(endpoint) != {"host", "port"}:
                raise _fail("each policy endpoint must contain host and port")
            matches = [r for r in rows if r.get("state") == "ready"
                       and r.get("host") == endpoint["host"] and r.get("port") == endpoint["port"]
                       and _identity("inference", r) != "unknown"]
            if len(matches) != 1:
                raise _fail("policy endpoint must match one ready native A100 service")
            if _is_act(matches[0]) != _is_act(config):
                raise _fail("ready policy method family mismatch")
            if not _is_act(config):
                from benchmarks.b1k2026.inference.action_chunk import execution_identity, gripper_te_identity
                spec = matches[0].get("serve_spec") or matches[0]
                try:
                    identities.append(aa_policy_identity(dict(spec, external_process={
                        k: matches[0].get(k) for k in ('pid', 'start_ticks', 'host', 'port')})))
                except ValueError as exc:
                    raise _fail(str(exc)) from exc
                from benchmarks.b1k2026.task40_controls import controls, verify_service, K16
                selected = controls(config)
                try:
                    verify_service(spec, selected, stage_chunk=config.get('stage_chunk_ack') is True)
                except ValueError as exc:
                    raise _fail(str(exc)) from exc
                if config.get("stage_chunk_ack") is not True and spec.get("stage_chunk_ack") is not config.get("stage_chunk_ack"):
                    raise _fail("ready policy stage chunk ACK identity mismatch")
                if gripper_te_identity(spec) != gripper_te_identity(config):
                    raise _fail("ready policy gripper TE mode mismatch; select explicit matching mode")
                expected_execution = ("receeding_horizon", config["execution_steps"]) if "execution_steps" in config else ("temporal_ensemble", None)
                if selected and selected[K16]:
                    expected_execution = ("receeding_horizon", 16)
                if execution_identity(spec) != expected_execution:
                    raise _fail("ready policy action execution mismatch; explicitly select matching execution_steps")
                from benchmarks.b1k2026.inference.workbench import action_mux_settings_from_service
                try:
                    actual_mux = action_mux_settings_from_service(spec)
                except ValueError as exc:
                    raise _fail(str(exc)) from exc
                if actual_mux != config.get('action_mux'):
                    raise _fail('ready policy Action Mux settings mismatch')
            expected = config.get("checkpoint_sha256")
            actual = _checkpoint_hash("inference", matches[0])
            if expected and actual != expected:
                raise _fail("ready policy checkpoint hash mismatch")
        if any(item != identities[0] for item in identities):
            raise _fail('A/A requires one shared seeded service')
        return identities[0] if identities else None

    async def _resume_preview(self, request: dict[str, Any]) -> dict[str, Any]:
        """Use the existing native resume contract, never caller-defined paths.
        Resume the same training identity, not a new recipe or run.
        """
        if (set(request) - {"operation", "run_id", "reason", "discard_unsaved_steps", "hardware_resume"}
                or request.get("operation") != "resume"
                or not re.fullmatch(r"b1k2026__v0__v(?:00|01|02|03|04)__train[0-9]{3,}(?:__preflight[0-9]{3,})?", str(request.get("run_id", "")))):
            raise _fail("resume requires one canonical existing B1K2026 training ID")
        reason = request.get("reason")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 300:
            raise _fail("resume requires a concise explicit reason")
        discard = request.get("discard_unsaved_steps", False)
        if type(discard) is not bool:
            raise _fail("discard_unsaved_steps must be boolean")
        run = request["run_id"]
        detail = (await self.detail("training", run)).get("job") or {}
        resume = detail.get("resume") or {}
        early_complete = (detail.get("state") == "complete" and resume.get("continue_to_schedule_end") is True)
        if (detail.get("id") != run or detail.get("worker_alive") is not False
                or (detail.get("state") not in ("paused", "failed", "cancelled", "queued", "waiting_for_gpus") and not early_complete)
                or resume.get("available") is not True
                or (detail.get("queue") or {}).get("supervisor_alive") is True):
            raise _fail("native resume is unavailable or a supervisor/worker is still active")
        pending = resume.get("unsaved_steps", 0)
        if type(pending) is not int or pending < 0 or bool(pending) != discard:
            raise _fail("explicitly acknowledge the actual unsaved steps; no silent rollback")
        confirmation = resume.get("recovery_confirmation") or {}
        # Native continuation phases explicitly forbid queueing. Preserve the
        # advertised default, including False, rather than imposing a policy.
        enqueue = resume.get("default_enqueue", True)
        if type(enqueue) is not bool:
            raise _fail("native resume returned an invalid queue default")
        hardware = request.get("hardware_resume")
        if hardware is not None:
            if (not isinstance(hardware, dict) or set(hardware) != {"microbatch", "gradient_accumulation_steps", "data_preparation_workers", "data_prefetch_shards"}
                    or any(type(v) is not int for v in hardware.values()) or discard or (detail.get("state") != "paused" and not early_complete)):
                raise _fail("hardware resume requires explicit integers and an exact paused checkpoint")
            enqueue = False
        payload = {"run": run, "device": "a100", "benchmark": BENCHMARK,
                   "enqueue": enqueue, "preview": True, "reason": reason}
        if hardware is not None:
            payload["hardware_resume"] = hardware
        # Only use the checkpoint and source hashes returned by the exact native
        # job's own recovery affordance. No caller-supplied paths or source edits.
        for key in ("expected_checkpoint", "expected_adapter_source_sha256"):
            if key in confirmation:
                payload[key] = confirmation[key]
        if discard:
            if confirmation.get("discard_unsaved_steps") is not True:
                raise _fail("native recovery does not authorize unsaved-step rollback")
            payload["discard_unsaved_steps"] = True
        if detail.get("state") == "failed" and not resume.get("queue_restart") and not (
                payload.get("expected_checkpoint") and payload.get("expected_adapter_source_sha256")):
            raise _fail("failed training lacks native recovery identity")
        receipt = await self._post("training", "resume", payload)
        if receipt.get("state") != "preview" or receipt.get("run") != run:
            raise _fail("native resume preview identity mismatch", "invalid_response")
        if early_complete and (receipt.get("schedule_resume") or {}).get("scheduler_policy") != "retain-original":
            raise _fail("native preview did not retain original scheduler", "invalid_response")
        if hardware is not None:
            if receipt.get("hardware_resume") != hardware or not receipt.get("checkpoint") or not receipt.get("adapter_source_sha256"):
                raise _fail("native hardware preview lacks exact checkpoint and source", "invalid_response")
            payload["expected_checkpoint"] = receipt["checkpoint"]
            payload["expected_adapter_source_sha256"] = receipt["adapter_source_sha256"]
        digest = hashlib.sha256(_json({"kind": "training_resume", "request": request,
            "native_request": payload, "native_preview": receipt})).hexdigest()
        return {"ok": True, "status": "preview", "kind": "training", "operation": "resume",
                "preview_sha256": digest, "request": request, "native_request": payload,
                "native_preview": receipt}

    async def _queue_preview(self, request):
        if (set(request) != {"operation", "run", "config"}
                or request.get("operation") != "queue_checkpoint"
                or not re.fullmatch(r"b1k2026__v0__v(?:00|01|02|03|04)__train[0-9]{3,}(?:__append[0-9]{3,})?", str(request.get("run", "")))
                or not isinstance(request.get("config"), dict)):
            raise _fail("queue_checkpoint requires an exact formal run and selected checkpoint config")
        receipt = await self._post("training", "auto-evaluation/attach",
            dict(run=request["run"], config=request["config"], preview=True))
        if not receipt.get("expected_revision") or not receipt.get("plan_id"):
            raise _fail("native queue preview missing identity", "invalid_response")
        sha = hashlib.sha256(_json({"request": request, "native_preview": receipt})).hexdigest()
        return dict(ok=True, status="preview", kind="evaluation", operation="queue_checkpoint",
                    request=request, preview_sha256=sha, native_preview=receipt)

    async def _queue_recovery_preview(self, request):
        """Reviewed retry of unsubmitted checkpoint queue entries only."""
        required = {"operation", "plan_id", "recovery_request_id", "reason",
                    "retry_steps", "training_identity"}
        if (not required <= set(request) or set(request)-required-{"allocation"}
                or request.get("operation") != "recover_checkpoint_queue"
                or not re.fullmatch(r"[a-f0-9]{24}", str(request["plan_id"]))
                or not re.fullmatch(r"[A-Za-z0-9_-]{12,80}", str(request["recovery_request_id"]))
                or not isinstance(request["reason"], str) or not request["reason"].strip()
                or len(request["reason"]) > 300
                or not isinstance(request["retry_steps"], list)
                or not 1 <= len(request["retry_steps"]) <= 64
                or any(type(step) is not int or step <= 0 for step in request["retry_steps"])
                or len(set(request["retry_steps"])) != len(request["retry_steps"])
                or not isinstance(request["training_identity"], dict)
                or set(request["training_identity"]) != {"parent_checkpoint", "parent_checkpoint_sha256",
                    "parent_step", "data_manifest_sha256", "recipe_sha256"}
                or not isinstance(request.get("allocation", {}), dict)):
            raise _fail("recover_checkpoint_queue requires exact plan, retry steps and native training identity")
        payload = dict(plan_id=request["plan_id"], request_id=request["recovery_request_id"],
            reason=request["reason"], retry_steps=request["retry_steps"],
            training_identity=request["training_identity"], allocation=request.get("allocation", {}))
        receipt = await self._post("training", "auto-evaluation/recover", dict(payload, preview=True))
        if (receipt.get("plan_id") != request["plan_id"] or not receipt.get("expected_revision")
                or receipt.get("training_identity") != request["training_identity"]):
            raise _fail("native queue recovery preview identity mismatch", "invalid_response")
        # Native preview items contain observational timestamps. The durable
        # queue revision, exact identity, worker and configuration bind consent.
        stable = {k: receipt.get(k) for k in ("plan_id", "expected_revision",
                    "training_identity", "worker_pid", "config")}
        sha = hashlib.sha256(_json({"request": request, "native_preview": stable})).hexdigest()
        return dict(ok=True, status="preview", kind="evaluation", operation="recover_checkpoint_queue",
                    request=request, preview_sha256=sha, native_preview=receipt, native_request=payload)

    async def _stage_publication_preview(self, request):
        if (set(request) != {"operation", "job_id"} or request.get("operation") != "publish_stage_bundle"
                or not BENCHMARK_ID.fullmatch(str(request.get("job_id", "")))):
            raise _fail("publish_stage_bundle requires an exact completed certification job")
        receipt = await self._post("benchmark", "publish-stage-bundle",
                                   dict(job_id=request["job_id"], preview=True))
        if receipt.get("job_id") != request["job_id"] or not receipt.get("expected_revision"):
            raise _fail("stage publication preview lacks identity", "invalid_response")
        sha = hashlib.sha256(_json({"request": request, "native_preview": receipt})).hexdigest()
        return dict(ok=True, status="preview", kind="benchmark", operation="publish_stage_bundle",
                    request=request, preview_sha256=sha, native_preview=receipt)

    async def benchmark_queue(self, action, **parameters):
        return await self._post("benchmark", "queue", {"action": action, **parameters})

    @staticmethod
    def _grouped_native_request(request: dict[str, Any]) -> dict[str, Any]:
        required = {"kind", "mode", "gpu", "notes", "run_id", "step", "checkpoint_sha256",
                    "evaluation_job_id", "episode_key", "observation_tick", "observation_request_sha256"}
        if (not isinstance(request, dict) or set(request) not in (required, required | {"repeats"})
                or request.get("kind") != "b1k2026_offline_diagnostic"
                or request.get("mode") != "grouped_failure_anchor"):
            raise _fail("registered grouped failure anchor request required")
        native = dict(kind="n17_validation", mode="grouped_failure_anchor",
            benchmark=BENCHMARK, device="a100", run=request.get("run_id"), run_id=request.get("run_id"),
            step=request.get("step"), checkpoint_sha256=request.get("checkpoint_sha256"),
            gpu=request.get("gpu"), notes=request.get("notes"),
            evaluation_job_id=request.get("evaluation_job_id"), episode_key=request.get("episode_key"),
            observation_tick=request.get("observation_tick"),
            observation_request_sha256=request.get("observation_request_sha256"),
            repeats=request.get("repeats", 1))
        try:
            from benchmarks.b1k2026.grouped_offline_remote import validate_native_request
            validate_native_request(native)
        except (ValueError, TypeError) as exc:
            raise _fail(str(exc)) from exc
        return native

    async def _validation_post(self, action, native, **kwargs):
        """Retain native failure class and named registration, never raw stderr."""
        try:
            return await self._post('training', action, native, **kwargs)
        except WorkbenchError as exc:
            message = ('Native validation submission unconfirmed; inspect the exact registered job before retrying.'
                       if exc.code == 'submission_unknown' else 'Native validation request rejected or unavailable.')
            if exc.code != 'submission_unknown' and str(exc) in (
                    'grouped input differs from exact preview manifest',
                    'fixed validation manifest differs from frozen training manifest',
                    'fixed validation preview changed; obtain a fresh preview',
                    'fixed validation immutable source snapshot mismatch'):
                message = str(exc)
            registered = re.search(r'登记\s+([0-9a-f]{64})(?![0-9a-f])', str(exc))
            if registered and exc.code == 'submission_unknown':
                message += ' Registration: ' + registered[1]
            raise WorkbenchError(exc.code, message, status=exc.status) from None

    @staticmethod
    def _validation_receipt(row):
        config = row['config']
        result = dict(id=row['id'],kind=row['kind'],config={k:config[k] for k in (
            'kind','mode','gpu','training_run','run_id','step','checkpoint_sha256',
            'input_manifest_sha256','data_manifest_sha256','validation_sha256') if k in config})
        status=row.get('status')
        if status in ('starting','running','stopping','complete','failed','stopped','interrupted'):
            result['status']=status
        if type(row.get('returncode')) is int:
            result['returncode']=row['returncode']
        return dict(job=result)

    @staticmethod
    def _public_validation_preview(preview):
        # Raw remote environment is needed for the private binding only. Keep
        # the source fingerprint and scientific plan in the public preview.
        native=preview['native_preview']
        public={k:native[k] for k in ('config','stages','gpu','required_free_mb','ready','title','commands','source_files') if k in native}
        environment=native.get('environment') or {}
        public['source_environment_sha256']=hashlib.sha256(_json(environment)).hexdigest()
        pythonpath=environment.get('PYTHONPATH','')
        snapshot=pythonpath.split(':')[0].rsplit('/',1)[-1] if isinstance(pythonpath,str) else ''
        if re.fullmatch(r'[0-9a-f]{64}',snapshot):
            public['source_snapshot_sha256']=snapshot
        return dict(preview,native_preview=public)

    async def _grouped_preview(self, request: dict[str, Any]) -> dict[str, Any]:
        native = self._grouped_native_request(request)
        receipt = await self._validation_post("validation-preview", native)
        if not isinstance(receipt, dict) or not isinstance(receipt.get("config"), dict):
            raise _fail("A100 grouped validation preview lacks its registered plan", "invalid_response")
        config = receipt['config']
        stages = receipt.get('stages') or []
        spec = stages[0].get('spec') or {} if len(stages) == 1 else {}
        expected = dict(kind='b1k2026_grouped_remote', mode='grouped_failure_anchor', benchmark=BENCHMARK,
                        gpu=request['gpu'], run_id=request['run_id'], step=request['step'],
                        checkpoint_sha256=request['checkpoint_sha256'])
        anchor = {k: native[k] for k in ('evaluation_job_id','episode_key','observation_tick',
                                         'observation_request_sha256','repeats','run_id','step','checkpoint_sha256')}
        manifest = config.get('input_manifest_sha256')
        if (any(config.get(k) != v or type(config.get(k)) is not type(v) for k,v in expected.items())
                or not isinstance(manifest,str) or not re.fullmatch(r'[0-9a-f]{64}',manifest)
                or spec.get('grouped_input_manifest_sha256') != manifest
                or any(spec.get(k) != v or type(spec.get(k)) is not type(v) for k,v in anchor.items())):
            raise _fail('grouped A100 preview identity incomplete or inconsistent', 'invalid_response')
        environment = receipt.get('environment') or {}
        if (not isinstance(environment.get('PYTHONPATH'),str) or not environment['PYTHONPATH']
                or type(receipt.get('ready')) is not bool or receipt.get('required_free_mb') != 22000):
            raise _fail('grouped A100 source or resource preview missing','invalid_response')
        digest = hashlib.sha256(_json(dict(request=request, config=config, stages=stages, environment=environment))).hexdigest()
        return dict(ok=True, status="preview", kind="benchmark", operation="grouped_failure_anchor",
                    preview_sha256=digest, request=request, native_request=native, native_preview=receipt)

    async def _fixed_heldout_preview(self, request):
        from benchmarks.b1k2026.training.validation import FIXED_MODE, PROTOCOL, FIXED_VALIDATION_EPISODES
        required = {'mode','run_id','step','checkpoint_sha256','data_manifest_sha256','gpu','notes','submission_id'}
        if (not isinstance(request, dict) or set(request) != required
                or request['mode'] != FIXED_MODE
                or not isinstance(request['submission_id'], str)
                or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,96}', request['submission_id'])
                or not re.fullmatch(r'b1k2026__v0__v(?:00|01|02|03|04)__train[0-9]{3,}', str(request['run_id']))
                or type(request['step']) is not int or request['step'] < 1
                or type(request['gpu']) is not int or request['gpu'] not in range(4)
                or not all(isinstance(request[k], str) and re.fullmatch(r'[a-f0-9]{64}', request[k])
                           for k in ('checkpoint_sha256','data_manifest_sha256'))
                or not isinstance(request['notes'], str) or not 1 <= len(request['notes'].strip()) <= 500):
            raise _fail('exact fixed held-out validation run, step, SHA identities and A100 GPU required')
        native = dict(kind='n17_validation', mode=FIXED_MODE, benchmark=BENCHMARK, device='a100',
            run=request['run_id'], step=request['step'], gpu=request['gpu'], notes=request['notes'],
            expected_checkpoint_sha256=request['checkpoint_sha256'],
            expected_data_manifest_sha256=request['data_manifest_sha256'])
        receipt = await self._validation_post('validation-preview', native)
        config = receipt.get('config') or {}
        stages = receipt.get('stages') or []
        spec = stages[0].get('spec') or {} if len(stages) == 1 else {}
        digest = config.get('validation_sha256')
        if (config.get('mode') != FIXED_MODE or config.get('protocol') != PROTOCOL
                or config.get('training_run') != request['run_id'] or config.get('step') != request['step']
                or config.get('gpu') != request['gpu'] or config.get('checkpoint_sha256') != request['checkpoint_sha256']
                or config.get('data_manifest_sha256') != request['data_manifest_sha256']
                or config.get('validation_episodes') != FIXED_VALIDATION_EPISODES
                or config.get('episodes') != 20 or config.get('anchors_per_episode') != 5 or config.get('seed') != 42
                or spec.get('processor_sha256') != config.get('processor_sha256')
                or set(spec.get('processor_sha256') or {}) != {'processor_config.json','statistics.json'}
                or not all(isinstance(v, str) and re.fullmatch(r'[a-f0-9]{64}', v) for v in spec['processor_sha256'].values())
                or not spec.get('source_sha256') or spec.get('checkpoint_sha256') != request['checkpoint_sha256']
                or not re.fullmatch(r'[a-f0-9]{64}', str(spec.get('source_snapshot_sha256','')))
                or not re.fullmatch(r'[a-f0-9]{40}', str(spec.get('source_commit','')))
                or spec.get('data_manifest_sha256') != request['data_manifest_sha256']
                or receipt.get('required_free_mb') != 20000 or type(receipt.get('ready')) is not bool
                or not isinstance(digest, str) or not re.fullmatch(r'[a-f0-9]{64}', digest)):
            raise _fail('native fixed validation preview lacks the exact held-out binding', 'invalid_response')
        frozen = dict(config=config.copy(), stages=stages)
        frozen['config'].pop('validation_sha256')
        observed = hashlib.sha256(json.dumps(frozen,sort_keys=True,ensure_ascii=False,
                             separators=(',', ':'),allow_nan=False).encode()).hexdigest()
        if observed != digest:
            raise _fail('native fixed validation preview digest mismatch', 'invalid_response')
        return dict(ok=True,status='preview',kind='benchmark',operation=FIXED_MODE,
                    preview_sha256=hashlib.sha256(_json(dict(request=request,validation_sha256=digest))).hexdigest(),
                    request=request,native_request=native,native_preview=receipt)

    @staticmethod
    def _queued_benchmark(request):
        if not isinstance(request, dict) or set(request) != {"operation", "request"}:
            raise _fail("queue_when_available needs only the exact native benchmark request")
        return _benchmark_config(request["request"])

    async def preview(self, kind: str, request: dict[str, Any]) -> dict[str, Any]:
        if kind == "benchmark" and isinstance(request, dict) and request.get("mode") == "fixed_heldout":
            return self._public_validation_preview(await self._fixed_heldout_preview(request))
        if kind == "benchmark" and isinstance(request, dict) and request.get("mode") == "grouped_failure_anchor":
            return self._public_validation_preview(await self._grouped_preview(request))
        if kind == "benchmark" and isinstance(request, dict) and request.get("operation") == "queue_when_available":
            native = self._queued_benchmark(request)
            result = await self.benchmark_queue("preview", request=native)
            if not isinstance(result.get("preview_sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", result["preview_sha256"]):
                raise _fail("resource wait preview has no exact frozen digest", "invalid_response")
            return {**result, "kind": kind, "operation": "queue_when_available", "request": native}
        if kind == "benchmark" and isinstance(request, dict) and request.get("operation") == "publish_stage_bundle":
            return await self._stage_publication_preview(request)
        if kind == "evaluation" and isinstance(request, dict) and request.get("operation") == "queue_checkpoint":
            return await self._queue_preview(request)
        if kind == "evaluation" and isinstance(request, dict) and request.get("operation") == "recover_checkpoint_queue":
            return await self._queue_recovery_preview(request)
        if kind == "training" and isinstance(request, dict) and request.get("operation") == "resume":
            return await self._resume_preview(request)
        config = _request_config(kind, request)
        if kind == "evaluation":
            ready_binding = await self._check_policy(config)
        # Only the explicit A3 mass mode delegates opt-in concurrency to
        # the local capacity gate. Existing jobs are never stopped or reclaimed.
        if (kind=="benchmark" and config.get("mode") in ("task40_load_readback_v1",WARM_AA_MODE)
                and not (config.get("phase")=="mass_only" and config.get("allow_a3_concurrency") is True)):
            evaluations=await self._rows("evaluation")
            for row in evaluations:
                maybe=_summary("evaluation",row)
                if maybe.get("active") and (maybe.get("device") not in ("a100","remote","a6000")
                                              and (not maybe.get("gpus") or str(config["gpu"]) in {str(x) for x in maybe["gpus"]})):
                    raise _fail("selected GPU may have active native evaluation; no engineering submission","gpu_busy")
        receipt = await self._post(kind, "preview", config)
        if kind == 'evaluation':
            from benchmarks.b1k2026.evaluation.full_scene_protocol import aa_policy_identity
            try:
                resolved = aa_policy_identity((receipt.get('plan') or receipt).get('policy_identity'))
            except ValueError as exc:
                raise _fail(str(exc)) from exc
            if resolved != ready_binding:
                raise _fail('A/A service changed during policy selection')
        return {"ok": True, "status": "preview", "kind": kind,
                "preview_sha256": _preview_digest(kind, config, receipt),
                "request": config, "native_preview": receipt}

    async def start(self, kind: str, request: dict[str, Any], preview_sha256: str,
                    *, submission_request_id: str | None = None) -> dict[str, Any]:
        if kind == 'benchmark' and isinstance(request, dict) and request.get('mode') == 'fixed_heldout':
            preview = await self._fixed_heldout_preview(request)
            if preview['preview_sha256'] != preview_sha256:
                raise _fail('fixed validation binding changed; obtain a fresh preview', 'preview_mismatch')
            if preview['native_preview']['ready'] is not True:
                raise _fail('fixed validation selected GPU lacks 20000 MiB', 'gpu_busy')
            native = dict(preview['native_request'], expected_validation_sha256=preview['native_preview']['config']['validation_sha256'])
            receipt = await self._validation_post('validation-start',native,
                                       submission_key='heldout:'+request['submission_id'])
            nested = receipt.get('job') if isinstance(receipt.get('job'),dict) else {}
            plan = receipt.get('plan') if isinstance(receipt.get('plan'),dict) else {}
            job_id = nested.get('id')
            expected = preview['native_preview']
            if (not isinstance(job_id,str) or not BENCHMARK_ID.fullmatch(job_id)
                    or any(receipt.get(k) not in (None,job_id) for k in ('id','job_id'))
                    or nested.get('kind') != 'n17_validation' or nested.get('config') != expected['config']
                    or plan.get('id') != job_id or plan.get('config') != expected['config']
                    or plan.get('stages') != expected['stages']):
                raise _fail('fixed validation submission identity unconfirmed; inspect training inventory', 'submission_unknown')
            return dict(ok=True,status='submitted',kind='benchmark',operation='fixed_heldout',
                        job_id=job_id,training_run=request['run_id'],native_receipt=self._validation_receipt(nested),
                        note='Read this training run validation_jobs and validation artifacts; submission is not completion.')
        if kind == "benchmark" and isinstance(request, dict) and request.get("mode") == "grouped_failure_anchor":
            if not isinstance(submission_request_id, str) or not submission_request_id:
                raise _fail("grouped native validation requires a unique submission request ID")
            preview = await self._grouped_preview(request)
            if preview["preview_sha256"] != preview_sha256:
                raise _fail("grouped source, checkpoint or A100 plan changed; obtain a fresh preview", "preview_mismatch")
            if preview['native_preview']['ready'] is not True:
                raise _fail('grouped A100 selected GPU lacks 22000 MiB','gpu_busy')
            native = dict(preview['native_request'], expected_grouped_input_manifest_sha256=
                          preview['native_preview']['config']['input_manifest_sha256'])
            receipt = await self._validation_post("validation-start", native,
                                       submission_key="grouped:" + submission_request_id)
            row = receipt.get('job') if isinstance(receipt.get('job'),dict) else {}
            plan = receipt.get('plan') if isinstance(receipt.get('plan'),dict) else {}
            job_id = row.get('id')
            expected = preview['native_preview']
            if (not isinstance(job_id,str) or not BENCHMARK_ID.fullmatch(job_id)
                    or any(receipt.get(k) not in (None,job_id) for k in ('id','job_id'))
                    or row.get('kind') != 'b1k2026_grouped_remote'
                    or row.get('config') != expected['config'] or plan.get('id') != job_id
                    or plan.get('config') != expected['config'] or plan.get('stages') != expected['stages']
                    or plan.get('environment') != expected['environment']):
                raise _fail("grouped A100 submission identity unconfirmed; inspect inventory", "submission_unknown")
            return dict(ok=True, status="submitted", kind="benchmark", operation="grouped_failure_anchor",
                        job_id=job_id, native_receipt=self._validation_receipt(row),
                        note="Native decode submission is not proof of running or model success.")
        if kind == "benchmark" and isinstance(request, dict) and request.get("operation") == "queue_when_available":
            native = self._queued_benchmark(request)
            if not isinstance(submission_request_id, str) or not isinstance(preview_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", preview_sha256):
                raise _fail("resource wait requires a request ID and matching frozen preview")
            # Workbench revalidates the digest and freezes the native intent;
            # an accepted queue receipt is not a running evaluation.
            result = await self.benchmark_queue("enqueue", request=native,
                request_id=submission_request_id, preview_sha256=preview_sha256)
            row = result.get("queue")
            if not isinstance(row, dict) or row.get("request_id") != submission_request_id:
                raise _fail("resource wait receipt identity is unconfirmed", "submission_unknown")
            return result
        if kind == "benchmark" and isinstance(request, dict) and request.get("operation") == "publish_stage_bundle":
            preview = await self._stage_publication_preview(request)
            if preview["preview_sha256"] != preview_sha256:
                raise _fail("stage publication changed; obtain fresh preview", "preview_mismatch")
            native = preview["native_preview"]
            receipt = await self._post("benchmark", "publish-stage-bundle",
                dict(job_id=request["job_id"], preview=False, expected_revision=native["expected_revision"]))
            if receipt.get("state") != "published" or receipt.get("job_id") != request["job_id"]:
                raise _fail("stage publication receipt mismatch; inspect stage registry", "submission_unknown")
            return dict(ok=True, status="published", kind="benchmark", operation="publish_stage_bundle",
                        job_id=request["job_id"], native_receipt=receipt)
        if kind == "evaluation" and isinstance(request, dict) and request.get("operation") == "recover_checkpoint_queue":
            preview = await self._queue_recovery_preview(request)
            if preview["preview_sha256"] != preview_sha256:
                raise _fail("queue recovery identity changed; obtain fresh preview", "preview_mismatch")
            receipt = await self._post("training", "auto-evaluation/recover", dict(
                preview["native_request"], preview=False, confirm=True,
                expected_revision=preview["native_preview"]["expected_revision"]))
            if receipt.get("id") != request["plan_id"]:
                raise _fail("queue recovery receipt identity mismatch; inspect queue before retrying", "submission_unknown")
            return dict(ok=True, status="queued", kind="evaluation", operation="recover_checkpoint_queue",
                        job_id=receipt["id"], native_receipt=receipt)
        if kind == "evaluation" and isinstance(request, dict) and request.get("operation") == "queue_checkpoint":
            preview = await self._queue_preview(request)
            if preview["preview_sha256"] != preview_sha256:
                raise _fail("queue request or training identity changed; obtain fresh preview", "preview_mismatch")
            native = preview["native_preview"]
            receipt = await self._post("training", "auto-evaluation/attach",
                dict(run=request["run"], config=request["config"], preview=False,
                     expected_revision=native["expected_revision"]))
            if receipt.get("id") != native["plan_id"] or receipt.get("run") != request["run"]:
                raise _fail("queue receipt identity mismatch; inspect queue before retrying", "submission_unknown")
            return dict(ok=True, status="queued", kind="evaluation", operation="queue_checkpoint",
                        job_id=receipt["id"], native_receipt=receipt,
                        note="Persistent queue saved; starts when checkpoint and resources are ready.")
        if kind == "training" and isinstance(request, dict) and request.get("operation") == "resume":
            preview = await self._resume_preview(request)
            if preview["preview_sha256"] != preview_sha256:
                raise _fail("resume state or checkpoint changed; obtain a fresh preview", "preview_mismatch")
            payload = dict(preview["native_request"], preview=False)
            receipt = await self._post("training", "resume", payload)
            actual = _identity("training", receipt)
            if actual != request["run_id"]:
                raise _fail("native resume receipt missing exact identity; inspect inventory; do not retry",
                            "submission_unknown")
            return {"ok": True, "status": "submitted", "kind": "training", "operation": "resume",
                    "job_id": actual, "native_receipt": receipt,
                    "note": "Resume submission is not proof of running or first new step."}
        config = _request_config(kind, request)
        # Re-run the authoritative native validator. No cached preview bypasses it.
        preview = await self.preview(kind, config)
        if preview["preview_sha256"] != preview_sha256:
            raise _fail("request or checkpoint changed; obtain a fresh preview", "preview_mismatch")
        launch={}
        if kind=="benchmark" and config.get("mode")==WARM_AA_MODE:
            if not isinstance(submission_request_id,str) or not submission_request_id:
                raise _fail("registered same-scene validation requires its request ID")
            launch["submission_key"]="same-scene:"+submission_request_id
        payload = config
        if kind == "benchmark" and _frame0_bound(config):
            native = preview.get("native_preview") or {}
            stages = native.get("stages") or []
            spec = (stages[0].get("spec") or {}) if len(stages) == 1 else {}
            binding = spec.get("frame0_contract_sha256")
            if not isinstance(binding, str) or not re.fullmatch(r"[a-f0-9]{64}", binding):
                raise _fail("frame-0 preview has no frozen prepare contract", "invalid_response")
            payload = {**config, "expected_frame0_contract_sha256": binding}
        if kind == "evaluation" and config.get("local_full_three") is True:
            from workbench.jobs.evaluation_registration import LOCAL_FULL_THREE_SHA
            if not isinstance(submission_request_id, str) or not submission_request_id:
                raise _fail("registered local_full_three requires its request ID")
            native = preview["native_preview"]
            binding = (native.get("plan") or native)[LOCAL_FULL_THREE_SHA]
            payload = {**config, LOCAL_FULL_THREE_SHA: binding}
            launch["submission_key"] = submission_request_id
        if kind=="evaluation" and "navigation_observation_mode" in config:
            native=preview["native_preview"]
            window_binding=(native.get("plan") or native)["navigation_observation_sha256"]
            payload={**config,"expected_navigation_observation_sha256":window_binding}
        if kind=='evaluation' and config.get('stage_base_pose') is not None:
            native=preview['native_preview']
            pose_binding=(native.get('plan') or native)['stage_base_pose_sha256']
            payload={**config,'expected_stage_base_pose_sha256':pose_binding}
        if kind=="evaluation" and config.get("stage_chunk_ack") is True:
            native=preview["native_preview"]
            chunk_binding=(native.get("plan") or native)["stage_chunk_sha256"]
            payload={**config,"expected_stage_chunk_sha256":chunk_binding}
        if kind == 'evaluation':
            native = preview['native_preview']
            aa_binding = (native.get('plan') or native).get('aa_service_sha256')
            if aa_binding is not None:
                payload = {**payload, 'expected_aa_service_sha256': aa_binding}
        receipt = await self._post(kind, "start", payload, **launch)
        if kind == 'evaluation' and receipt.get('aa_service_sha256') != aa_binding:
            raise _fail('A/A service identity unconfirmed; inspect inventory; do not retry', 'submission_unknown')
        if kind in ("evaluation", "inference"):
            from benchmarks.b1k2026.task40_controls import controls
            selected = controls(config)
            if selected and (receipt.get("task40_controls") if kind == "evaluation" else
                    controls(receipt.get("serve_spec") or {})) != selected:
                raise _fail("full Task40 controls missing or changed in start receipt; inspect inventory", "submission_unknown")
        if kind=="evaluation" and config.get("stage_chunk_ack") is True and receipt.get("stage_chunk_sha256")!=chunk_binding:
            raise _fail("stage chunk receipt identity unconfirmed; inspect inventory; do not retry","submission_unknown")
        if kind=='evaluation' and config.get('stage_base_pose') is not None and receipt.get('stage_base_pose_sha256')!=pose_binding:
            raise _fail('base pose receipt identity unconfirmed; inspect inventory; do not retry','submission_unknown')
        if kind=="evaluation" and "navigation_observation_mode" in config and (
                receipt.get("navigation_observation_sha256")!=window_binding
                or receipt.get("navigation_observation_mode")!=config["navigation_observation_mode"]):
            raise _fail("navigation observation receipt identity unconfirmed; inspect inventory; do not retry","submission_unknown")
        if kind == "evaluation" and config.get("local_full_three") is True and receipt.get(LOCAL_FULL_THREE_SHA) != binding:
            raise _fail("local_full_three registration identity unconfirmed; inspect inventory",
                        "submission_unknown")
        if kind in ("benchmark","evaluation","inference") and _identity(kind, receipt) == "unknown":
            raise _fail("Native start receipt missing exact job identity; inspect inventory; do not retry",
                        "submission_unknown")
        if kind == "training" and _identity(kind, receipt) != config["run_id"]:
            raise _fail("Native training receipt missing exact run identity; inspect inventory; do not retry", "submission_unknown")
        expected = _checkpoint_hash(kind, preview["native_preview"])
        actual = _checkpoint_hash(kind, receipt)
        if expected and actual and actual != expected:
            raise _fail("Native receipt identity changed; inspect inventory; do not retry",
                        "submission_unknown")
        return {"ok": True, "status": "submitted", "kind": kind,
                "job_id": _identity(kind, receipt), "native_receipt": receipt,
                "note": "Submission is not proof of running, first step or completion."}

    async def detail(self, kind: str, job_id: str) -> dict[str, Any]:
        row = await self._find(kind, job_id)
        result = _summary(kind, row)
        if kind == "training":
            run = row.get("run") or row.get("training_run_id") or job_id
            detail = await self.workbench._request("/api/training/detail",
                params={"benchmark": BENCHMARK, "device": DEVICES[kind], "run": run})
            if not isinstance(detail, dict):
                raise _fail("training detail is not an object", "invalid_response")
            for key in ("metrics", "losses", "checkpoints", "validation", "validations",
                        "grouped_offline_jobs", "grouped_offline_results", "validation_jobs"):
                if isinstance(detail.get(key), list):
                    if key == 'grouped_offline_jobs':
                        from benchmarks.b1k2026.training.validation_workbench import safe_grouped_job
                        result[key] = [safe_grouped_job(r) for r in detail[key][-100:] if isinstance(r,dict)]
                    else:
                        result[key] = detail[key][-100:]
            detail_job = detail.get("job") or {}
            if isinstance(detail_job, dict):
                for key in ("resume", "additional_training", "queue", "error"):
                    if key in detail_job:
                        result[key] = detail_job[key]
            for key in ("epoch_progress", "checkpoint_index", "log_tail", "timing"):
                if key in detail:
                    result[key] = detail[key][-12000:] if isinstance(detail[key], str) else detail[key]
            # ACT native detail names the actual text field "log", while
            # the summary's log field is only the path. Never read a supplied path.
            if not result.get("log_tail") and isinstance(detail.get("log"), str):
                result["log_tail"] = detail["log"][-12000:]
        elif kind == "benchmark":
            detail = await self.workbench._request("/api/benchmarks/detail", params={"run": job_id})
            if not isinstance(detail, dict) or _identity(kind, detail) != job_id:
                raise _fail("native benchmark detail identity mismatch", "invalid_response")
            result = _summary(kind, _benchmark_row(detail))
            result["log_tail"] = str(detail.get("log") or "")[-12000:]
            plan = detail.get("plan") or {}
            result["source_digest"] = plan.get("source_digest")
            result["output"] = str(PROJECT / "outputs/benchmarks/web" / job_id)
            result["reports"] = []
            remaining = 48000
            for report in (detail.get("reports") or [])[:20]:
                if not isinstance(report, dict):
                    continue
                size = len(_json(report))
                if size <= remaining:
                    result["reports"].append(report)
                    remaining -= size
                else:
                    data = report.get("data")
                    if not isinstance(data, dict):
                        data = {}
                    summary = {k: data[k] for k in
                        ("protocol", "passed", "valid", "success", "worker_pid",
                         "control_steps", "forward_calls", "forward_seeds_completed",
                         "capture_valid", "render_receipt_sha256", "errors", "remote_output")
                        if k in data}
                    if len(_json(summary)) > 2000:
                        summary = {"passed": data.get("passed"), "valid": data.get("valid")}
                    result["reports"].append({"name": report.get("name"),
                        "data": summary, "truncated": True, "original_bytes": size})
            result["report_count"] = len(detail.get("reports") or [])
        elif kind == "evaluation":
            try:
                from .evaluation_logs import read_evaluation_logs
            except ImportError:
                from evaluation_logs import read_evaluation_logs
            try:
                runtime = read_evaluation_logs(PROJECT, row, job_id)
            except OSError:
                runtime = None
            if runtime:
                if not runtime["log_tail"]:
                    runtime.pop("log_tail")
                result.update(runtime)
            records = row.get("stage_records")
            if not isinstance(records, list):
                records = row.get("native_metrics")
            if isinstance(records, list):
                allowed = ("episode", "episode_id", "instance", "seed", "valid",
                           "success", "sequence_success", "termination_reason",
                           "physical_steps", "steps", "task_progress")
                result["episodes"] = [{k: r[k] for k in allowed if k in r}
                    for r in records[-100:] if isinstance(r, dict)]
        from workbench.mcp.failure_analysis import classify_job
        failure=classify_job(result)
        if failure is not None:
            result["failure_analysis"]=failure
        return {"ok": True, "status": "ok", "job": result}

    async def stop(self, kind: str, job_id: str) -> dict[str, Any]:
        if kind == "benchmark" and isinstance(job_id, str) and BENCHMARK_ID.fullmatch(job_id):
            known = [row for row in await self._rows("benchmark") if _identity("benchmark", row) == job_id]
            if not known:
                receipt = await self._post("training", "validation-stop", {
                    "benchmark": BENCHMARK, "device": "a100", "mode": "grouped_failure_anchor", "job_id": job_id,
                })
                return {"ok": True, "status": "stop_requested", "kind": "benchmark",
                        "job_id": job_id, "native_receipt": receipt,
                        "note": "Verify the exact grouped native job reached a terminal state."}
        row = await self._find(kind, job_id)
        device = row.get("device") or DEVICES[kind]
        if kind == "evaluation" and device not in ("local", "a6000"):
            raise _fail("evaluation device identity is incomplete")
        config = {"benchmark": BENCHMARK, "device": device}
        state = str(row.get("state") or row.get("status"))
        if kind == "training":
            if state not in ("running", "starting") or row.get("worker_alive") is not True:
                raise _fail("only a live training job may be paused at the next checkpoint")
            config.update(run=row.get("run") or row.get("training_run_id") or job_id,
                          next_checkpoint=True)
            if _is_act(row):
                # ACT currently has no scheduled checkpoint-boundary pause.
                # Do not disguise an immediate stop as a GR00T safe pause.
                raise _fail("ACT checkpoint-preserving pause is not yet supported")
        elif kind == "inference":
            if state not in ("ready", "loading"):
                raise _fail("only a live inference service may be stopped")
            for key in ("pid", "start_ticks", "port", "checkpoint"):
                if row.get(key) is None:
                    raise _fail("native process identity incomplete")
                config[key] = row[key]
            if _is_act(row):
                config["method_family"] = "ACT"
                if isinstance(config["checkpoint"], dict):
                    config["checkpoint"] = config["checkpoint"].get("path")
                if not isinstance(config["checkpoint"], str) or not config["checkpoint"]:
                    raise _fail("ACT checkpoint identity missing")
        elif kind == "benchmark":
            if state not in ("starting", "running", "stopping"):
                raise _fail("only an active native benchmark may be stopped")
            config = {"run": job_id}
        else:
            if state not in ("running", "starting"):
                raise _fail("only an active evaluation may be paused")
            config["run"] = _evaluation_reference(row)
        receipt = await self._post(kind, "pause" if kind == "evaluation" else "stop", config)
        return {"ok": True, "status": "stop_requested", "kind": kind,
                "job_id": job_id, "native_receipt": receipt,
                "note": "Verify terminal state before releasing resources."}
