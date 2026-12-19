"""Bounded combined expert/CPU screen routing, with no native GPU process."""
from copy import deepcopy
import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from benchmarks.b1k2026.simulation import restore_probe
from workbench.jobs.benchmarks import BenchmarkManager
from workbench.jobs.registered_benchmarks import RegisteredBenchmarkManager
from workbench.mcp.job_control import EXPERT_SE3_CANDIDATE, _preview_digest, _request_config
from workbench.mcp.workbench_client import WorkbenchError
from test_task40_expert_door_se3_routing import (
    REQUEST as OLD_REQUEST, RUNNER as OLD_RUNNER, REFERENCE, fake_spec as old_spec,
)

NAMESPACE = "benchmarks/b1k2026/simulation"
MODULE = "benchmarks.b1k2026.simulation.expert_se3_candidate"
RUNNER = f"{NAMESPACE}/expert_se3_candidate.py"
SOLVER = f"{NAMESPACE}/expert_se3_candidate_screen.py"
REQUEST = dict(OLD_REQUEST, mode=EXPERT_SE3_CANDIDATE)


def spec(tmp_path):
    value = old_spec(tmp_path)
    value.update(protocol="task40-expert-se3-candidate-v1", modes=[EXPERT_SE3_CANDIDATE],
                 python="/nvme3/envs/b1k2026-sim/bin/python")
    value["certificate"]["candidate_native_cpu_ready"]=True
    value["source_sha256"].update({RUNNER: "7"*64, SOLVER: "8"*64})
    return value


def test_combined_exact_fields_and_register_once(tmp_path):
    manager = RegisteredBenchmarkManager(tmp_path)
    prepare = Mock(return_value={"ready": True, "config": REQUEST})
    start = Mock(return_value={"job": {"id": "20261220-010000-ab123456"}})
    with patch.dict(sys.modules, {MODULE: SimpleNamespace(prepare=prepare)}), \
            patch.object(BenchmarkManager, "start", start):
        for _ in range(2):
            assert manager.start(REQUEST, submission_key="same-fixed-combined-id")["job"]["id"] == "20261220-010000-ab123456"
    prepare.assert_called_once_with(manager, REQUEST)
    start.assert_called_once()
    assert _request_config("benchmark", REQUEST) == REQUEST
    for change in (dict(gpu=1), dict(episode=8191), dict(seed=43), dict(solver_attempts=2),
                   dict(max_actions=430), dict(candidate_path="/not-used")):
        with pytest.raises(WorkbenchError):
            _request_config("benchmark", dict(REQUEST, **change))


def test_combined_preview_pins_positive_candidate_and_cpu_sources(tmp_path):
    plan = {"plan": {"stages": [{"name": "fixed", "spec": spec(tmp_path)}]}}
    key = _preview_digest("benchmark", REQUEST, plan)
    for change in ("python","probe"):
        drifted=deepcopy(plan)
        item=drifted["plan"]["stages"][0]["spec"]
        if change=="python":
            item["python"]="/wrong/python"
        else:
            item["certificate"]["candidate_native_cpu_ready"]=False
        with pytest.raises(WorkbenchError):
            _preview_digest("benchmark", REQUEST, drifted)
    for source in (OLD_RUNNER, RUNNER, SOLVER):
        drifted = deepcopy(plan)
        objects = drifted["plan"]["stages"][0]["spec"]["source_sha256"]
        objects[source] = "0"*64
        assert _preview_digest("benchmark", REQUEST, drifted) != key
        del objects[source]
        with pytest.raises(WorkbenchError):
            _preview_digest("benchmark", REQUEST, drifted)
    wrong = deepcopy(plan)
    wrong["plan"]["stages"][0]["spec"]["protocol"] = old_spec(tmp_path)["protocol"]
    with pytest.raises(WorkbenchError):
        _preview_digest("benchmark", REQUEST, wrong)


def solver(state, attempts, **fields):
    return dict(state=state, attempted=attempts>0, solver_attempts=attempts,
                authorize_simulation_followup=False, physical_pair_released=False,
                collision_evidence=False, **fields)


def positive_report(p, coordinate=True, byte_equal=True, contact=True):
    def method(passes):
        return dict(both_hands_pass=passes, **{side: dict(
            passes_unchanged_gate=passes, full_peak_orientation_rad=.03,
            full_peak_position_m=.010 if passes else .020) for side in ("left","right")})
    return dict(passed=True, actual_physics=True, engineering_complete=True, phase="complete",
        control_steps=429, state_count=430, frame_interval=[780,1209], reference_sha256=REFERENCE,
        snapshot_sha256=p["snapshot_sha256"], raw_trace_retained=False, readback_stream_sha256="a"*64,
        coordinate_both_hands_gate=coordinate,
        coordinate_comparison=dict(se2_legacy_axes=method(False),se2_fixed_eef_axes=method(False),
                                   se3_fixed_eef_axes=method(coordinate)),
        restore=dict(roundtrip=True,stability=True),
        reference=dict(old_tcp_sha256=REFERENCE,new_tcp_sha256=REFERENCE if byte_equal else "2"*64,
            byte_equal_to_old_430_tcp=byte_equal,same_registered_sources=True,
            original_contact_and_hold_gate=contact, terminal_15_tick_hold=contact,
            first_right_finger_door_link_closed_command_tick=197 if contact else None,
            first_goal_angle_tick=394 if contact else None),
        source_identity=dict(episode=8180,split="validation",seed=42,control_hz=30,physics_hz=120,
            capture_job=REQUEST["capture_job"],digest_bound_to_official_certification=True,
            runtime_identity_matches_certification=True, historical_certificate_provenance_only=True,
            raw_sha256=p["requests"]["requests"][0]["raw_sha256"],
            original_native_expert_job=p["certificate"]["original_native_expert_job"],
            original_native_expert_sha256=p["certificate"]["original_native_expert_sha256"],
            scene_sha256=p["expert_runtime_identity"]["scene_sha256"],
            controller_sha256=p["expert_runtime_identity"]["controller_sha256"],
            expert_certificate_sha256=p["expert_certificate_sha256"],
            original_full_action_sha256=p["expert_action_sha256"],
            registry_sha256=p["registry_sha256"],behavior_revision=p["behavior_revision"]))


@pytest.mark.parametrize("coordinate,byte_equal,contact,screen,code,expected", [
    (True, True, True, solver("budget_rejected",1,reason="net_endpoint_budget_empty"),0,True),
    (True, True, True, solver("kinematic_candidate_only",1,candidate_sha256="1"*64,max_lateral_m=.055),0,True),
    (True, True, True, solver("candidate_analysis_error",1),1,False),
    (True, True, True, solver("ik_rejected",1,reason="joint_solve_nonfinite"),0,False),
    (True, True, True, solver("not_attempted_positive_control",0),0,False),
    (True, True, True, solver("budget_rejected",2),0,False),
    (False, True, True, solver("not_attempted_positive_control",0),0,True),
    (True, False, True, solver("not_attempted_positive_control",0),0,True),
    (True, True, False, solver("not_attempted_positive_control",0),0,True),
    (True, False, True, solver("budget_rejected",1),0,False),
])
def test_combined_completion_keeps_verified_positive_after_solver_fault(
        tmp_path, coordinate, byte_equal, contact, screen, code, expected):
    request_spec = spec(tmp_path)
    spec_path, output = tmp_path/"spec.json", tmp_path/"restore.json"
    spec_path.write_text(json.dumps(request_spec))
    child = positive_report(request_spec, coordinate, byte_equal, contact)
    child.update(passed=code==0, candidate_screen=screen)
    child_report = tmp_path/f"restore.{EXPERT_SE3_CANDIDATE}.json"
    child_report.write_text(json.dumps(child))
    process = Mock()
    sources = request_spec["source_sha256"]
    def digest(path):
        return next((h for name,h in sources.items() if str(path).endswith(name)), "f"*64)
    with patch.object(sys,"argv",["restore_probe","--spec",str(spec_path),"--output",str(output)]), \
            patch("benchmarks.b1k2026.data.manifest.digest",side_effect=digest), \
            patch("benchmarks.b1k2026.simulation.environment.prepare_isolated_isaac_apps"), \
            patch.object(restore_probe.signal,"signal"), \
            patch.object(restore_probe,"_wait_expert",return_value=code), \
            patch.object(restore_probe.subprocess,"Popen",return_value=process) as spawn:
        assert restore_probe.main() == (0 if expected else 1)
    spawn.assert_called_once()
    assert spawn.call_args.args[0][-1] == EXPERT_SE3_CANDIDATE
    assert spawn.call_args.kwargs["stdout"] == spawn.call_args.kwargs["stderr"] == subprocess.DEVNULL
    result = json.loads(output.read_text())
    assert result["passed"] is expected and result["execution_verified"] is False
    assert "certified_stage_ids" not in result
    detail = result["expert_se3_candidate_diagnostic"]
    assert detail["engineering_complete"] is True
    assert detail["positive_control_gate"] is (coordinate and byte_equal and contact)
    assert detail["coordinate_both_hands_gate"] is coordinate
    assert detail["combination_complete"] is expected
    assert detail["candidate_screen"]["authorize_simulation_followup"] is False
    assert detail["candidate_screen"]["physical_pair_released"] is False


def test_summary_strips_nested_raw_paths_and_checks_solver_constraints():
    v = solver("budget_rejected",1,reason="/private/log",inputs={"samples":430,"raw":[123]},
               baseline_fd={"pull":{"peak21":.29,"peak21_channel":"body_vx","bad":"/private/path"}},
               net={"possible":False,"first_blocked_action":197,"raw":"/private/path"})
    out=restore_probe._summarize_candidate(v,True)
    assert out["solver_decision"] == "screen_rejected"
    assert out["net"] == {"possible":False,"first_blocked_action":197}
    assert out["baseline_fd"]["pull"] == {"peak21":.29,"peak21_channel":"body_vx"}
    assert "private" not in json.dumps(out) and '"raw"' not in json.dumps(out)
    v["physical_pair_released"]=True
    assert restore_probe._summarize_candidate(v,True)["solver_decision"] is None
    assert restore_probe._summarize_candidate(None,False,True)["state"] == "dependencies_unavailable"



def test_numeric_failure_keeps_only_allowlisted_prior_measurements():
    child = dict(state='candidate_analysis_error', attempted=True, solver_attempts=1,
                 authorize_simulation_followup=False, physical_pair_released=False,
                 collision_evidence=False, baseline_fd={'pull': {'peak21': .34, 'q': [123456]}},
                 candidate_fd={'pull': {'peak21': .01}}, candidate_pose={'right': {'peak_position_m': .01}},
                 candidate_sha256='9'*64)
    out=restore_probe._summarize_candidate(child, positive=True)
    assert out['solver_decision'] is None
    assert out['baseline_fd']['pull'] == {'peak21': .34}
    assert 'candidate_fd' not in out and 'candidate_pose' not in out and 'candidate_sha256' not in out



def test_unavailable_native_numbers_stop_before_any_isaac_preload(tmp_path):
    from benchmarks.b1k2026.evaluation import evaluator
    output=tmp_path/'restore.json'
    with patch("benchmarks.b1k2026.simulation.expert_se3_candidate_screen.ensure_cpu_ready",
               side_effect=RuntimeError("do not expose")), patch.object(evaluator,'preload_cffi') as preload:
        assert restore_probe.worker(spec(tmp_path),output,EXPERT_SE3_CANDIDATE)==1
    preload.assert_not_called()
    data=json.loads(output.read_text())
    assert data['phase']=='candidate_runtime_unavailable' and data['control_steps']==0
    assert 'do not expose' not in json.dumps(data)
