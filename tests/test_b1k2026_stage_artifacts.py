import tempfile
import unittest
from benchmarks.b1k2026.evaluation.stage_artifacts import write_stage_artifact,read_stage_artifact


class StageArtifactTests(unittest.TestCase):
    def test_bound_sidecar(self):
        unit=dict(unit_id="u",source_episode_id=1,state_ref="s",execution="independent",
            stages=[dict(stage_id="a",occurrence_id="a")])
        plan=dict(protocol="diagnostic-stage-v1",units=[unit])
        result=dict(unit,valid=True,stages=[dict(stage_id="a",occurrence_id="a",status="success")])
        with tempfile.TemporaryDirectory() as root:
            s=write_stage_artifact(root,plan,[result])
            self.assertEqual(s["remaining_units"],0)
            self.assertEqual(read_stage_artifact(root,plan),s)
            with self.assertRaises(ValueError):
                read_stage_artifact(root,dict(plan,extra=True))
            with self.assertRaises(ValueError):
                write_stage_artifact(root,plan,[dict(result,state_ref="other")])

    def test_gripper_intervention_identity_cannot_be_lost(self):
        config=dict(mode="empty_retry",hold_ticks=12)
        unit=dict(unit_id="u",source_episode_id=1,state_ref="s",execution="independent",stage_gripper_intervention=config,
                  stages=[dict(stage_id="a",occurrence_id="a")])
        plan=dict(protocol="diagnostic-stage-v1",units=[unit])
        result=dict(unit,valid=True,stages=[dict(stage_id="a",occurrence_id="a",status="success")])
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(write_stage_artifact(root,plan,[result])["remaining_units"],0)
            with self.assertRaisesRegex(ValueError,"gripper intervention identity"):
                write_stage_artifact(root,plan,[dict(result,stage_gripper_intervention=None)])



def test_navigation_window_sidecar_distinguishes_actual_and_legacy_shadow(tmp_path):
    from copy import deepcopy
    import pytest
    from test_b1k2026_stage_runner import navigation_unit,NavigationWindowBackend
    from benchmarks.b1k2026.evaluation.stage_runner import run_stage_unit,NAVIGATION_WINDOW
    unit=navigation_unit()
    plan=dict(protocol="diagnostic-stage-v1",units=[unit],navigation_observation_mode=NAVIGATION_WINDOW,
              engineering_only=True,research_denominator_eligible=False)
    result=run_stage_unit(unit,NavigationWindowBackend(gate=200,open_tick=100,angle=89.),
                           execution="continuous",budgets=unit["budgets"],hold_steps=3)
    assert result["valid"] and not result["legacy_shadow"]["valid"]
    summary=write_stage_artifact(tmp_path,plan,[result])
    assert summary["navigation_observation"]["actual_steps"]==[2418]
    assert summary["navigation_observation"]["eligible_valid"]==1
    assert summary["units"][0]["success_rate"] is None and summary["stages"]==[] and summary["transitions"]==[]
    assert summary["legacy_shadow"]["units"][0]["invalid"]==1
    assert read_stage_artifact(tmp_path,plan)==summary
    for change in ("mode","budget","tail","valid","coverage","shadow","tick","angle"):
        bad=deepcopy(result)
        if change=="mode":bad["navigation_observation_mode"]="fake"
        if change=="budget":bad["navigation_observation"]["planned_steps"]=2000
        if change=="tail":bad["navigation_observation"]["tail_steps"]+=1
        if change=="valid":bad["navigation_observation"]["valid"]=False
        if change=="coverage":bad["navigation_observation"]["strict_gate"]["samples"]=9999
        if change=="shadow":bad["legacy_shadow"]["steps"]+=1
        if change=="tick":bad["navigation_observation"]["raw_hinge_80"]["first_reached_tick"]=2419
        if change=="angle":bad["navigation_observation"]["raw_hinge_80"]["maximum_deg"]=float("nan")
        with pytest.raises(ValueError):write_stage_artifact(tmp_path,plan,[bad])
    with pytest.raises(ValueError):
        write_stage_artifact(tmp_path,dict(plan,research_denominator_eligible=True),[result])
