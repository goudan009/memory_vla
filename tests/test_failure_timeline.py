"""Failure detection tests: measured events, evidence gaps, and aggregation."""
import math
import unittest
from workbench.artifacts.failure_timeline import analyze, summarize, from_full_records
from workbench.artifacts.r1pro_control_pose import NAMES, layout


def sample(t, angle=0.0, cmd=0.0, truth=None, close=1.0, **kwargs):
    q=[0.0]*28;a=[0.0]*23
    c=next(c for c in layout() if c["id"]=="right_arm_joint3")
    q[c["state_indices"][0]]=math.radians(angle)
    a[c["index"]]=math.radians(cmd);a[14]=1.0;a[22]=close
    return dict(tick=t,q=q,action=a,truth=truth or {},**kwargs)


def kinds(result):
    return [e["kind"] for e in result["events"]]


def test_action_mux_application_markers_keep_sequence_and_clear_evidence():
    import pytest
    from copy import deepcopy
    from workbench.artifacts.failure_timeline import action_mux_markers
    source = dict.fromkeys(("base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"), "MODEL")
    rows = [dict(connection_id="connection-test", tick=i, applied_tick=i,
                 control_tick=i, source=dict(source)) for i in (1, 2, 3)]
    assert action_mux_markers(rows, steps=3) == []
    rows[1]["source"]["torso"] = "CODE"
    rows[2].update(clear_te=True, clear_te_status="completed")
    markers = action_mux_markers(rows, steps=3)
    assert [m["tick"] for m in markers] == [2, 3, 3]
    assert markers[-1]["kind"] == "Action Mux TE cleared"
    rows[2]["clear_te_status"] = "pending_successful_send"
    assert action_mux_markers(rows, steps=3)[-1]["kind"] == "Action Mux TE clear requested"
    for broken in (rows[::2], [rows[1], rows[0]], deepcopy(rows)):
        if len(broken) == 3:
            broken[1]["applied_tick"] = 99
        with pytest.raises(ValueError):
            action_mux_markers(broken, steps=3)


def test_action_mux_unload_markers_preserve_shadow_observations():
    from workbench.artifacts.failure_timeline import action_mux_markers
    groups = ("base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper")
    rows = []
    for tick, state in enumerate(("IDLE", "UNLOADING", "COOLDOWN", "COOLDOWN", "IDLE"), 1):
        detail = dict(unload_state=dict(left_arm=state, right_arm="IDLE"),
                      max_arm_err_deg=4., monitor_only=True)
        rows.append(dict(connection_id="shadow", tick=tick, applied_tick=tick,
            control_tick=tick, source=dict.fromkeys(groups, "MODEL"), rule_detail=detail))
    markers = action_mux_markers(rows, steps=5)
    assert [item["tick"] for item in markers] == [2, 3, 5]
    assert [item["kind"] for item in markers] == ["Action Mux left_arm " + state
                                               for state in ("UNLOADING", "COOLDOWN", "IDLE")]
    assert all(item["rule_detail"]["monitor_only"] is True for item in markers)


class FailureTimelineTest(unittest.TestCase):
    def test_persistent_tracking_stall_and_recovery(self):
        rows=[sample(t,cmd=10) for t in range(1,24)]+[sample(24,angle=10,cmd=10)]
        out=analyze(rows,steps=24,success=False,controls=layout(),provenance="test")
        ev=next(e for e in out["events"] if e["kind"]=="tracking_stall")
        self.assertEqual(ev["start_tick"],1)
        self.assertTrue(ev["recovered"])
        self.assertEqual(ev["evidence"]["joint"],"right_arm_joint3")
        self.assertAlmostEqual(ev["evidence"]["peak_error_deg"],10)
        self.assertNotIn("joint_limit",kinds(out))

    def test_motion_and_gaps_do_not_become_stall(self):
        rows=[sample(t,angle=t,cmd=t+10) for t in range(1,23)]
        out=analyze(rows,steps=22,success=False,controls=layout())
        self.assertNotIn("tracking_stall",kinds(out))
        out=analyze([sample(t,cmd=10) for t in (1,2,20,21,22)],steps=22,success=False,controls=layout())
        self.assertNotIn("tracking_stall",kinds(out))

    def test_toggle_without_bag_is_observed_even_with_sparse_truth(self):
        rows=[sample(1,truth=dict(open=False,inside=False,toggled_on=False)),
              sample(2),sample(10,truth=dict(open=False,inside=False,toggled_on=True))]
        out=analyze(rows,steps=10,success=False)
        ev=next(e for e in out["events"] if e["kind"]=="premature_toggle")
        self.assertEqual(ev["confidence"],"observed")
        self.assertEqual(ev["evidence"]["transition_interval"],[1,10])
        self.assertIn("bag_not_inside",ev["evidence"]["unmet"])

    def test_button_proximity_is_only_candidate(self):
        def near(t,x):
            return sample(t,truth=dict(inside=False,open=False,toggled_on=False),
                eef={"right":{"position":[x,0,0]}},
                targets={"toggle_marker":{"position":[0,0,0],"reference":"simulator_toggle_marker"}})
        out=analyze([near(1,.2),near(2,.05)],steps=2,success=False)
        ev=next(e for e in out["events"] if e["kind"]=="premature_button_approach")
        self.assertEqual(ev["confidence"],"candidate")
        self.assertNotIn("premature_toggle",kinds(out))

    def test_grasp_miss_and_no_retry(self):
        rows=[sample(t,truth=dict(held=False,inside=False),close=1.0 if t==1 else -1.0,
            stage="task040_1967bff4ce71") for t in range(1,94)]
        out=analyze(rows,steps=93,success=False)
        self.assertIn("grasp_attempt_failed",kinds(out))
        self.assertIn("no_retry_observed",kinds(out))
        self.assertEqual(out["coverage"]["grasp_attempt_failed"],1)

    def test_unknown_not_failure(self):
        rows=[sample(t,close=1 if t==1 else -1,stage="task040_1967bff4ce71")
              for t in range(1,94)]
        out=analyze(rows,steps=93,success=False)
        self.assertNotIn("grasp_attempt_failed",kinds(out))
        self.assertEqual(out["coverage"]["grasp_attempt_failed"],0)
        summary=summarize([dict(episode_key="unknown",timeline=out)],total=2,
            unavailable=[dict(episode_key="invalid")])
        self.assertIsNone(summary["by_kind"]["grasp_attempt_failed"]["observed_rate"])
        self.assertEqual(summary["readable_episodes"],1)

    def test_stage_outcome_uses_terminal_tick(self):
        out=analyze([sample(1,truth=dict(open=False,door_angle_rad=0)),
            sample(10,truth=dict(open=False,door_angle_rad=.2))],steps=10,success=False,
            stage_bounds=[dict(start=0,end=10,stage="task040_8f4e844fcf43",success=False)])
        ev=next(e for e in out["events"] if e["kind"]=="door_open_unfinished")
        self.assertEqual(ev["start_tick"],10)
        self.assertEqual(ev["evidence"]["max_door_angle_rad"],.2)

    def test_full_requires_exact_state_mapping(self):
        rows=[]
        for t in range(1,24):
            ss=sample(t,cmd=10)
            rows.append(dict(event="step",tick=t,action=ss["action"],joint_positions=ss["q"],spatial_truth={}))
        native=dict(steps=23,success=False,workbench={})
        out=from_full_records(rows,native)
        self.assertEqual(out["coverage"]["tracking_stall"],0)
        rows[0]["spatial_truth"]["joint_names"]=list(NAMES)
        out=from_full_records(rows,native)
        self.assertIn("tracking_stall",kinds(out))

    def test_sparse_button_truth_does_not_fabricate_geometry_transition(self):
        def near(t,x):
            return sample(t,truth=dict(inside=False,open=False,toggled_on=False),
                eef={"right":{"position":[x,0,0]}},
                targets={"toggle_marker":{"position":[0,0,0],"reference":"simulator_toggle_marker"}})
        out=analyze([near(1,.2),near(50,.05)],steps=50,success=False)
        self.assertNotIn("premature_button_approach",kinds(out))

    def test_stage_read_failure_is_dependency_free_and_identity_bound(self):
        import tempfile, json
        from pathlib import Path
        from workbench.artifacts.episode_diagnostics import read_failure
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ck="a"*64
            (root/"job.json").write_text(json.dumps(dict(checkpoint_sha256=ck)))
            (root/"progress").mkdir()
            row=dict(valid=True,unit_id="unit",seed=42,attempt=1,attempt_index=1,
                steps=20,sequence_success=False,stages=[dict(stage_id="task040_8f4e844fcf43",steps=20,status="timeout")])
            records=[dict(event="unit_start",unit_id="unit",seed=42,attempt=1,checkpoint_sha256=ck)]
            for t in range(21):
                a=sample(t,cmd=10)
                state=dict(frame=t,joint_positions=a["q"],joint_velocities=[0.0]*28,
                    truth=dict(open=False,inside=False,held=False),object_poses={})
                records.append(dict(event="restored" if t==0 else "step",control_tick=t,
                                    action=a["action"],physical_state=state))
            records.append(dict(event="unit_stop",paused=False))
            trace=root/"progress"/"unit.jsonl"
            trace.write_text("".join(json.dumps(r)+chr(10) for r in records))
            result=read_failure(root,row)
            self.assertTrue(result["available"])
            self.assertIn("tracking_stall",kinds(result["timeline"]))
            self.assertIn("door_open_unfinished",kinds(result["timeline"]))
            self.assertEqual(result["timeline"]["control_steps"],20)
            row["steps"]=21
            with self.assertRaises(ValueError):
                read_failure(root,row)

    def test_command_limit_is_warning_and_not_first_error(self):
        rows=[sample(t,angle=135,cmd=145,truth=dict(open=False,inside=False,toggled_on=t>=20)) for t in range(1,24)]
        out=analyze(rows,steps=23,success=False,controls=layout())
        self.assertIn("joint_command_limit",kinds(out))
        self.assertNotIn("joint_limit",kinds(out))
        self.assertNotIn("tracking_stall",kinds(out))
        first=next(e for e in out["events"] if e["event_id"]==out["first_observed_event_id"])
        self.assertEqual(first["kind"],"premature_toggle")
        summary=summarize([dict(episode_key="ep",timeline=out)],total=1)
        self.assertEqual(summary["first_observed_error_in_failed_episodes"],{"premature_toggle":1})

    def test_actual_limit_is_separate(self):
        out=analyze([sample(1,angle=140,cmd=145)],steps=1,success=False,controls=layout())
        self.assertIn("joint_limit",kinds(out))
        self.assertIn("joint_command_limit",kinds(out))
        self.assertEqual(out["summary"]["warnings"],1)
        self.assertEqual(out["summary"]["observed"],1)

    def test_placement_stage_terminal_evidence(self):
        stage="task040_188a33b94c78"
        out=analyze([sample(1,truth=dict(held=True,inside=False)),sample(10,truth=dict(held=True,inside=False))],
            steps=10,success=False,stage_bounds=[dict(start=0,end=10,stage=stage,success=False)])
        ev=next(e for e in out["events"] if e["kind"]=="stage_unfinished")
        self.assertEqual(ev["stage"],stage)
        self.assertEqual(ev["evidence"]["last_truth"]["inside"],False)
        self.assertEqual(ev["start_tick"],10)

    def test_post_miss_quiet_and_recovery(self):
        stage="task040_1967bff4ce71"
        rows=[sample(t,truth=dict(held=False,inside=False),close=1 if t==1 else -1,stage=stage) for t in range(1,94)]
        out=analyze(rows,steps=93,success=False,controls=layout())
        ev=next(e for e in out["events"] if e["kind"]=="no_retry_observed")
        self.assertEqual(ev["evidence"]["motion"]["status"],"arm_command_and_state_quiet")
        for row in rows:
            if row["tick"]>=60:row["truth"]["held"]=True
        out=analyze(rows,steps=93,success=True,controls=layout())
        self.assertNotIn("no_retry_observed",kinds(out))
        ev=next(e for e in out["events"] if e["kind"]=="grasp_attempt_failed")
        self.assertTrue(ev["recovered"])
        self.assertEqual(ev["recovery_observation"]["goal_observed_tick"],60)

    def test_missing_recovery_truth_is_not_no_retry(self):
        stage="task040_1967bff4ce71"
        rows=[sample(t,truth=dict(held=False,inside=False) if t<=32 else {},close=1 if t==1 else -1,stage=stage) for t in range(1,94)]
        out=analyze(rows,steps=93,success=False)
        self.assertIn("grasp_attempt_failed",kinds(out))
        self.assertNotIn("no_retry_observed",kinds(out))
        self.assertEqual(out["coverage"]["no_retry_observed"],0)

    def test_physical_outcome_keeps_measured_terminal_coverage(self):
        stage="task040_188a33b94c78"
        rows=[]
        for t,z in [(1,.5),(5,.53),(9,.51)]:
            rows.append(sample(t,truth=dict(held=True,inside=False,open=True,door_angle_rad=.4),
                targets={"bag":{"position":[.3,0,z],"reference":"object_origin"},
                         "microwave":{"position":[0,0,.5],"reference":"object_origin"}},
                robot_pose={"position":[.8,0,0]}))
        out=analyze(rows,steps=10,success=False,stage_bounds=[dict(start=0,end=10,stage=stage,success=False)])
        p=out["physical_outcome"]
        self.assertAlmostEqual(p["bag_lift"]["maximum"],.03)
        self.assertAlmostEqual(p["bag_lift"]["last"],.01)
        self.assertFalse(p["bag_lift"]["terminal_observed"])
        self.assertFalse(p["states"]["inside"]["terminal_observed"])
        self.assertAlmostEqual(p["base_to_object_xy"]["microwave"]["last"],.8)
        self.assertEqual(p["door_angle"]["maximum_tick"],1)
        ev=next(e for e in out["events"] if e["kind"]=="stage_unfinished")
        self.assertEqual(ev["evidence"]["physical_outcome"]["bag_lift"],p["bag_lift"])
        result=summarize([dict(episode_key="ep",timeline=out)],total=1)
        self.assertEqual(result["stage_outcomes"][stage]["unfinished"],1)
        self.assertEqual(result["episodes"][0]["physical_outcome"]["bag_lift"],p["bag_lift"])

    def test_recovery_summary_separates_assessed_and_unknown_attempts(self):
        stage="task040_1967bff4ce71"
        rows=[sample(t,truth=dict(held=False,inside=False),close=1 if t==1 else -1,stage=stage) for t in range(1,94)]
        a=analyze(rows,steps=93,success=False,controls=layout())
        b=analyze(rows[:33],steps=33,success=False,controls=layout())
        result=summarize([dict(episode_key="a",timeline=a),dict(episode_key="b",timeline=b)],total=2)
        self.assertEqual(result["recovery_attempts"]["attempts"],2)
        self.assertEqual(result["recovery_attempts"]["assessed"],1)
        self.assertEqual(result["recovery_attempts"]["unknown"],1)
        self.assertEqual(result["post_miss_motion"]["arm_command_and_state_quiet"],1)

    def test_configuration_reference_matches_runtime_joint_names_and_persistence(self):
        from workbench.artifacts.configuration_novelty import load_reference, score, diagnose
        from workbench.artifacts.r1pro_control_pose import NAMES
        ref=load_reference()
        self.assertEqual(ref["frames"],583195)
        self.assertEqual(len(ref["fit_episodes"]),144)
        self.assertEqual(len(ref["calibration_episodes"]),36)
        center=[c+s*m for c,s,m in zip(ref["center_rad"],ref["scale_rad"],ref["normalized_mean"])]
        self.assertAlmostEqual(score(center,ref),0.)
        q=[0.]*28
        for n,v in zip(ref["joint_names"],center):q[NAMES.index(n)]=v
        rows=[dict(tick=t,q=q[:]) for t in range(1,30)]
        out=analyze(rows,steps=29,success=False,controls=layout(),configuration_reference=True)
        self.assertEqual(out["configuration_novelty"]["samples"],29)
        self.assertNotIn("configuration_novelty",kinds(out))
        q[NAMES.index("torso_joint4")]+=0.5
        rows=[dict(tick=t,q=q[:]) for t in range(1,30)]
        out=analyze(rows,steps=29,success=False,controls=layout(),configuration_reference=True)
        ev=next(e for e in out["events"] if e["kind"]=="configuration_novelty")
        self.assertEqual(ev["severity"],"warning")
        self.assertEqual(ev["confidence"],"candidate")
        self.assertIsNone(out["first_observed_event_id"])
        self.assertEqual(out["configuration_novelty"]["above_threshold_fraction"],1.)
        self.assertEqual(diagnose(rows,None,None)[1],[])
        out=analyze([rows[0],rows[-1]],steps=29,success=False,controls=layout(),configuration_reference=True)
        self.assertNotIn("configuration_novelty",kinds(out))

    def test_held_release_outside_and_microwave_attempt(self):
        rows=[sample(1,truth=dict(held=True,inside=False,open=False,microwave_held_by_arm={"right":True})),
            sample(2,truth=dict(held=False,inside=False,open=False,microwave_held_by_arm={"right":False}))]
        out=analyze(rows,steps=2,success=False)
        self.assertIn("release_outside",kinds(out))
        self.assertIn("door_open_unfinished",kinds(out))


if __name__=="__main__":
    unittest.main()



def test_door_goal_near_success_remains_formal_failure_and_missing_hold_unknown():
    from workbench.artifacts.failure_timeline import door_goal_evidence,physical_outcome
    import pytest
    stage="task040_8f4e844fcf43";target=math.radians(88.79);threshold=math.radians(87.07)
    contract=dict(target_rad=target,threshold_rad=threshold,direction=1,required_hold_ticks=15)
    for angle in (84.4036,86.0485):
        samples=[dict(tick=t,truth=dict(open=t>=1,door_angle_rad=math.radians(angle))) for t in range(21)]
        # Normalize as normal analyze() does.
        out=analyze(samples,steps=20,success=False,stage_bounds=[dict(start=0,end=20,stage=stage,success=False,
                   formal_status="failed",termination_reason="stage_timeout")])
        measured=out["stage_outcomes"][0]
        records=[dict(event="door_goal_readback",control_tick=t,stage_id=stage,angle_rad=math.radians(angle),
                      threshold_rad=threshold,reached=False,lower_rad=0.,upper_rad=math.pi/2,direction=1) for t in range(1,21)]
        goal=door_goal_evidence(records,measured,contract)
        assert goal["formal_success"] is False and goal["native_open_final"] is True
        assert goal["maximum_angle_deg"]==pytest.approx(angle)
        assert goal["final_threshold_gap_deg"]==pytest.approx(87.07-angle)
        assert goal["hold_observed"] is False
        assert goal["practical_opening_80"]["ever_at_least_80_deg"] is True
        assert goal["practical_opening_80"]["final_at_least_80_deg"] is True
        partial=door_goal_evidence(records[::2],measured,contract)["practical_opening_80"]
        assert partial["ever_at_least_80_deg"] is True and partial["final_at_least_80_deg"] is None
        assert door_goal_evidence(records[::2],measured,contract)["hold_observed"] is None
        assert door_goal_evidence(records,measured,None)["required_hold_ticks"] is None
        assert door_goal_evidence(records,measured,None)["hold_observed"] is None
    # Hold must count consecutive actual strict predicate ticks, not angle alone.
    samples=[dict(tick=t,truth=dict(open=True,door_angle_rad=target)) for t in range(21)]
    measured=analyze(samples,steps=20,success=True,stage_bounds=[dict(start=0,end=20,stage=stage,success=True)])["stage_outcomes"][0]
    records=[dict(event="door_goal_readback",control_tick=t,stage_id=stage,angle_rad=target,
                  threshold_rad=threshold,reached=t>=6,lower_rad=0.,upper_rad=math.pi/2,direction=1) for t in range(1,21)]
    assert door_goal_evidence(records,measured,contract)["hold_observed"] is True
    missing=[r for r in records if r["control_tick"]!=13]
    assert door_goal_evidence(missing,measured,contract)["hold_observed"] is None
    # An inconsistent strict-readback angle cannot certify hold.
    wrong=[dict(r,angle_rad=0.) for r in records]
    assert door_goal_evidence(wrong,measured,contract)["hold_observed"] is None


def test_practical_80_aggregate_is_separate_from_frozen_formal_goal():
    from workbench.artifacts.failure_timeline import door_goal_evidence
    import pytest
    stage="task040_8f4e844fcf43";threshold=math.radians(87.07)
    contract=dict(target_rad=math.radians(88.79),threshold_rad=threshold,direction=1,required_hold_ticks=15)
    rows=[]
    for i,angle in enumerate((84.4036,86.0485,90.,90.)):
        success=i>=2
        samples=[dict(tick=t,truth=dict(open=t>0,door_angle_rad=math.radians(angle))) for t in range(21)]
        tl=analyze(samples,steps=20,success=success,stage_bounds=[dict(start=0,end=20,stage=stage,success=success,
                   formal_status="success" if success else "failed",termination_reason=None if success else "stage_timeout")])
        records=[dict(event="door_goal_readback",control_tick=t,stage_id=stage,angle_rad=math.radians(angle),
                      threshold_rad=threshold,reached=success,lower_rad=0.,upper_rad=math.pi/2,direction=1) for t in range(1,21)]
        measured=tl["stage_outcomes"][0]
        measured["door_goal"]=door_goal_evidence(records,measured,contract)
        rows.append(dict(episode_key=f"ep{i}",timeline=tl))
    result=summarize(rows,total=4)
    counts=result["door_goal_occurrences"]
    assert counts["stage_occurrences"]==4 and counts["formal_success_true"]==2
    assert counts["practical_80_ever_true"]==counts["practical_80_final_true"]==4
    assert counts["native_open_final_true"]==4 and counts["hold_observed_true"]==2
    assert result["door_goal_termination_reasons"]=={"stage_timeout":2}
    assert result["door_goal_angle_statistics"]["final_angle_deg"]["mean"]==pytest.approx((84.4036+86.0485+90+90)/4)
    # Incomplete low-angle observations cannot certify never reached 80.
    low=[dict(r,angle_rad=0.,reached=False) for r in records[::2]]
    practical=door_goal_evidence(low,measured,contract)["practical_opening_80"]
    assert practical["ever_at_least_80_deg"] is None and practical["final_at_least_80_deg"] is None
    # Legacy readback without certified limits has no engineering angle result.
    unknown=door_goal_evidence([dict(r,direction=None) for r in records],measured,contract)["practical_opening_80"]
    assert unknown["samples"]==0 and unknown["ever_at_least_80_deg"] is None
