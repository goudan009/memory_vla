
"""Stand-alone stdlib-only tests; no production clients or numeric imports."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch
from workbench.artifacts import paired_door_trace_summary as summary


class FrozenLateral(unittest.TestCase):
    def test_body_velocity_uses_wrap_midpoint_and_sinc(self):
        q0=[0.,0.,math.pi-.1]
        q1=[.003,0.,-math.pi+.1]
        v,d=summary._body_fd_and_slope(q0,q1,(0.,1.))
        self.assertAlmostEqual(v[2],6.)
        self.assertAlmostEqual(v[0],-.09/(math.sin(.1)/.1))
        self.assertAlmostEqual(v[1],0.)
        self.assertAlmostEqual(d[0],0.)
        self.assertAlmostEqual(d[1],-30./(math.sin(.1)/.1))

    def test_two_axis_interval_handles_negative_slope_and_static_axis(self):
        lo,hi=summary._xy_step_interval((-.05,.2),(1.,-2.),(.1,.1))
        self.assertAlmostEqual(lo,.05)
        self.assertAlmostEqual(hi,.15)
        self.assertIsNone(summary._xy_step_interval((.2,.2),(0.,1.),(.1,.1)))
        self.assertIsNone(summary._xy_step_interval((.3,-.3),(1.,1.),(.1,.1)))

    def test_individually_admissible_intervals_can_fail_end_closure(self):
        slope=((0.,1.),)*2
        result=summary._closure_for_caps([(0.,.25,0.)]*2,slope,[1.]*3,(1,3),(1,2),.1,.3)
        self.assertEqual(result["verdict"],"impossible_in_relaxation")
        self.assertEqual(result["blockers"],{})
        self.assertEqual(result["valid_increment_ticks"],2)
        self.assertLess(result["net_interval_m"][1],-.29)
        feasible=summary._closure_for_caps([(0.,.25,0.),(0.,-.25,0.)],slope,
            [1.]*3,(1,3),(1,2),.1,.3)
        self.assertEqual(feasible["verdict"],"necessary_condition_only")
        self.assertLess(feasible["net_interval_m"][0],0.)
        self.assertGreater(feasible["net_interval_m"][1],0.)

    def test_frozen_yaw_and_nonadjustable_ticks_are_never_hidden(self):
        result=summary._closure_for_caps([(0.,0.,0.,.4),(0.,0.,.2,0.),(.25,.25,0.,0.)],
            [(0.,1.)]*3,[1.]*4,(2,4),(2,3),.1,.3)
        self.assertEqual(result["net_interval_m"],None)
        self.assertEqual(result["blockers"],{
            "unchanged_21_axis_ticks_above_limit":{"count":1,"first_tick":1},
            "frozen_yaw_ticks_above_limit":{"count":1,"first_tick":2},
            "empty_xy_interval_ticks":{"count":1,"first_tick":3}})

    def test_outside_cap_sensitivity_cannot_masquerade_as_original_screen(self):
        v=[(0.,.4,0.),(0.,.1,0.)]
        slope=[(0.,1.)]*2
        original=summary._closure_for_caps(v,slope,[1.]*3,(1,2),(1,2),.2,.4)
        strict=summary._closure_for_caps(v,slope,[1.]*3,(1,2),(1,2),.2,.1)
        self.assertEqual(original["verdict"],"necessary_condition_only")
        self.assertEqual(strict["verdict"],"impossible_in_relaxation")

    def test_fixed_endpoints_ticks_and_safe_identical_net_target(self):
        rows=[]
        y=0.
        for t in range(429):
            y+=(.2 if t%2 else -.2)/30. if 197<=t<395 else 0.
            rows.append({"q":[0.,y,0.]+[0.]*18})
        result=summary._fixed_lateral_bound(rows,[1.]*21,[197,395],.24)
        self.assertEqual(result["fixed_poststep_endpoints"],[166,424])
        self.assertAlmostEqual(result["required_contact_rated_21_limit"],.18)
        self.assertAlmostEqual(result["physical_comparator_only_limit"],.216)
        self.assertEqual(result["original_caps"]["valid_increment_ticks"],258)
        self.assertEqual(result["original_caps"]["verdict"],"necessary_condition_only")
        self.assertFalse(result["authorize_simulation_followup"])
        for invalid in ([196,395],[197,396]):
            with self.assertRaises(ValueError):
                summary._fixed_lateral_bound(rows,[1.]*21,invalid,.24)
        with self.assertRaises(ValueError):
            summary._fixed_lateral_bound(rows[:-1],[1.]*21,[197,395],.24)

def _fixture_groups():
    groups={}
    for phase,n in summary.LAYOUT:
        rows=[]
        for k in range(n):
            x=k*.001
            ref_delay=phase in ("primary","alternate") and k>=400
            right=x-.001 if ref_delay else x
            if phase=="alternate":
                right+=.0001
            # Independently plant all three contact states and two transitions.
            door_contact=(None if k%3==0 else k%3==1)
            rows.append(dict(phase=phase,tick=k,q=[0.,0.,0.]+[0.]*18,
                tcp=[[x,0.,0.,0.,0.,0.,1.],[right,0.,0.,0.,0.,0.,1.]],
                base_velocity=[0.1,0.,0.],joint_velocity=[0.1]*18,door_rad=.002*k,
                open=k>=421,door_contact=door_contact,
                finger_targets=[0. if k<420 else .1,-1. if k<418 else 1.],
                error_m=0.,error_rad=0.))
        groups[phase]=rows
    return groups


class ArchivedContext(unittest.TestCase):
    def test_fixed_time_shift_is_observable_without_rescoring(self):
        groups=_fixture_groups()
        v=summary._archived_post_contact_context(groups,[197,395])
        self.assertTrue(v["score_used_for_pair_verdict_unchanged"])
        self.assertFalse(v["authorize_simulation_followup"])
        right=v["position_residuals"]["primary"]["right"]
        self.assertAlmostEqual(right["anchor_scored_mm"],1.)
        self.assertAlmostEqual(right["anchor_previous_ref_mm"],0.)
        self.assertAlmostEqual(right["windows"]["post_anchor"]["scored_p95_mm"],1.)
        self.assertEqual(right["windows"]["post_anchor"]["samples"],6)
        self.assertEqual(v["windows"]["scored_contact"],[197,395])
        self.assertEqual(v["events"]["primary"]["door_link_contact"],
                         {"known_true":4,"known_false":5,"unknown":4})
        self.assertEqual(v["events"]["primary"]["open_switch"],dict(count=1,nearest_delta_ticks=-1))
        right_event=v["events"]["primary"]["finger_switch"]["right"]
        self.assertEqual(right_event["closed_state_command"],dict(count=1,nearest_delta_ticks=-4))
        left_event=v["events"]["primary"]["finger_switch"]["left"]
        self.assertEqual(left_event["closed_state_command"],dict(count=0,nearest_delta_ticks=None))
        self.assertEqual(left_event["value_change"],dict(count=1,nearest_delta_ticks=-2))
        self.assertFalse(v["events"]["primary"]["right_finger_closed_command_at_anchor"])
        self.assertFalse(v["events"]["primary"]["door_link_contact_at_anchor"])
        self.assertAlmostEqual(v["reference_tcp_displacement_over_prior_tick"]["right"]["anchor_mm"],1.)
        self.assertAlmostEqual(v["primary_alternate_right_separation_anchor_mm"],.1)

    def test_no_look_ahead_no_cross_lag_search_and_below_threshold(self):
        groups=_fixture_groups()
        for phase in ("primary","alternate"):
            groups[phase][422]["tcp"][1][0]=.500
        v=summary._archived_post_contact_context(groups,[197,395])
        self.assertTrue(v["both_scored_right_peaks_at_anchor"])
        for phase in ("primary","alternate"):
            stats=v["position_residuals"][phase]["right"]
            self.assertGreater(stats["anchor_previous_ref_mm"],stats["anchor_scored_mm"])
            self.assertEqual(stats["full_scored_peak_tick"],422)
        with self.assertRaises(ValueError):
            summary._archived_post_contact_context(groups,[197,394])
        groups["expert"].pop()
        with self.assertRaises(ValueError):
            summary._archived_post_contact_context(groups,[197,395])

    def test_exact_artifact_path_checks_source_binding_before_both_new_reducers(self):
        groups=_fixture_groups()
        raw="".join(json.dumps(row)+"\n" for ph,_ in summary.LAYOUT for row in groups[ph]).encode()
        expected=hashlib.sha256(raw).hexdigest()
        rated=[1.]*21
        official=dict(all_channel_peak=.1,all_channel_max_p95=.1,joint_peak=.1,joint_max_p95=.1)
        results={}
        for phase in ("primary","alternate"):
            v=summary._phase_numbers(groups[phase],groups["expert"],[197,395],rated)
            results[phase]=dict(official,peak_position_m=max(h["full_peak_mm"] for h in v["hands"].values())/1000)
        d=dict(phase="complete",actual_physics=True,control_steps=summary.STEPCOUNT,
            trace_sha256=expected,snapshot_sha256=summary.SNAPSHOT_SHA,results=results,
            reference=dict(capture_job=summary.CAPTURE_JOB,measured_two_tcp_reference_sha256=summary.REFERENCE_SHA),
            pair=dict(pull_window=[197,395],matched_door_link_contact_and_timing=False))
        receipt=dict(protocol=summary.PROTOCOL,official_probe_mode=summary.MODE,passed=True,
            episode=summary.EPISODE,native_returncodes={summary.MODE:0},paired_door_diagnostic=d,
            source_sha256={"benchmarks/b1k2026/simulation/paired_door_speed.py":summary.PAIRED_CODE_SHA})
        with tempfile.TemporaryDirectory() as root, patch.object(summary,"TRACE_SHA",expected),patch.object(summary,"_rated_asset",return_value=rated):
            parent=Path(root)/"outputs"/"benchmarks"/"web"/summary.FIXED_JOB
            parent.mkdir(parents=True)
            source=parent/summary.TRACE
            source.write_bytes(raw)
            job=dict(id=summary.FIXED_JOB,kind="benchmark",mode=summary.MODE,device="local",
                benchmark_kind="b1k2026_stage_restore",state="complete",active=False,
                config=dict(mode=summary.MODE,max_actions=summary.STEPCOUNT,capture_job=summary.CAPTURE_JOB,
                    seed=summary.SEED,episode=summary.EPISODE),
                reports=[{"data":receipt}],output=str(parent))
            with patch.dict(sys.modules,{"workbench.artifacts.paired_door_focus_core":None}):
                value=summary.read_paired_door_summary(root,job)
            serialized=json.dumps(value)
            self.assertTrue(value["source_bytes_sha256_verified"])
            self.assertFalse(value["authorize_simulation_followup"] or value["physical_pair_matched"])
            self.assertEqual(value["post_contact_context"]["state"],"evaluated")
            self.assertEqual(value["lateral_necessary_bound"]["state"],"evaluated")
            self.assertEqual(value["kinematic_screen"]["state"],"cpu_dependencies_unavailable")
            legacy={k:v for k,v in value.items() if k not in ("lateral_necessary_bound","post_contact_context")}
            self.assertEqual(set(legacy),{"job_id","protocol","trace_sha256","source_bytes_sha256_verified",
                "urdf_sha256","pull_window","sample_semantics","reference_pre_action_sample_available",
                "rate_semantics","physical_pair_matched","finger_targets_match","collision_evidence",
                "authorize_simulation_followup","measured","kinematic_screen"})
            for phase in ("primary","alternate"):
                pinned=summary._phase_numbers(groups[phase],groups["expert"],[197,395],rated)
                for k in ("max_rated_21_channel","max_rated_joints_channel"):
                    pinned[k]=summary.CHANNELS[pinned[k]]
                self.assertEqual(legacy["measured"][phase],pinned)
            for forbidden in ('"q"','"tcp"','"finger_targets"','"joint_velocity"','"rows"','"base_velocity"','"door_rad"'):
                self.assertNotIn(forbidden,serialized)
            with self.assertRaisesRegex(ValueError,"receipt_identity"):
                summary.read_paired_door_summary(root,dict(job,id="other"))
            source.write_bytes(raw+b"\n")
            with self.assertRaisesRegex(ValueError,"trace_integrity"):
                summary.read_paired_door_summary(root,job)
