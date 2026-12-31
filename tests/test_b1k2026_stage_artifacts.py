import tempfile
import unittest
from benchmarks.b1k2026.evaluation.stage_artifacts import write_stage_artifact,read_stage_artifact


class StageArtifactTests(unittest.TestCase):
    def test_base_pose_identity_cannot_disappear_from_terminal_record(self):
        plan,row=base_pose_artifact_fixture()
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(write_stage_artifact(root,plan,[row])['remaining_units'],0)
            with self.assertRaisesRegex(ValueError,'base pose identity'):
                write_stage_artifact(root,plan,[dict(row,stage_base_pose=None)])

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



def base_pose_artifact_fixture():
    from unittest.mock import patch
    from test_b1k2026_stage_backend import IsaacBackendContractTests
    apply,store,predicates,contacts=IsaacBackendContractTests().pose_fixture()
    pose=dict(forward_m=.1,left_m=0.,yaw_deg=0.)
    with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contacts):
        receipt=apply(store,predicates,pose)
    receipt.update(render_steps=3,after_rgb_sha256={'head::rgb':'a'*64})
    unit=dict(unit_id='u',source_episode_id=8180,state_ref='s',execution='independent',
        stages=[dict(stage_id='task040_8f4e844fcf43',occurrence_id='door')],
        budgets={'door':858},stage_base_pose=pose)
    plan=dict(protocol='diagnostic-stage-v1',units=[unit],stage_base_pose=pose,
        engineering_only=True,research_denominator_eligible=False)
    outcome=dict(samples=[dict(tick=t,opened_angle_deg=v,native_open=b,strict_instant=False)
                         for t,v,b in ((0,0.,False),(1,81.,True),(2,20.,False))],
        sample_count=3,expected_samples=3,peak_opened_angle_deg=81.,final_opened_angle_deg=20.,
        angle_ge_80_any=True,angle_ge_80_final=False,native_open_any=True,native_open_final=False,strict_instant_any=False)
    row=dict(unit,valid=True,steps=2,sequence_success=False,research_denominator_eligible=False,
        stage_base_pose_policy_verified=True,
        stages=[dict(unit['stages'][0],steps=2,status='failed')],
        stage_base_pose_receipt=receipt,door_pose_outcome=outcome)
    return plan,row


def test_base_pose_receipt_missing_tampered_and_invalid_denominator(tmp_path):
    from copy import deepcopy
    import pytest
    plan,row=base_pose_artifact_fixture()
    summary=write_stage_artifact(tmp_path,plan,[row])
    assert summary['units']==[] and summary['stages']==[] and summary['transitions']==[]
    assert summary['stage_base_pose']['valid']==1 and summary['stage_base_pose']['angle_ge_80_any']==1
    for path,value in (
            (('stage_base_pose_receipt',),None),(('door_pose_outcome',),{}),
            (('stage_base_pose_policy_verified',),False),
            (('stage_base_pose_receipt','actual_position'),[0.,0.,0.]),
            (('stage_base_pose_receipt','nonbase_joints_after'),[.01]*22),
            (('stage_base_pose_receipt','physics_only_steps'),3),(('stage_base_pose_receipt','render_steps'),2),
            (('stage_base_pose_receipt','contact_ticks'),[]),(('stage_base_pose_receipt','after_rgb_sha256'),{}),
            (('stage_base_pose_receipt','final_truth'),{}),(('stage_base_pose_receipt','actual_contacts'),dict(available=False)),
            (('door_pose_outcome','samples'),[]),(('door_pose_outcome','sample_count'),2),
            (('door_pose_outcome','peak_opened_angle_deg'),float('nan')),
            (('door_pose_outcome','native_open_any'),False),(('door_pose_outcome','native_open_final'),True),
            (('door_pose_outcome','angle_ge_80_final'),True),(('research_denominator_eligible',),True)):
        bad=deepcopy(row);target=bad
        for key in path[:-1]:target=target[key]
        target[path[-1]]=value
        with pytest.raises(ValueError):write_stage_artifact(tmp_path,plan,[bad])
    invalid=dict(row,valid=False,stage_base_pose_receipt=None,door_pose_outcome={},sequence_success=False)
    summary=write_stage_artifact(tmp_path,plan,[invalid])
    assert summary['stage_base_pose']['valid']==0 and summary['stage_base_pose']['invalid']==1
    assert read_stage_artifact(tmp_path,plan,include_records=True)['records'][0]['valid'] is False


def test_base_pose_single_restore_proof_cannot_be_dropped_or_tampered(tmp_path):
    from copy import deepcopy
    import pytest
    plan,row=base_pose_artifact_fixture()
    for key,value in (('particle_samples',[]),('immediate_state_fields',{}),
            ('reference_physics_steps',3),('solver_rng_equivalence_verified',True),
            ('propagation_checks',[]),('particle_identity',{}),('immediate_joint_error_rad',.1)):
        bad=deepcopy(row)
        bad['stage_base_pose_receipt'][key]=value
        with pytest.raises(ValueError):write_stage_artifact(tmp_path,plan,[bad])


def test_base_pose_v3_native_samples_and_filter_receipts_cannot_be_forged(tmp_path):
    from copy import deepcopy
    import pytest
    plan,row=base_pose_artifact_fixture()
    for path,value in (
        (('particle_contact_isolation',),'verified'),
        (('particle_samples',1,'dynamics','positions'),[[1.,2.,.1]]),
        (('particle_samples',3,'dynamics','orientations'),[[0.,0.,0.,0.]]),
        (('particle_samples',5,'dynamics','ang_velocities'),[]),
        (('propagation_checks',0,'robot_velocity','projected_step_delta'),[.01]*28),
        (('propagation_checks',0,'gripper_filter','gripper_left','after','current_idx'),4)):
        bad=deepcopy(row)
        v=bad['stage_base_pose_receipt']
        for k in path[:-1]:v=v[k]
        v[path[-1]]=value
        with pytest.raises(ValueError):write_stage_artifact(tmp_path,plan,[bad])


def test_base_pose_failed_native_gate_receipt_keeps_diagnostic_paths_and_filter(tmp_path):
    import copy,hashlib,json
    from unittest.mock import patch
    from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
    from benchmarks.b1k2026.evaluation.stage_artifacts import base_pose_record_summary
    from test_b1k2026_stage_backend import IsaacBackendContractTests
    from workbench.mcp.operations import bounded
    import pytest
    # Real invalid receipt from the existing backend fixture, not fabricated
    # terminal proof. Fail more than one gate during the very same physics tick.
    apply,store,predicates,contact=IsaacBackendContractTests().pose_fixture()
    store.robot.background['particle_counter']=1
    tick=store.sim.step_physics
    def corrupt():
        tick()
        store.robot.controller_state['goal'][0]=.2
        store.robot.background['particle_counter']=2
        store.robot.jv[8]=1.
        store.robot.gripper_filters['gripper_right']['current_idx']=0
    store.sim.step_physics=corrupt
    with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contact):
        with pytest.raises(InvalidStageState) as cm:
            apply(store,predicates,dict(forward_m=0.,left_m=0.,yaw_deg=0.))
    rec=dict(unit_id='real-invalid',valid=False,steps=0,invalid_reason=str(cm.value),
        stage_base_pose_receipt=cm.value.base_pose_receipt)
    original=copy.deepcopy(rec)
    result=bounded([base_pose_record_summary(rec)],limit=1)
    assert 'oversized_item' not in result
    row=result['items'][0]; receipt=row['stage_base_pose_receipt']
    chk=receipt['propagation_checks'][0]
    assert not chk['state_fields']['passed'] and chk['state_fields']['max_abs_error']==.2
    assert any('controller_groups/base/goal/0' in x for x in chk['state_fields']['first_differences'])
    assert not chk['particle_metadata']['passed']
    assert any('particle_counter' in x for x in chk['particle_metadata']['first_differences'])
    assert chk['robot_velocity']['over_bound_indices']==[8]
    assert chk['articulations']['passed'] and chk['truth']['door_angle_rad']==0.
    assert chk['position_error_m']==chk['quaternion_component_error']==chk['nonbase_joint_max_error_rad']==0.
    ring=chk['gripper_filter']['gripper_right']
    assert not ring['passed'] and not ring['index_matches'] and ring['expected_current_idx']==1
    assert ring['before']['current_idx']==ring['after']['current_idx']==0
    assert receipt['contact_ticks'][0]['introduced_count']==0
    assert row['valid'] is False and row['steps']==0 and rec==original
    assert row['raw_evidence']['record_sha256']==hashlib.sha256(json.dumps(rec,sort_keys=True,ensure_ascii=True).encode()).hexdigest()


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


def test_task40_continuous_boundary_protocol_artifact_is_separate_and_bound(tmp_path):
    from copy import deepcopy
    import pytest
    from test_b1k2026_stage_runner import navigation_unit,NavigationWindowBackend
    from benchmarks.b1k2026.evaluation.stage_runner import TASK40_CONTINUOUS_BOUNDARY,run_stage_unit
    unit=navigation_unit()
    unit.pop('navigation_observation_mode');unit.pop('engineering_only')
    unit['continuous_boundary_protocol']=TASK40_CONTINUOUS_BOUNDARY
    plan=dict(protocol='diagnostic-stage-v1',units=[unit],
        selection=dict(execution='continuous',stage_ids=[s['stage_id'] for s in unit['stages']]),
        continuous_boundary_protocol=TASK40_CONTINUOUS_BOUNDARY,research_denominator_eligible=False)
    result=run_stage_unit(unit,NavigationWindowBackend(gate=200,open_tick=100,angle=89.),
        execution='continuous',budgets=unit['budgets'],hold_steps=3)
    summary=write_stage_artifact(tmp_path,plan,[result])
    assert summary['continuous_boundary_protocol']==TASK40_CONTINUOUS_BOUNDARY
    assert summary['continuous_boundary']['actual_steps']==[2418]
    assert summary['continuous_boundary']['native_open_any']==1
    assert summary['continuous_boundary']['ordered_sequence_denominator']==1
    assert summary['continuous_boundary']['ordered_sequence_successes']==0
    assert summary['continuous_boundary']['ordered_sequence_outcomes']=={'door_opened_before_navigation':1}
    assert result['continuous_boundary_observation']['ordered_sequence']['success'] is False
    assert summary['legacy_shadow']['units'][0]['invalid']==1
    assert read_stage_artifact(tmp_path,plan)==summary
    bad=deepcopy(result);bad['continuous_boundary_protocol']='old'
    with pytest.raises(ValueError):write_stage_artifact(tmp_path,plan,[bad])
    bad=deepcopy(result)
    bad['continuous_boundary_observation']['ordered_sequence']['success']=True
    with pytest.raises(ValueError):write_stage_artifact(tmp_path,plan,[bad])
    bad_plan=deepcopy(plan);bad_plan['selection']['stage_ids'].reverse()
    with pytest.raises(ValueError):write_stage_artifact(tmp_path,bad_plan,[result])


def test_task40_continuous_boundary_summary_counts_reopen_after_early_open(tmp_path):
    from test_b1k2026_stage_runner import navigation_unit,NavigationWindowBackend
    from benchmarks.b1k2026.evaluation.stage_runner import TASK40_CONTINUOUS_BOUNDARY,run_stage_unit
    class ReopenBackend(NavigationWindowBackend):
        def is_open(self):return 5<=self.ticks<8 or self.ticks>=20
        def goal(self,ref):return self.ticks>=12 if ref=='a' else self.is_open()
        def navigation_window_readback(self,nav_ref):
            opened=self.is_open()
            return dict(strict_navigation=self.ticks>=12,native_open=opened,
                raw_hinge_deg=89. if opened else 0.,opening_deg=89. if opened else 0.,
                toggled_on=False,inside=False,held=False)
    unit=navigation_unit()
    unit.pop('navigation_observation_mode');unit.pop('engineering_only')
    unit['continuous_boundary_protocol']=TASK40_CONTINUOUS_BOUNDARY
    plan=dict(protocol='diagnostic-stage-v1',units=[unit],
        selection=dict(execution='continuous',stage_ids=[s['stage_id'] for s in unit['stages']]),
        continuous_boundary_protocol=TASK40_CONTINUOUS_BOUNDARY,research_denominator_eligible=False)
    result=run_stage_unit(unit,ReopenBackend(gate=12,open_tick=20,angle=89.),
        execution='continuous',budgets=unit['budgets'],hold_steps=3)
    summary=write_stage_artifact(tmp_path,plan,[result])
    boundary=summary['continuous_boundary']
    assert boundary['ordered_sequence_denominator']==1
    assert boundary['ordered_sequence_successes']==1
    assert boundary['ordered_sequence_success_rate']==1.
    assert boundary['ordered_sequence_outcomes']=={'ordered_open_hold':1}
    assert boundary['ordered_sequence'][0]['premature_open_before_navigation'] is True
    assert boundary['ordered_sequence'][0]['door_reopened_after_navigation'] is True


def test_real_navigation_no_anchor_separate_engineering_denominator(tmp_path):
    import pytest
    from benchmarks.b1k2026.evaluation.stage_runner import REAL_NAV_ANCHOR,NAVIGATION_STAGES
    u=dict(unit_id='u1',source_episode_id=8180,state_ref='s',execution='continuous',seed=20261224,
        navigation_observation_mode=REAL_NAV_ANCHOR,engineering_only=True,hold_steps=3,
        stages=[dict(stage_id=s,occurrence_id=str(i),goal_ref='g',prompt='task') for i,s in enumerate(NAVIGATION_STAGES)],
        budgets={'0':1560,'1':858})
    plan=dict(protocol='diagnostic-stage-v1',units=[u],navigation_observation_mode=REAL_NAV_ANCHOR,
        engineering_only=True,research_denominator_eligible=False)
    rec=dict(u,valid=False,steps=1000,actual_steps_known=True,sequence_success=False,research_denominator_eligible=False,
        invalid_reason='no eligible anchor',navigation_observation=dict(mode=REAL_NAV_ANCHOR,
            research_denominator_eligible=False,eligible_valid=0,policy_rng_pairing_verified=False,
            prefix_steps=1000,prefix_steps_known=True,anchor=None,branches=[],stop_reason='no_anchor'))
    report=write_stage_artifact(tmp_path,plan,[rec])
    assert report['stages']==[] and report['units']==[] and report['navigation_observation']['no_anchor_count']==1
    assert report['navigation_observation']['pairs_valid']==0 and report['remaining_units']==0
    with pytest.raises(ValueError):write_stage_artifact(tmp_path,plan,[dict(rec,valid=True)])


def test_real_anchor_valid_pairs_require_v3_pose_and_same_native_hash(tmp_path):
    import math
    from copy import deepcopy
    from unittest.mock import patch
    import pytest
    from test_b1k2026_stage_backend import IsaacBackendContractTests
    from benchmarks.b1k2026.evaluation.stage_runner import REAL_NAV_ANCHOR,NAVIGATION_STAGES,REAL_NAV_ORDER
    u=dict(unit_id='u1',source_episode_id=8180,state_ref='s',execution='continuous',seed=20261224,
        navigation_observation_mode=REAL_NAV_ANCHOR,engineering_only=True,hold_steps=3,
        stages=[dict(stage_id=s,occurrence_id=str(i),goal_ref='g',prompt='task') for i,s in enumerate(NAVIGATION_STAGES)],
        budgets={'0':1560,'1':858})
    plan=dict(protocol='diagnostic-stage-v1',units=[u],navigation_observation_mode=REAL_NAV_ANCHOR,
        engineering_only=True,research_denominator_eligible=False)
    obs=dict(tick=650,stable_ticks=3,open=False,inside=False,held_any=False,toggled_on=False,
        registered_non_ground_contact=False,on_bar=True,opening_deg=0.,distance_m=.1,yaw_error_rad=0.,
        speed_m_s=0.,yaw_speed_rad_s=0.,max_nonbase_speed=0.,right_command=1.,right_fingers_m=[.05,.05])
    anchor=dict(state_sha256='a'*64,metadata_sha256='b'*64,source='actual_native_model_navigation',
        scene_file='anchors/u1/'+'a'*64+'.scene.json',metadata_file='anchors/u1/anchor.json',
        particle_contact_isolation='unknown',observation=obs,
        target=dict(source_frame=780,source_sha256='c'*64,position=[1.,2.1,.1],quaternion=[0.,0.,2**-.5,2**-.5]))
    plan['door_completion']=dict(start_sha256='c'*64)
    _,fixture=base_pose_artifact_fixture()
    branches=[]
    for i,name in enumerate(REAL_NAV_ORDER):
        apply,store,predicates,contact=IsaacBackendContractTests().pose_fixture()
        cfg=dict(forward_m=.1 if name[0]=='B' else 0.,left_m=0.,yaw_deg=0.)
        with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contact):
            receipt=apply(store,predicates,cfg)
        receipt.update(render_steps=3,after_rgb_sha256={'head::rgb':'a'*64})
        # Native termination is explicitly known for this tiny CPU fixture.
        branch=dict(name=name,anchor_sha256=anchor['state_sha256'],valid=True,steps=2,actual_steps_known=True,native_terminated=True,
            control_tick_first=651+2*i,control_tick_last=652+2*i,sequence_success=False,
            stages=[dict(u['stages'][1],steps=2,status='not_scored')],stage_base_pose=cfg,
            stage_base_pose_policy_verified=True,stage_base_pose_receipt=receipt,
            restore=dict(propagation_steps=4,roundtrip_atol=.002,stability_atol=.003,
                contact_ticks=[dict(tick=i,contacts=dict(available=True,pairs=[])) for i in range(1,5)],
                roundtrip=dict(passed=True,state_fields_passed=True),stability=dict(passed=True),
                observable_pairing=dict(passed=True,difference_count=0,max_abs_error=0.)),
            door_pose_outcome=fixture['door_pose_outcome'])
        branches.append(branch)
    rec=dict(u,valid=True,steps=658,actual_steps_known=True,sequence_success=False,research_denominator_eligible=False,
        navigation_observation=dict(mode=REAL_NAV_ANCHOR,research_denominator_eligible=False,
            eligible_valid=1,policy_rng_pairing_verified=False,prefix_steps=650,prefix_steps_known=True,
            anchor=anchor,branches=branches,stop_reason='complete'))
    summary=write_stage_artifact(tmp_path,plan,[rec])
    assert summary['navigation_observation']['pairs_valid']==2 and summary['units']==[]
    for bad in ('hash','receipt','not_paired'):
        x=deepcopy(rec)
        row=x['navigation_observation']['branches'][1]
        if bad=='hash':row['anchor_sha256']='d'*64
        if bad=='receipt':row['stage_base_pose_receipt']['particle_contact_isolation']='verified'
        if bad=='not_paired':row['valid']=False
        with pytest.raises(ValueError):write_stage_artifact(tmp_path,plan,[x])
