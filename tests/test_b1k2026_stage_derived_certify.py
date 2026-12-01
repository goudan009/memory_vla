"""CPU contracts only: these tests never certify a physical snapshot."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.b1k2026.data.manifest import digest
from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS
from benchmarks.b1k2026.simulation import official_derived_certify as derived


class DerivedEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.project = Path(__file__).resolve().parents[1]
        self.root = Path(self.tmp.name)/'trace'
        self.root.mkdir()
        raw = self.root/'raw.hdf5'
        raw.write_bytes(b'fixture raw, not simulation evidence')
        self.rows = [dict(stage_id=s, occurrence_id='skill_'+str(i),
            start_action_index=i*10, end_action_index_exclusive=(i+1)*10,
            source_episode_id=8180, raw_sha256=digest(raw)) for i, s in enumerate(STAGE_IDS)]
        self.packet = dict(job_id='capture', report_sha256='capture-digest', candidates={},
            matched_group='demo_0', frames={'50':dict(robot_pose=self.pose(1))})
        self.spec = dict(requests=dict(requests=self.rows,split='validation'), registry_sha256='registry',
            certification=dict(derived.FROZEN_SETTINGS), behavior_revision='revision',
            official_source=dict(path=str(raw), sha256=digest(raw)),
            official_capture=self.packet,
            source_sha256={n:digest(self.project/n) for n in derived.TRACE_SOURCES})
        samples = [dict(frame=f, robot_pose=self.pose(0 if f<45 else 1),
            truth=self.truth(f)) for f in range(30, 61)]
        self.report = dict(mode=derived.MODE, passed=True, restore_verified=False,
            execution_verified=False, errors={}, settings=dict(derived.FROZEN_SETTINGS),
            registry_sha256='registry', source_sha256=self.spec['source_sha256'],
            official_capture_job='capture', official_capture_report_sha256='capture-digest',
            identity={'fixture':True},
            carry=dict(start=30, end=60, completed=True, samples=samples,
                restore=dict(roundtrip=dict(passed=True), stability=dict(passed=True))),
            derived_candidates={})
        for i in (4, 5):
            oid = 'skill_'+str(i)
            ag = {'right':dict(target_obj='bag', joint_type='FixedJoint')}
            scene = dict(state=dict(registry=dict(system_registry={}, object_registry={
                'robot':dict(controller_groups={}, ag_obj_constraint_params=ag)})))
            path = self.root/(oid+'.scene.json')
            self.write(path.name, scene)
            self.report['derived_candidates'][oid] = dict(source=self.rows[i], frame=i*10,
                origin='native_contiguous_grasp_action_replay', restore_verified=False,
                precondition=True, initial_goal_false=True, path=path.name, sha256=digest(path),
                truth=self.truth(i*10), ag_obj_constraint_params=ag, pose_inventory={},
                bindings={'agent.n.01_1':{'name':'robot'}, 'popcorn__bag.n.01_1':{'name':'bag'}})
        self.write('restore-spec.json', self.spec)
        self.write('plan.json', dict(id='trace', config=dict(mode=derived.MODE),
            stages=[dict(spec=self.spec)]))
        self.write('state.json', dict(status='complete'))
        self.capture = patch.object(derived, 'capture_evidence', return_value=self.packet)
        self.capture.start()
        self.addCleanup(self.capture.stop)

    @staticmethod
    def pose(x):
        return dict(position=[x,0,0], quaternion=[0,0,0,1])

    @staticmethod
    def truth(f):
        return dict(open=True, inside=f>=55, on_bar=f<40, held=40<=f<55,
            toggled_on=False, grasp_unknown=False)

    def write(self, name, value):
        (self.root/name).write_text(json.dumps(value))

    def evidence(self, ids=('skill_4','skill_5')):
        self.write('restore.official_stage_failure_trace.json', self.report)
        return derived.derived_evidence(self.project, self.root, self.spec, ids,
            report_sha256=digest(self.root/'restore.official_stage_failure_trace.json'))

    def test_native_ag_candidates_stay_uncertified_even_when_original_goal_passed(self):
        packet = self.evidence()
        self.assertEqual(set(packet['candidates']), {'skill_4','skill_5'})
        for candidate in packet['candidates'].values():
            self.assertFalse(candidate['restore_verified'])
        for value in packet['derivation']['original_remainder_measurements'].values():
            self.assertTrue(value['original_remainder_goal_passed'])
            self.assertFalse(value['restore_verified'])

    def test_missing_native_ag_rejected_despite_held_truth(self):
        path = self.root/'skill_4.scene.json'
        scene = json.loads(path.read_text())
        scene['state']['registry']['object_registry']['robot']['ag_obj_constraint_params'] = {}
        self.write(path.name, scene)
        candidate = self.report['derived_candidates']['skill_4']
        candidate.update(sha256=digest(path), ag_obj_constraint_params={})
        with self.assertRaisesRegex(ValueError, 'native bag grasp'):
            self.evidence()

    def test_snapshot_bytes_and_pinned_report_rechecked(self):
        self.write('skill_4.scene.json', {'tampered':True})
        with self.assertRaisesRegex(ValueError, 'bytes changed'):
            self.evidence()
        with self.assertRaisesRegex(ValueError, 'pinned evidence'):
            derived.derived_evidence(self.project,self.root,self.spec,['skill_4'],report_sha256='old')

    def test_wrong_source_frame_or_existing_certified_stage_rejected(self):
        for field, value in [('frame',41), ('precondition',False), ('restore_verified',True)]:
            with self.subTest(field=field):
                old = self.report['derived_candidates']['skill_4'][field]
                self.report['derived_candidates']['skill_4'][field] = value
                with self.assertRaisesRegex(ValueError, 'source/precondition'):
                    self.evidence()
                self.report['derived_candidates']['skill_4'][field] = old
        with self.assertRaisesRegex(ValueError, 'carry/place'):
            self.evidence(['skill_3'])

    def test_no_gap_or_failed_restore_in_original_contiguous_proof(self):
        self.report['carry']['restore']['stability']['passed'] = False
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            self.evidence()
        self.report['carry']['restore']['stability']['passed'] = True
        self.report['carry']['samples'].pop(2)
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            self.evidence()

    def test_frozen_thresholds_and_precondition_cannot_be_bypassed(self):
        self.spec['certification']['position_tolerance_m'] = .1
        with self.assertRaisesRegex(ValueError, 'frozen'):
            self.evidence()
        self.spec['certification']['position_tolerance_m'] = .03
        self.report['derived_candidates']['skill_4']['truth']['held'] = False
        with self.assertRaisesRegex(ValueError, 'native bag grasp'):
            self.evidence()

    def test_training_source_is_not_a_validation_candidate(self):
        self.spec['requests']['split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'frozen'):
            self.evidence()

    def test_selected_certification_reuses_existing_worker_and_propagates_failure(self):
        packet = self.evidence(['skill_5'])
        writes = []
        def certify(spec, output, write, mode):
            self.assertEqual([r['occurrence_id'] for r in spec['requests']['requests']], ['skill_5'])
            self.assertEqual(spec['certification'], derived.FROZEN_SETTINGS)
            self.assertEqual(mode, 'official_stage_certification')
            write(output, dict(identity=self.report['identity'], passed=False))
            return 1
        with patch.object(derived, 'derived_evidence', return_value=packet), \
             patch('benchmarks.b1k2026.simulation.official_stage_certify.run', side_effect=certify):
            code = derived.run(self.spec, self.root/'new-report.json',
                lambda path,value:writes.append(value), project=self.project,
                trace_root=self.root, occurrence_ids=['skill_5'], trace_report_sha256='pinned')
        self.assertEqual(code, 1)
        self.assertFalse(writes[0]['passed'])
        self.assertEqual(writes[0]['derived_evidence']['trace_job'], 'trace')

    def test_remainder_goal_requires_joint_xy_yaw_and_consecutive_post_action_ticks(self):
        request = self.rows[4]
        samples = copy.deepcopy(self.report['carry']['samples'])
        target = dict(stage_id=STAGE_IDS[4], navigation=dict(xy=[1,0],yaw=0,
            position_tolerance_m=.03,yaw_tolerance_rad=.03,calibration_verified=True))
        # XY succeeds on even ticks, yaw on odd ticks: never jointly successful.
        for row in samples:
            row['robot_pose'] = self.pose(1 if row['frame']%2==0 else 0)
            if row['frame']%2==0:
                row['robot_pose']['quaternion'] = [0,0,1,0]
        result = derived.remainder_measurement(request, samples, target, derived.FROZEN_SETTINGS)
        self.assertEqual(result['goal_ticks'], 0)
        self.assertFalse(result['original_remainder_goal_passed'])
        # Initial goal plus two post-action ticks must not satisfy hold_steps=3.
        for row in samples:
            row['robot_pose'] = self.pose(1 if row['frame']<=42 else 0)
        result = derived.remainder_measurement(request, samples, target, derived.FROZEN_SETTINGS)
        self.assertEqual(result['maximum_consecutive_goal_ticks'],2)
        self.assertFalse(result['original_remainder_goal_passed'])


class ContinuousPhysicalContractTests(unittest.TestCase):
    """Synthetic contract evidence, not a real continuous rollout receipt."""
    def execute(self, budget=20):
        from benchmarks.b1k2026.evaluation.stage_runner import run_stage_unit
        from benchmarks.b1k2026.evaluation.task40_predicates import stage_goal, stage_precondition
        class Backend:
            ticks = restores = resets = inferences = 0
            def __init__(self):
                self.actions = []
            def restore(self, ref):
                self.restores += 1
            def reset_policy(self, prompt):
                self.resets += 1
            def observe(self):
                return self.ticks
            def infer_chunk(self, observation, prompt):
                self.inferences += 1
                return list(range(1,13))
            def step(self, action):
                self.ticks += 1
                self.actions.append(action)
                return False
            def truth(self):
                return dict(open=self.ticks<3, inside=True, held=False,
                    on_bar=False, toggled_on=self.ticks>=8)
            def precondition(self, stage):
                return stage_precondition(stage['stage_id'], self.truth())
            def goal(self, ref):
                return stage_goal(ref, self.truth())
        unit = dict(unit_id='synthetic',source_episode_id=8180,missing=[],state_ref='initial',
            transition_gaps=[[2880,3033]], stages=[dict(stage_id=s,occurrence_id=s,
                goal_ref=s,prompt='task') for s in STAGE_IDS[6:8]])
        backend = Backend()
        result = run_stage_unit(unit,backend,execution='continuous',hold_steps=3,
            budgets={s:budget for s in STAGE_IDS[6:8]})
        return backend,result

    def test_physical_state_policy_history_and_pending_actions_survive_boundary(self):
        backend,result = self.execute()
        self.assertTrue(result['sequence_success'])
        self.assertEqual((backend.restores,backend.resets,backend.inferences),(1,1,1))
        self.assertEqual(backend.actions,list(range(1,11)))
        self.assertEqual([s['steps'] for s in result['stages']],[5,5])

    def test_not_reached_after_previous_stage_timeout(self):
        backend,result = self.execute(budget=3)
        self.assertTrue(result['valid'])
        self.assertFalse(result['sequence_success'])
        self.assertEqual([s['status'] for s in result['stages']],['failed','not_reached'])
        self.assertEqual(backend.actions,[1,2,3])


class DerivedReplayGateTests(unittest.TestCase):
    def test_every_native_gate_still_required_and_remainder_uses_actual_actions(self):
        from benchmarks.b1k2026.simulation.stage_states import certify_replay_state
        for failure in (None,'roundtrip','stability','precondition','initial_goal','remainder'):
            with self.subTest(failure=failure):
                class Store:
                    def probe_restore(self, entry, **kwargs):
                        return dict(roundtrip=dict(passed=failure!='roundtrip'),
                            stability=dict(passed=failure!='stability'),**kwargs)
                consumed = []
                actions = [11,12,13,14]
                entry = dict(restore_verified=False,source=dict(start_action_index=0,
                    end_action_index_exclusive=4,source_action_length=4,source_action_sha256='fixture'))
                def step(action):
                    consumed.append(action)
                    return False
                def goal():
                    return failure=='initial_goal' or (failure!='remainder' and len(consumed)>=2)
                with patch('benchmarks.b1k2026.simulation.stage_states.action_digest',return_value='fixture'):
                    result = certify_replay_state(Store(),entry,actions=actions,start=0,end=4,
                        step=step,goal=goal,precondition=lambda:failure!='precondition',
                        propagation_steps=4,roundtrip_atol=.002,stability_atol=.003,hold_steps=3)
                self.assertEqual(result['restore_verified'],failure is None)
                self.assertEqual(consumed,actions if failure in (None,'remainder') else [])


if __name__ == '__main__':
    unittest.main()
