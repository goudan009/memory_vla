import json
from pathlib import Path
import sys
import tempfile
import threading
import shutil
import subprocess
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation/scripts'))
from groot_web_launch import LaunchManager


class CatalogTests(unittest.TestCase):
    def test_catalog_preserves_registered_train_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = LaunchManager.__new__(LaunchManager)
            manager.root = Path(tmp)
            manager.lock = threading.RLock()
            output = manager.root / 'Output/B1k2026/v0/v00/train010/step006000/eval/task040/eval001'
            output.mkdir(parents=True)
            identity = {'checkpoint': {'path': str(output.parents[2] / 'checkpoint')},
                        'training_identity': {'run_id': 'b1k2026__v0__v00__train010',
                                              'complete': True, 'optimizer_step': 6000}}
            plan = {'kind': 'b1k2026_websocket', 'version': 'V_0_0', 'output': str(output),
                    'policy_identity': identity, 'task_id': 'make_microwave_popcorn',
                    'policy_port': 5591, 'stage_protocol': 'diagnostic-stage-v1',
                    'stage_plan': {}}
            job = {'id': 'test010', 'plan': plan, 'process': Mock(), 'gpus': {0},
                   'started_at': '2026-12-09 18:07:54'}
            job['process'].poll.return_value = 0
            manager.jobs = [job]
            summary = {'protocol': 'diagnostic-stage-v1', 'recorded_units': 10, 'planned_units': 10,
                       'remaining_units': 0}
            with patch('benchmarks.b1k2026.evaluation.workbench.stage_job_summary',
                       return_value={'summary': summary, 'records': []}), \
                    patch.object(manager, '_status', side_effect=ValueError('historical artifact malformed')):
                catalog = manager.snapshot_native(catalog=True)
                full = manager.snapshot_native()
            self.assertEqual(len(catalog), 1)
            self.assertEqual(catalog[0]['folder'], output.relative_to(manager.root).as_posix())
            self.assertEqual(catalog[0]['policy_identity']['training_identity']['optimizer_step'], 6000)
            self.assertEqual(catalog[0]['stage_summary']['recorded_units'], 10)
            self.assertEqual(full[0]['id'], 'test010')
            self.assertIn('detail_error', full[0])
            self.assertEqual(full[0]['management'], {})

    def test_native_stage_family_before_compaction(self):
        """Production catalog computes the grouping before dropping source fields."""
        with tempfile.TemporaryDirectory() as tmp:
            manager = LaunchManager.__new__(LaunchManager)
            manager.root = Path(tmp)
            manager.lock = threading.RLock()
            checkpoint = '7' * 64
            stage_id = 'task040_8f4e844fcf43'
            request = {'checkpoint_sha256': checkpoint, 'seed': 20261238, 'rollouts': 2,
                       'stage_gripper_intervention': {'mode':'empty_retry','hold_ticks':12},
                       'engineering_only':True,
                       'stage_selection': {'execution':'independent','language':'task','stage_ids':[stage_id]}}
            def registered(uid, ordinal, adapter):
                output = manager.root / f'Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval{ordinal:03d}'
                output.mkdir(parents=True)
                plan = {'kind':'b1k2026_websocket','version':'V_0_2','output':str(output),
                        'job_id':uid,'task_id':'make_microwave_popcorn','checkpoint_sha256':checkpoint,
                        'policy_port':5630,'request':request,'stage_protocol':'diagnostic-stage-v1',
                        'research_denominator_eligible':False,'engineering_smoke':True,
                        'policy_identity':{'checkpoint_sha256':checkpoint,'control_mode':'temporal_ensemble',
                            'source':{'revision':'ace36d935b376fbf25cd56371e23877b95407c40'},
                            'adapter_source':'/registered/snapshot/'+adapter*64},
                        'stage_plan':{'protocol':'diagnostic-stage-v1',
                            'selection':request['stage_selection'],'bundle_job':'capture',
                            'bundle_sha256':'3'*64,'registry_sha256':'e'*64,'checkpoint_sha256':checkpoint,
                            'task_prompt':'original task prompt','source_sha256':{'stage_runner.py':'4'*64},
                            'door_completion':{'protocol':'demonstrated-door-angle-v1','tolerance_rad':.03},
                            'stage_gripper_intervention':request['stage_gripper_intervention'],
                            'units':[{'seed':seed,'execution':'independent','source_episode_id':8180,
                                'start_frame':780,'end_frame_exclusive':1209,'state_ref':'native-state:registered',
                                'stages':[{'stage_id':stage_id,'occurrence_id':'skill_1'}],'hold_steps':3,'budgets':{'skill_1':858},
                                'stage_gripper_intervention':request['stage_gripper_intervention']}
                                for seed in (20261238,20261239)]}}
                (output/'job.json').write_text(json.dumps(plan))
                return {'id':uid,'plan':plan,'process':Mock(pid=0,poll=lambda:0),
                        'gpus':{0},'started_at':'2026-12-30 00:00:00'}
            manager.jobs = [registered('a',1,'a'),registered('b',2,'b')]
            summary={'protocol':'diagnostic-stage-v1','recorded_units':2,'planned_units':2,
                     'remaining_units':0,'units':[{'valid':2,'invalid':0,'success':1}]}
            payload={'summary':summary,'records':[{'valid':True,'sequence_success':False,'stages':[]},
                                                   {'valid':True,'sequence_success':True,'stages':[]}]}
            with patch('benchmarks.b1k2026.evaluation.workbench.stage_job_summary',return_value=payload):
                rows={r['id']:r for r in manager.snapshot_native(catalog=True)}
            a,b=rows['a'],rows['b']
            self.assertNotIn('source_sha256',a['stage_plan'])
            self.assertNotIn('adapter_source',a['policy_identity'])
            self.assertEqual(a['evaluation_family']['id'],b['evaluation_family']['id'])
            self.assertNotEqual(a['evaluation_family']['protocol_batch'],b['evaluation_family']['protocol_batch'])
            self.assertEqual(a['evaluation_family']['seeds'],[20261238,20261239])
            self.assertTrue(a['evaluation_family']['display_only'])
            self.assertTrue(a['evaluation_family']['legacy_engineering_only'])
            self.assertEqual(a['evaluation_category'],'archived')  # old ledger short-batch rule stays
            self.assertEqual(a['valid_episodes'],2)
            self.assertEqual(a['physical_evaluation_name'],'eval001')
            self.assertEqual(b['physical_evaluation_name'],'eval002')
            if shutil.which('node'):
                src=(ROOT/'workbench/ui/unified_workbench.js').read_text()
                helper=src[src.index('function pureStageFamily('):src.index('function evaluationPresentation(')]
                helper+=src[src.index('function matrixRecordsForLane('):src.index('function matrixForTask(')]
                script=helper+"""
const assert=require('node:assert/strict');
const row=JSON.parse(process.argv[1]);
assert(pureStageFamily(row.evaluation_family));
assert(!pureStageFamily({...row.evaluation_family,seeds:[1,1]}));
assert(!pureStageFamily(null));
const lanes=[{evaluationLane:{key:'stage:door'},children:['a','b']},{evaluationLane:{key:'stage:door'},children:['b','c']},{evaluationLane:{key:'stage:bag'},children:['d']}];
assert.deepEqual(matrixRecordsForLane(lanes,'stage:door',id=>id),['a','b','c']);
"""
                subprocess.run(['node','-e',script,json.dumps(a)],check=True)

    def test_navigation_observation_catalog_never_pairs_or_scores(self):
        from workbench.experiments.evaluation_ledger import NAVIGATION_OBSERVATION_MODE
        mode=NAVIGATION_OBSERVATION_MODE
        with tempfile.TemporaryDirectory() as tmp:
            manager=LaunchManager.__new__(LaunchManager)
            manager.root=Path(tmp)
            manager.evaluation=manager.root
            manager.lock=threading.RLock()
            output=manager.root/'Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval001'
            output.mkdir(parents=True)
            stage_plan=dict(navigation_observation_mode=mode,selection=dict(
                stage_ids=['task040_a0a78df61be3','task040_8f4e844fcf43']))
            plan=dict(kind='b1k2026_websocket',version='V_0_2',output=str(output),
                      task_id='make_microwave_popcorn',policy_port=5591,rollouts=1,
                      stage_protocol='diagnostic-stage-v1',stage_plan=stage_plan,
                      engineering_smoke=True,research_denominator_eligible=False,
                      navigation_observation_mode=mode,navigation_observation_sha256='a'*64,
                      request=dict(navigation_observation_mode=mode))
            job=dict(id='window',plan=plan,process=Mock(pid=0,poll=lambda:0),gpus={0},
                     started_at='2026-12-30 00:00:00',command=[],log_path=output/'job.log')
            manager.jobs=[job]
            summary=dict(protocol='diagnostic-stage-v1',navigation_observation_mode=mode,
                         navigation_observation=dict(eligible_valid=1,actual_steps=[2418],completed_budget=1,
                                                     native_terminated=0,research_denominator_eligible=False),
                         units=[dict(valid=1,success=0,success_rate=None)],stages=[],transitions=[],
                         planned_units=1,recorded_units=1,remaining_units=0)
            payload=dict(summary=summary,records=[dict(unit_id='x',valid=True,steps=2418,
                sequence_success=False,video_ref='videos/x.mp4',stages=[dict(status='failed')])])
            with patch('benchmarks.b1k2026.evaluation.workbench.stage_job_summary',return_value=payload):
                row=manager.snapshot_native(catalog=True)[0]
                paired=manager._native_catalog_entry(job,include_pairing=True)
                (output/'videos').mkdir()
                (output/'videos/x.mp4').write_bytes(b'video')
                (output/'evaluation.json').write_text(json.dumps({
                    'workbench_job_id': 'window', 'state': 'starting'}))
                with patch('groot_web_launch.v12_artifacts',return_value=[]),patch('groot_live_preview.read_preview',return_value={'environments':[]}):
                    full=manager._status(job)
                assert full['stage_records']==[]
                assert full['navigation_observation_sha256']=='a'*64
                assert full['navigation_observation_records']==payload['records']
                assert full['navigation_observation_records'][0]['video_ref']=='videos/x.mp4'
                assert full['videos']==['videos/x.mp4']
                assert full['management']['resume_remaining'] is False
                archive=json.loads((output/'evaluation.json').read_text())
                assert archive['navigation_observation_records']==payload['records']
                assert archive['stage_records']==[]
                assert archive['navigation_observation_sha256']=='a'*64
            assert row['navigation_observation_mode']==mode
            assert row['navigation_observation_sha256']=='a'*64
            assert row['stage_plan']['navigation_observation_mode']==mode
            assert row['evaluation_request']['navigation_observation_mode']==mode
            assert row['navigation_observation']['actual_steps']==[2418]
            assert row['evaluation_category']=='engineering' and row['evaluation_family'] is None
            assert row['stage_metric_records'] is None
            assert row['management']['append'] is False and row['management']['resume_remaining'] is False
            assert paired['paper_terminal_records_complete'] is False
            assert paired['paper_evaluation_scope'] is None and 'paper_pairing' not in paired

    def test_navigation_observation_start_requires_exact_frozen_preview(self):
        from workbench.experiments.evaluation_ledger import NAVIGATION_OBSERVATION_MODE
        manager=LaunchManager.__new__(LaunchManager)
        request={'navigation_observation_mode':NAVIGATION_OBSERVATION_MODE}
        with patch.object(manager,'prepare') as prepare:
            with self.assertRaisesRegex(ValueError,'exact preview'):
                manager.start(request)
            prepare.assert_not_called()
            prepare.return_value={'plan':dict(navigation_observation_mode=NAVIGATION_OBSERVATION_MODE,
                                               navigation_observation_sha256='b'*64)}
            with self.assertRaisesRegex(ValueError,'preview identity mismatch'):
                manager.start(dict(request,expected_navigation_observation_sha256='a'*64))
            prepare.assert_called_once()

    def test_base_pose_start_requires_exact_frozen_preview_before_allocation(self):
        manager=LaunchManager.__new__(LaunchManager)
        request=dict(stage_base_pose=dict(forward_m=.1,left_m=0.,yaw_deg=0.))
        with patch.object(manager,'prepare') as prepare:
            with self.assertRaisesRegex(ValueError,'exact preview'):
                manager.start(request)
            prepare.assert_not_called()
            prepare.return_value={'plan':dict(stage_plan=request,stage_base_pose_sha256='b'*64)}
            with self.assertRaisesRegex(ValueError,'preview identity mismatch'):
                manager.start(dict(request,expected_stage_base_pose_sha256='a'*64))
            prepare.assert_called_once()

    def test_base_pose_catalog_never_pairs_or_pools_valid_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager=LaunchManager.__new__(LaunchManager)
            manager.root=Path(tmp);manager.evaluation=manager.root;manager.lock=threading.RLock()
            output=manager.root/'Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval001'
            output.mkdir(parents=True)
            pose=dict(forward_m=.1,left_m=0.,yaw_deg=0.)
            stage=dict(stage_base_pose=pose,selection=dict(stage_ids=['task040_8f4e844fcf43']))
            plan=dict(kind='b1k2026_websocket',version='V_0_2',output=str(output),
                task_id='make_microwave_popcorn',policy_port=5591,rollouts=1,
                stage_protocol='diagnostic-stage-v1',stage_plan=stage,stage_base_pose_sha256='a'*64,
                engineering_smoke=True,research_denominator_eligible=False,request=dict(stage_base_pose=pose))
            job=dict(id='pose',plan=plan,process=Mock(pid=0,poll=lambda:0),gpus={0},
                started_at='2026-12-30 00:00:00',command=[],log_path=output/'job.log')
            summary=dict(units=[],stages=[],transitions=[],stage_base_pose=dict(valid=1,invalid=0),
                planned_units=1,recorded_units=1,remaining_units=0)
            payload=dict(summary=summary,records=[dict(unit_id='u',valid=True,sequence_success=True)])
            with patch('benchmarks.b1k2026.evaluation.workbench.stage_job_summary',return_value=payload):
                row=manager._native_catalog_entry(job,include_pairing=True)
                self.assertIsNone(row['stage_metric_records'])
                self.assertIsNone(row['evaluation_family'])
                self.assertFalse(row['paper_terminal_records_complete'])
                self.assertEqual(row['stage_plan']['stage_base_pose'],pose)

    def test_legacy_filter_does_not_read_native_artifacts(self):
        manager = LaunchManager.__new__(LaunchManager)
        manager.lock = threading.RLock()
        manager.jobs = [{'plan': {'kind': 'b1k2026_websocket'}}, {'plan': {'kind': 'legacy'}}]
        with patch.object(manager, '_status', return_value={'id': 'legacy'}) as status:
            self.assertEqual(manager.snapshot_legacy(), [{'id': 'legacy'}])
            status.assert_called_once_with(manager.jobs[1])


if __name__ == '__main__':
    unittest.main()
