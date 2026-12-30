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
            with patch('benchmarks.b1k2026.evaluation.workbench.stage_job_summary', return_value=summary), \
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
                     'remaining_units':0,'units':[{'valid':2,'success':1}]}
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

    def test_legacy_filter_does_not_read_native_artifacts(self):
        manager = LaunchManager.__new__(LaunchManager)
        manager.lock = threading.RLock()
        manager.jobs = [{'plan': {'kind': 'b1k2026_websocket'}}, {'plan': {'kind': 'legacy'}}]
        with patch.object(manager, '_status', return_value={'id': 'legacy'}) as status:
            self.assertEqual(manager.snapshot_legacy(), [{'id': 'legacy'}])
            status.assert_called_once_with(manager.jobs[1])


if __name__ == '__main__':
    unittest.main()
