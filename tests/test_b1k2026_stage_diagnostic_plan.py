import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from benchmarks.b1k2026.stages.registry import StageRegistry
from benchmarks.b1k2026.evaluation.stage_bundle import diagnostic_plan
from benchmarks.b1k2026.evaluation.stage_bundle import selected_bundle
from benchmarks.b1k2026.evaluation.workbench import stage_research_denominator_eligible


class DiagnosticPlanTest(unittest.TestCase):
    def test_continuous_boundary_protocol_cannot_reenter_research_denominator(self):
        diagnostic=dict(continuous_boundary_protocol='task40-nav-door-boundary-v2',
                        research_denominator_eligible=False)
        self.assertFalse(stage_research_denominator_eligible(
            engineering_smoke=False,navigation_window=None,diagnostic=diagnostic))
        self.assertTrue(stage_research_denominator_eligible(
            engineering_smoke=False,navigation_window=None,diagnostic={}))
        self.assertFalse(stage_research_denominator_eligible(
            engineering_smoke=False,navigation_window='fixed_window_v1',diagnostic={}))
        self.assertFalse(stage_research_denominator_eligible(
            engineering_smoke=True,navigation_window=None,diagnostic={}))

    def test_base_pose_plan_pins_frame_checkpoint_seeds_and_extra_contact_source(self):
        from benchmarks.b1k2026.evaluation.stage_runner import BASE_POSE_CAPTURE, BASE_POSE_CHECKPOINT, BASE_POSE_CONDITIONS
        door='task040_8f4e844fcf43'
        registry=StageRegistry(dict(schema_version=1,task_id=40,dataset_revision='fixture',
            annotation_revision='fixture',task_prompt='task',
            stages=[dict(stage_id=door,label=door),dict(stage_id='end',label='end')],
            episodes=[dict(source_episode_id=8180,length=1210,occurrences=[
                dict(stage_id=door,occurrence_id='door',start=780,end=1209),
                dict(stage_id='end',occurrence_id='end',start=1209,end=1210)])]))
        capture=dict(job_id=BASE_POSE_CAPTURE,sha256='a'*64,
            bundle=dict(source_episode_id=8180,settings=dict(hold_steps=3),entries={
                'door':dict(truth={},source=dict(start_action_index=780))}),
            available={'door':dict(stage_id=door,state_ref='state:frame780',goal_ref='goal:door')})
        kwargs=dict(rollouts=3,seed=42,attempt=1,record_video=True,stage_budget_steps=858,
            checkpoint_sha256=BASE_POSE_CHECKPOINT,task_prompt='task',capture_job_id=BASE_POSE_CAPTURE,
            stage_base_pose=dict(forward_m=.1,left_m=0,yaw_deg=0))
        with patch('benchmarks.b1k2026.evaluation.stage_bundle.load_capture',return_value=capture), \
             patch('benchmarks.b1k2026.evaluation.stage_bundle.validate_capture_entry'), \
             patch('benchmarks.b1k2026.evaluation.stage_bundle.capture_door_completion',return_value={}), \
             patch('benchmarks.b1k2026.evaluation.stage_bundle.digest',return_value='d'*64):
            def make(options):
                return diagnostic_plan(Path('.'),registry,registry.select([door],execution='independent'),8180,**options)
            plan=make(kwargs)
            self.assertEqual([u['seed'] for u in plan['units']],[42,43,44])
            self.assertEqual([u['budgets'] for u in plan['units']],[{'door':858}]*3)
            self.assertEqual([u['stage_base_pose'] for u in plan['units']],[kwargs['stage_base_pose']]*3)
            self.assertIn('benchmarks/b1k2026/evaluation/spatial_truth.py',plan['source_sha256'])
            self.assertFalse(plan['research_denominator_eligible'])
            tail=make(dict(kwargs,seed=43,rollouts=2))
            self.assertEqual([u['seed'] for u in tail['units']],[43,44])
            matrix=set()
            for offsets in BASE_POSE_CONDITIONS:
                pose=dict(zip(('forward_m','left_m','yaw_deg'),offsets))
                seeds=[]
                for start,count in ((42,3),(45,2)):
                    part=make(dict(kwargs,stage_base_pose=pose,seed=start,rollouts=count))
                    self.assertFalse(part['research_denominator_eligible'])
                    seeds.extend(u['seed'] for u in part['units'])
                self.assertEqual(seeds,[42,43,44,45,46])
                matrix.update((offsets,n) for n in seeds)
            self.assertEqual(len(matrix),35)
            self.assertEqual([u['seed'] for u in make(dict(kwargs,seed=46,rollouts=1))['units']],[46])
            for extra in (dict(checkpoint_sha256='b'*64),dict(seed=46,rollouts=2),dict(rollouts=4),
                          dict(seed=41,rollouts=1),dict(seed=47,rollouts=1),dict(seed=True),
                          dict(rollouts=True),dict(rollouts=0),dict(seed_stride=True),
                          dict(stage_budget_steps=859),dict(capture_job_id='other'),dict(door_condition='closed')):
                with self.subTest(extra=extra),self.assertRaises(ValueError): make(dict(kwargs,**extra))
            capture['bundle']['entries']['door']['source']['start_action_index']=779
            with self.assertRaisesRegex(ValueError,'frame780'): make(kwargs)

    def test_source_catalog_keeps_default_and_verifies_exact_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            default=dict(job_id='old',bundle_sha256='a'*64)
            other=dict(job_id='new',bundle_sha256='b'*64)
            (root/'task040.native.json').write_text(json.dumps(default))
            (root/'task040.episode8184.native.json').write_text(json.dumps(other))
            with patch('benchmarks.b1k2026.evaluation.stage_bundle.catalog_root',return_value=root), \
                 patch('benchmarks.b1k2026.evaluation.stage_bundle.load_bundle') as load:
                load.return_value=dict(bundle=dict(source_episode_id=8184))
                selected_bundle(root,self.registry,source_episode_id=8184)
                self.assertEqual(load.call_args.args[2],'new')
                self.assertEqual(load.call_args.kwargs['expected_sha'],'b'*64)
                self.assertTrue(load.call_args.kwargs['verify_files'])
                load.return_value=dict(bundle=dict(source_episode_id=8180))
                selected_bundle(root,self.registry)
                self.assertEqual(load.call_args.args[2],'old')
                with self.assertRaisesRegex(ValueError,'no certified native snapshots'):
                    selected_bundle(root,self.registry,source_episode_id=8182)
            self.assertEqual(json.loads((root/'task040.native.json').read_text()),default)

    def setUp(self):
        self.registry=StageRegistry(dict(schema_version=1,task_id=40,dataset_revision='fixture',
            annotation_revision='fixture',task_prompt='task',
            stages=[dict(stage_id=s,label=s) for s in ('a','b','c')],
            episodes=[dict(source_episode_id=8180,length=30,occurrences=[
                dict(stage_id=s,occurrence_id=s,start=i*10,end=(i+1)*10)
                for i,s in enumerate(('a','b','c'))])]))
        self.bundle=dict(job_id='20261130-200856-512368c1',sha256='a'*64,
            bundle=dict(source_episode_id=8180,settings=dict(hold_steps=2),
                        entries={s:dict(truth={}) for s in ('a','b')}),
            available={s:dict(stage_id=s,state_ref='state:'+s,goal_ref='goal:'+s) for s in ('a','b')})

    def plan(self,ids,execution='continuous',episode=8180):
        with patch('benchmarks.b1k2026.evaluation.stage_bundle.selected_capture',return_value=self.bundle), \
             patch('benchmarks.b1k2026.evaluation.stage_bundle.validate_capture_entry'), \
             patch('benchmarks.b1k2026.evaluation.stage_bundle.digest',return_value='d'*64):
            return diagnostic_plan(Path('.'),self.registry,self.registry.select(ids,execution=execution),
                episode,rollouts=2,seed=42,attempt=1,record_video=True,
                checkpoint_sha256='c'*64,task_prompt='task')

    def test_continuous_and_independent(self):
        p=self.plan(['a','b'])
        self.assertEqual(len(p['units']),2)
        self.assertEqual(p['units'][0]['state_ref'],'state:a')
        self.assertEqual(p['units'][0]['budgets'],{'a':20,'b':20})
        self.assertEqual([u['seed'] for u in p['units']],[42,43])
        q=self.plan(['a','b'],'independent')
        self.assertEqual(len(q['units']),4)
        self.assertEqual(q['units'][1]['state_ref'],'state:b')
        self.assertEqual(len({u['video_ref'] for u in q['units']}),4)
        self.assertFalse(q['legacy_equivalence_verified'])

    def test_exact_task40_continuous_pair_auto_binds_new_protocol(self):
        from benchmarks.b1k2026.evaluation.stage_runner import TASK40_CONTINUOUS_BOUNDARY,NAVIGATION_STAGES
        registry=StageRegistry(dict(schema_version=1,task_id=40,dataset_revision='fixture',
            annotation_revision='fixture',task_prompt='task',
            stages=[dict(stage_id=s,label=s) for s in (*NAVIGATION_STAGES,'task040_tail')],
            episodes=[dict(source_episode_id=8180,length=1210,occurrences=[
                dict(stage_id=NAVIGATION_STAGES[0],occurrence_id='nav',start=0,end=780),
                dict(stage_id=NAVIGATION_STAGES[1],occurrence_id='door',start=780,end=1209),
                dict(stage_id='task040_tail',occurrence_id='tail',start=1209,end=1210)])]))
        capture=dict(job_id='capture',sha256='a'*64,
            bundle=dict(source_episode_id=8180,settings=dict(hold_steps=3),entries={
                'nav':dict(truth={}), 'door':dict(truth={},source=dict(start_action_index=780))}),
            available={
                'nav':dict(stage_id=NAVIGATION_STAGES[0],state_ref='state:nav',goal_ref='goal:nav'),
                'door':dict(stage_id=NAVIGATION_STAGES[1],state_ref='state:door',goal_ref='goal:door')})
        selection=registry.select(list(NAVIGATION_STAGES),execution='continuous')
        with patch('benchmarks.b1k2026.evaluation.stage_bundle.selected_capture',return_value=capture), \
             patch('benchmarks.b1k2026.evaluation.stage_bundle.validate_capture_entry'), \
             patch('benchmarks.b1k2026.evaluation.stage_bundle.capture_door_completion',return_value={'target_rad':1.5}), \
             patch('benchmarks.b1k2026.evaluation.stage_bundle.digest',return_value='d'*64):
            plan=diagnostic_plan(Path('.'),registry,selection,8180,rollouts=1,seed=42,attempt=1,
                record_video=True,checkpoint_sha256='c'*64,task_prompt='task')
        self.assertEqual(plan['continuous_boundary_protocol'],TASK40_CONTINUOUS_BOUNDARY)
        self.assertEqual(plan['units'][0]['continuous_boundary_protocol'],TASK40_CONTINUOUS_BOUNDARY)
        self.assertFalse(plan['research_denominator_eligible'])
        self.assertEqual(list(plan['units'][0]['budgets'].values()),[1560,858])
        self.assertNotIn('engineering_only',plan)

    def test_reject_unverified_stage_or_other_episode(self):
        for ids,episode in ((['c'],8180),(['a'],8181)):
            with self.assertRaises(ValueError):
                self.plan(ids,episode=episode)

    def test_gripper_intervention_is_frozen_in_each_opening_unit(self):
        door="task040_8f4e844fcf43"
        registry=StageRegistry(dict(schema_version=1,task_id=40,dataset_revision="fixture",
            annotation_revision="fixture",task_prompt="task",stages=[dict(stage_id=door,label=door),dict(stage_id="other",label="other")],
            episodes=[dict(source_episode_id=8180,length=60,occurrences=[dict(stage_id=door,occurrence_id=door,start=0,end=30),dict(stage_id="other",occurrence_id="other",start=30,end=60)])]))
        bundle=dict(job_id="capture",sha256="a"*64,bundle=dict(source_episode_id=8180,settings=dict(hold_steps=2),entries={door:dict(truth={})}),available={door:dict(stage_id=door,state_ref="state",goal_ref="goal")})
        config=dict(mode="oracle_release",hold_ticks=12,release_angle_deg=25)
        with patch('benchmarks.b1k2026.evaluation.stage_bundle.selected_capture',return_value=bundle),              patch('benchmarks.b1k2026.evaluation.stage_bundle.validate_capture_entry'),              patch('benchmarks.b1k2026.evaluation.stage_bundle.capture_door_completion',return_value={"target_rad":1.5}),              patch('benchmarks.b1k2026.evaluation.stage_bundle.digest',return_value='d'*64):
            kwargs=dict(rollouts=2,seed=42,attempt=1,record_video=True,checkpoint_sha256='c'*64,task_prompt='task')
            control=diagnostic_plan(Path('.'),registry,registry.select([door],execution="independent"),8180,**kwargs)
            self.assertNotIn("stage_gripper_intervention",control)
            plan=diagnostic_plan(Path('.'),registry,registry.select([door],execution="independent"),8180,stage_gripper_intervention=config,**kwargs)
            self.assertEqual(plan["stage_gripper_intervention"],config)
            self.assertEqual([u["stage_gripper_intervention"] for u in plan["units"]],[config,config])
            self.assertEqual(plan["source_sha256"],control["source_sha256"])
            self.assertEqual([u["state_ref"] for u in plan["units"]],[u["state_ref"] for u in control["units"]])
            with self.assertRaisesRegex(ValueError,"independent Task40 open-door"):
                diagnostic_plan(Path('.'),registry,registry.select(["other"],execution="independent"),8180,stage_gripper_intervention=config,**kwargs)
