import unittest
from pathlib import Path
from unittest.mock import patch
from benchmarks.b1k2026.stages.registry import StageRegistry
from benchmarks.b1k2026.evaluation.stage_bundle import diagnostic_plan


class DiagnosticPlanTest(unittest.TestCase):
    def setUp(self):
        self.registry=StageRegistry(dict(schema_version=1,task_id=40,dataset_revision='fixture',
            annotation_revision='fixture',task_prompt='task',
            stages=[dict(stage_id=s,label=s) for s in ('a','b','c')],
            episodes=[dict(source_episode_id=8180,length=30,occurrences=[
                dict(stage_id=s,occurrence_id=s,start=i*10,end=(i+1)*10)
                for i,s in enumerate(('a','b','c'))])]))
        self.bundle=dict(job_id='20261130-200856-512368c1',sha256='a'*64,
            bundle=dict(source_episode_id=8180,settings=dict(hold_steps=2)),
            certified={s:dict(state_ref='state:'+s,goal_ref='goal:'+s) for s in ('a','b')})

    def plan(self,ids,execution='continuous',episode=8180):
        with patch('benchmarks.b1k2026.evaluation.stage_bundle.selected_bundle',return_value=self.bundle), \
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

    def test_reject_unverified_stage_or_other_episode(self):
        for ids,episode in ((['c'],8180),(['a'],8181)):
            with self.assertRaises(ValueError):
                self.plan(ids,episode=episode)
