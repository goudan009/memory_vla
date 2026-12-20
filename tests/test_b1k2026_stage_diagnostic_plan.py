import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from benchmarks.b1k2026.stages.registry import StageRegistry
from benchmarks.b1k2026.evaluation.stage_bundle import diagnostic_plan
from benchmarks.b1k2026.evaluation.stage_bundle import selected_bundle


class DiagnosticPlanTest(unittest.TestCase):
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

    def test_reject_unverified_stage_or_other_episode(self):
        for ids,episode in ((['c'],8180),(['a'],8181)):
            with self.assertRaises(ValueError):
                self.plan(ids,episode=episode)
