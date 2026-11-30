import copy
import json
from pathlib import Path
import tempfile
import unittest
from benchmarks.b1k2026.training.stage_acceptance import collect_stage_acceptance, verify_stage_acceptance
from benchmarks.b1k2026.training.stage_validation import PROTOCOL


class FormalGateTest(unittest.TestCase):
    def test_exact_live_preflight_and_validation_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            cp=root/'step000004/checkpoint'
            cp.mkdir(parents=True)
            (root/'validation').mkdir()
            run='b1k2026__v0__v00__train008__preflight001'
            selection=dict(stage_ids=['a'],execution='continuous',language='task',registry_sha256='r'*64)
            plan=dict(request=dict(run_id='formal',engineering_only=False,preflight_only=False,
                accept_preflight=run,gpus=[0,1],stage_selection=selection),
                stage_binding=dict(binding_sha256='b'*64,stage_selection=selection),
                training_protocol='n17-stage-preflight-v1',data_manifest_sha256='d'*64,
                source_revision='revision',adapter_source_sha256={'worker':'s'*64})
            previous=copy.deepcopy(plan)
            previous.update(run_id=run,formal_training=False)
            previous['request'].update(run_id=run,engineering_only=True,preflight_only=True,
                                      pause_after_steps=2,stop_after_steps=4)
            previous['request'].pop('accept_preflight')
            def put(path,data):
                path.write_text(json.dumps(data))
            put(root/'job.json',previous)
            put(root/'status.json',dict(state='complete',step=4))
            put(root/'checkpoint_index.json',dict(checkpoint=str(cp)))
            identity=dict(run_id=run,optimizer_step=4,world_size=2,rank_update_verified=[0,1],
                complete=True,parameter_update_verified=True,training_protocol=plan['training_protocol'],
                stage_binding_sha256='b'*64,data_manifest_sha256='d'*64,
                adapter_source_sha256=plan['adapter_source_sha256'],checkpoint_sha256='c'*64)
            put(cp/'b1k2026_training.json',identity)
            (root/'resume_events.jsonl').write_text('\n'.join(json.dumps(dict(rank=r,step=2,optimizer_max_step=2)) for r in [0,1]))
            with self.assertRaisesRegex(ValueError,'held-out'):
                collect_stage_acceptance(plan,root,verify_weights=False)
            result=dict(passed=True,protocol=PROTOCOL,training_run=run,checkpoint=str(cp),
                checkpoint_sha256='c'*64,step=4,stage_binding_sha256='b'*64,
                stage_selection=selection,data_manifest_sha256='d'*64,samples=20,
                selected_episodes=4,validation_loss=.01,action_mae=.02)
            path=root/'validation/job.json'
            put(path,result)
            plan['stage_acceptance']=collect_stage_acceptance(plan,root,verify_weights=False)
            self.assertEqual(verify_stage_acceptance(plan),plan['stage_acceptance'])
            put(path,dict(result,checkpoint_sha256='x'*64))
            with self.assertRaisesRegex(ValueError,'held-out'):
                verify_stage_acceptance(plan)
            put(path,result)
            changed=copy.deepcopy(plan)
            changed['request']['gpus']=[2,3]
            with self.assertRaisesRegex(ValueError,'recipe'):
                verify_stage_acceptance(changed)
