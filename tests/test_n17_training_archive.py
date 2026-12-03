import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks.b1k2026.training.archive import archive_evaluations, report_evaluations, scan_training, trainer_loss_summary


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1]/'scripts'/(name+'.py'))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


archive = script('training_archive')
remote = script('training_archive_remote')


class NativeArchiveTests(unittest.TestCase):
    def test_stage_report_uses_diagnostic_valid_units_and_never_official_q(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            value = dict(checkpoint_id='train005__step006000', workbench_job_id='stage-job',
                state='complete', metrics=[], stage_protocol='diagnostic-stage-v1',
                stage_summary=dict(units=[dict(valid=5, success=0, invalid=1)],
                    stages=[dict(stage_id='door', valid=5, success=0, invalid=1, not_reached=0)]))
            archive.write(root/'native_evaluations/stage/evaluation.json', archive.encoded(value))
            report = '\n'.join(report_evaluations(root, archive.fmt))
            self.assertIn('stage-job | complete | 5 | 0 |', report)
            self.assertIn('阶段诊断', report)
            self.assertIn('无效 1', report)
            self.assertNotIn('stage-job | complete | 0 | 0 | 0', report)

    def test_engineering_archive_requires_explicit_run_refresh(self):
        run = 'b1k2026__v0__v00__train005__preflight001'
        job = dict(run=run, arm='baseline', category='engineering_test', state='complete', step=100)
        detail = dict(configuration=dict(adapter_root='/frozen/test', request=dict(
            base_checkpoint='/base', base_sha256='hash', finetune={})))
        common = SimpleNamespace(**vars(archive))
        common.api = Mock(side_effect=lambda base, action, **kw: {'jobs':[job]} if action.endswith('jobs') else detail)
        common.archive = Mock()
        args = SimpleNamespace(workbench='unused', refresh_run=[])
        scan_training(common, args, Path('/unused'), {}, {'jobs':{}}, [], {})
        common.archive.assert_not_called()
        args.refresh_run = [run]
        scan_training(common, args, Path('/unused'), {}, {'jobs':{}}, [], {})
        self.assertEqual(common.archive.call_args.args[-2]['category'], 'engineering_test')

    def test_historical_trainer_loss_windows_preserve_actual_log_scale(self):
        rows=[dict(step=step,loss=step/1000) for step in range(10,1011,10)]
        windows=trainer_loss_summary(b'\n'.join(json.dumps(r).encode() for r in rows))['windows']
        self.assertEqual(windows[0]['records'],100)
        self.assertAlmostEqual(windows[0]['mean_loss'],0.505)
        self.assertTrue(windows[0]['complete'])
        self.assertFalse(windows[1]['complete'])

    def test_native_collector_retains_metrics_and_curves_not_tensor_payloads(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root/'step002000/checkpoint'
            checkpoint.mkdir(parents=True)
            (root/'metrics.jsonl').write_text('{"step":1,"flow_loss":{"total":0.5}}\n')
            (root/'training_curves.csv').write_text('step,total\n1,0.5\n')
            (checkpoint/'checkpoint_manifest.json').write_text('{"complete":true}')
            (checkpoint/'optimizer.pt').write_bytes(b'not exported')
            (checkpoint/'model.safetensors').write_bytes(b'not exported')
            result = remote.collect(dict(output=str(root),arm='baseline',benchmark='b1k2026'))
            self.assertIn('metrics.jsonl',result['files'])
            self.assertIn('recorded/training_curves.csv',result['files'])
            self.assertIn('recorded/step002000/checkpoint/checkpoint_manifest.json',result['files'])
            self.assertFalse(any(name.endswith(('.pt','.safetensors')) for name in result['files']))

    def test_native_group_loss_and_used_lr_are_not_lost(self):
        metric = b'{"step":1,"flow_loss":{"total":0.5,"base":0.2},"lr_used":0.00001,"global_gradient_norm":0.3}\n'
        result = archive.statistics(metric,{})
        self.assertEqual(result['loss_last100'],0.5)
        self.assertEqual(result['fields']['flow_loss.base']['mean'],0.2)
        self.assertEqual(result['fields']['lr_used']['mean'],0.00001)

    def test_terminal_native_job_mapping_deduplicates_and_failed_export_retries(self):
        job = dict(run='b1k2026__v0__v00__train004',arm='baseline',category='formal_training',
                   benchmark='b1k2026',state='complete',step=6000)
        detail = dict(configuration=dict(adapter_root='/frozen/abc', request=dict(
            base_checkpoint='/base',base_sha256='hash',finetune={'learning_rate':1e-5},
            training={'lr_scheduler_type':'constant_with_warmup'})))
        common = SimpleNamespace(**vars(archive))
        common.api = Mock(side_effect=lambda base,action,**kw: {'jobs':[job]} if action.endswith('jobs') else detail)
        common.archive = Mock(side_effect=RuntimeError('SSH lost'))
        state,done,errors = {'jobs':{}},[],{}
        args = SimpleNamespace(workbench='unused',refresh_run=[])
        scan_training(common,args,Path('/unused'),{},state,done,errors)
        self.assertEqual(state['jobs'],{})
        self.assertEqual(len(errors),1)
        common.archive.side_effect = None
        scan_training(common,args,Path('/unused'),{},state,done,{})
        scan_training(common,args,Path('/unused'),{},state,done,{})
        self.assertEqual(common.archive.call_count,2)
        mapped = common.archive.call_args.args[-1]
        self.assertEqual(mapped['training_parameters']['values']['training.lr_scheduler_type'],'constant_with_warmup')
        self.assertEqual(len(done),1)

    def test_native_evaluation_skips_live_topup_and_verifies_archived_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run='b1k2026__v0__v00__train004'
            marker=root/'Output/B1k2026/v0/v00/train004/continuations/correction001/step009000/eval/task040/eval001/evaluation.json'
            value=dict(run_id=run,checkpoint_id=run+'__step002000',checkpoint_sha256='hash',
                       workbench_job_id='eval-job',state='complete',metrics=[dict(success=False,q_score=0)])
            archive.write(marker,archive.encoded(value))
            raw=marker.parent/'env01/json/301_0.json'
            archive.write(raw,b'{"success":false}')
            common=SimpleNamespace(**vars(archive))
            archive_evaluations(common,root,[dict(output=str(marker.parent),state='running')])
            self.assertFalse((root/archive.REPORT).exists())
            archive_evaluations(common,root,[dict(output=str(marker.parent),state='complete')])
            directory=root/archive.REPORT/'runs/a100'/run/'baseline'
            report='\n'.join(report_evaluations(directory,archive.fmt))
            self.assertIn('eval-job | complete | 1 | 0 | 0',report)
            archive.verify(root)
            first={p:p.read_bytes() for p in directory.rglob('*') if p.is_file()}
            archive_evaluations(common,root,[])
            self.assertEqual(first,{p:p.read_bytes() for p in directory.rglob('*') if p.is_file()})
            copied=next(directory.glob('native_evaluations/*/env01/json/*.json'))
            copied.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Native evaluation checksum'):
                archive.verify(root)

    def test_additive_evaluation_is_included_in_native_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            run='b1k2026__v0__v00__train001'
            marker=root/'Output/B1k2026/v0/v00/train001/continuations/append001/step015000/eval/task040/eval001/evaluation.json'
            archive.write(marker,archive.encoded(dict(run_id=run,checkpoint_id=run+'__step015000',
                checkpoint_sha256='phase-hash',state='complete',workbench_job_id='phase-eval',metrics=[])))
            archive_evaluations(SimpleNamespace(**vars(archive)),root,[])
            archived=list((root/archive.REPORT).glob('runs/a100/*/baseline/native_evaluations/*/evaluation.json'))
            self.assertEqual(len(archived),1)
            self.assertEqual(json.loads(archived[0].read_text())['checkpoint_sha256'],'phase-hash')

    def test_official_evaluation_without_training_run_does_not_block_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            artifacts = root/'Output/B1k2026/v0/v00'
            official = artifacts/'train_official/step150000/eval/task000/eval001/evaluation.json'
            official_data = archive.encoded(dict(run_id=None, checkpoint_id='official-sha256:hash',
                checkpoint_sha256='hash', state='complete', workbench_job_id='official-eval'))
            archive.write(official, official_data)
            run = 'b1k2026__v0__v00__train004'
            trained = artifacts/'train004/step002000/eval/task040/eval001/evaluation.json'
            archive.write(trained, archive.encoded(dict(run_id=run, checkpoint_id=run+'__step002000',
                checkpoint_sha256='trained-hash', state='complete', workbench_job_id='trained-eval')))
            archive_evaluations(SimpleNamespace(**vars(archive)), root, [])
            archived = list((root/archive.REPORT).glob('runs/a100/*/baseline/native_evaluations/*/evaluation.json'))
            self.assertEqual(len(archived), 1)
            self.assertEqual(json.loads(archived[0].read_text())['run_id'], run)
            self.assertEqual(official.read_bytes(), official_data)

    def test_append_archive_records_parent_state_instead_of_generic_initialization(self):
        job = dict(run='b1k2026__v0__v00__train001__append001',arm='baseline',
                   category='additive_training',benchmark='b1k2026',state='complete',step=15000)
        phase = dict(parent_checkpoint='/parent/step006000/checkpoint',parent_checkpoint_sha256='parent-hash')
        detail = dict(configuration=dict(adapter_root='/frozen/new',continuation=phase,request=dict(
            base_checkpoint='/generic',base_sha256='generic-hash',finetune={'learning_rate':3e-5})))
        common = SimpleNamespace(**vars(archive))
        common.api = Mock(side_effect=lambda base,action,**kw:{'jobs':[job]} if action.endswith('jobs') else detail)
        common.archive = Mock()
        scan_training(common,SimpleNamespace(workbench='unused'),Path('/unused'),{}, {'jobs':{}},[],{})
        exported = common.archive.call_args.args[-1]
        self.assertEqual(exported['initial_weights']['path'],phase['parent_checkpoint'])
        self.assertEqual(exported['initial_weights']['sha256'],'parent-hash')
        self.assertIn('retained',exported['initial_weights']['initialization'])


if __name__ == '__main__':
    unittest.main()
