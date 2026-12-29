"""The raw restore probe shares the existing manager and freezes its input."""
import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from benchmarks.b1k2026.simulation import restore_workbench as module
from benchmarks.b1k2026.simulation import restore_probe
from workbench.jobs.benchmarks import BenchmarkManager
from workbench.mcp.job_control import JobControl, _benchmark_config, _preview_digest


def check_restore_route(tmp_path):
    manager = BenchmarkManager(tmp_path)
    catalog = tmp_path/'outputs/b1k2026_stage_registry'
    catalog.mkdir(parents=True)
    (catalog/'task040.json').write_text('{}')
    raw = {'registry_sha256': 'r'*64, 'requests': [
        {'raw_path': '/audited/raw.hdf5', 'raw_sha256': 'a'*64}]}
    native = dict(behavior_root=tmp_path, behavior_python=Path('/usr/bin/python3'))
    with patch.object(module, 'requests', return_value=raw), \
         patch.object(module, 'digest', side_effect=lambda p: 'a'*64), \
         patch.object(module.B1K2026EvaluationMixin, '_v12_config', return_value=native), \
         patch.object(module.subprocess, 'check_output', return_value=module.B1K2026_BEHAVIOR_REVISION), \
         patch('workbench.jobs.benchmarks.local_gpus', return_value=[{'index': 0, 'free_mb': 20000}]):
        plan = manager.prepare(dict(kind=module.KIND, episode=8180, gpu=0,
                                    max_actions=1, notes='held-out restore engineering check'))
    spec = plan['stages'][0]['spec']
    assert plan['ready'] and spec['requests'] == raw and spec['max_actions'] == 1
    assert spec['source_sha256'] == {name: 'a'*64 for name in module.SOURCES}
    assert plan['config']['category'] == 'engineering_test'
    assert 'restore_probe' in plan['commands'][0]


class RestorePreflightTest(unittest.TestCase):
    def run_recovery_parent(self, child, wait):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            spec = root/'spec.json'
            output = root/'restore.json'
            spec.write_text(json.dumps(dict(
                protocol='test', registry_sha256='r'*64, source_sha256={},
                behavior_revision='test', gpu=0, behavior_root=str(root),
                python='/usr/bin/python3', max_actions=592, modes=['p1_recovery'],
                requests=dict(requests=[dict(source_episode_id=8180,
                    raw_path='/audited/raw.hdf5', raw_sha256='a'*64)]))))
            output.with_name('restore.p1_recovery.json').write_text(json.dumps(child))
            with patch.object(sys, 'argv', ['restore_probe', '--spec', str(spec), '--output', str(output)]), \
                 patch('benchmarks.b1k2026.data.manifest.digest', return_value='a'*64), \
                 patch('benchmarks.b1k2026.simulation.environment.prepare_isolated_isaac_apps'), \
                 patch.object(restore_probe.signal, 'signal'), \
                 patch.object(restore_probe.subprocess, 'Popen') as launch:
                launch.return_value.wait.side_effect = wait
                code = restore_probe.main()
                return code, json.loads(output.read_text()), launch.return_value

    def test_recovery_scene_loads_can_finish_beyond_single_replay_budget(self):
        def finish_after_scene_loads(timeout):
            if timeout < 1800:
                raise subprocess.TimeoutExpired('native recovery', timeout)
            return 0

        code, report, process = self.run_recovery_parent(
            dict(passed=True, pair={'complete': True}, actual_physics=True),
            finish_after_scene_loads)
        self.assertEqual(code, 0)
        self.assertTrue(report['passed'])
        self.assertNotIn('timeouts', report)
        self.assertFalse(report['execution_verified'])
        process.terminate.assert_not_called()

    def test_recovery_watchdog_keeps_partial_evidence_without_certifying(self):
        code, report, process = self.run_recovery_parent(
            dict(passed=False, pair=None, phase='alternate_zero', control_steps=220,
                 actual_physics=True, results={'primary_zero': {'nominal_ok': True}}),
            [subprocess.TimeoutExpired('native recovery', 3600), -15])
        self.assertEqual(code, 1)
        self.assertFalse(report['passed'])
        self.assertEqual(report['timeouts'], ['p1_recovery'])
        self.assertEqual(report['physical_diagnostic']['control_steps'], 220)
        self.assertIsNone(report['physical_diagnostic']['pair'])
        self.assertEqual(report['attempts'][0]['outcome'], 'failed')
        process.terminate.assert_called_once()

    def test_additional_source_requires_certification_and_full_budget(self):
        from benchmarks.b1k2026.simulation.stage_certify import validate_settings
        settings = dict(seed=42, propagation_steps=4, roundtrip_atol=.002,
                        stability_atol=.003, position_tolerance_m=.03,
                        yaw_tolerance_rad=.03, hold_steps=3)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            catalog = root/'outputs/b1k2026_stage_registry'
            catalog.mkdir(parents=True)
            (catalog/'task040.json').write_text('{}')
            raw = dict(registry_sha256='r'*64, requests=[dict(
                source_episode_id=8184, source_action_length=3495,
                raw_path='/audited/8184.hdf5', raw_sha256='a'*64)])
            request = dict(kind=module.KIND, episode=8184, gpu=1,
                           max_actions=3495, mode=module.CERTIFY_MODE,
                           certification=validate_settings(settings), notes='new held-out source')
            with patch.object(module, 'requests', return_value=raw) as select, \
                 patch.object(module, 'digest', return_value='a'*64), \
                 patch.object(module.B1K2026EvaluationMixin, '_v12_config', return_value=dict(
                     behavior_root=root, behavior_python=Path('/usr/bin/python3'))), \
                 patch.object(module.subprocess, 'check_output', return_value=module.B1K2026_BEHAVIOR_REVISION), \
                 patch('workbench.jobs.benchmarks.local_gpus', return_value=[dict(index=1, free_mb=42000)]):
                plan = BenchmarkManager(root).prepare(request)
                self.assertEqual(plan['config']['episode'], 8184)
                self.assertEqual(select.call_args.args[1], [8184])
                self.assertEqual(plan['stages'][0]['spec']['requests'], raw)
                with self.assertRaisesRegex(ValueError, 'full recorded action budget'):
                    BenchmarkManager(root).prepare(dict(request, max_actions=3494))
                with self.assertRaisesRegex(ValueError, 'require native stage certification'):
                    BenchmarkManager(root).prepare(dict(request, mode='both'))
                select.side_effect = ValueError('not a held-out validation episode: 8000')
                with self.assertRaisesRegex(ValueError, 'not a held-out'):
                    BenchmarkManager(root).prepare(dict(request, episode=8000))

    def test_restore_route_freezes_heldout_input_and_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            check_restore_route(Path(folder))

    def _real_frame0_request(self):
        return dict(kind=module.KIND, mode=module.FRAME0_MODE, gpu=0, episode=8180,
                    max_actions=3322, capture_job='20261229-003019-0bbb3b21',
                    notes='Issue 117 frame0 replay contract CPU preview test')

    def test_frame0_real_capture_prepare_and_mcp_request_contract(self):
        from benchmarks.b1k2026.simulation import official_raw

        root = Path('/nvme3/projects/memory_vla')
        capture = root/'outputs/benchmarks/web/20261229-003019-0bbb3b21'
        capture_report = json.loads((capture/'restore.official_state_capture.json').read_text())
        capture_spec = json.loads((capture/'restore-spec.json').read_text())
        behavior = dict(behavior_root=Path(capture_spec['behavior_root']),
                        behavior_python=Path(capture_spec['python']))
        request = self._real_frame0_request()
        native_request = _benchmark_config(request)
        self.assertEqual(native_request['mode'], module.FRAME0_MODE)
        self.assertEqual(native_request['max_actions'], 3322)
        with patch.object(module.B1K2026EvaluationMixin, '_v12_config', return_value=dict(
                **behavior)), \
             patch.object(module.subprocess, 'check_output', return_value=module.B1K2026_BEHAVIOR_REVISION), \
             patch('workbench.jobs.benchmarks.local_gpus', return_value=[dict(index=0, free_mb=48000)]), \
             patch('benchmarks.b1k2026.simulation.single_arm_pilot.gpu_available',
                   return_value=(dict(index=0, free_mb=48000), 'GPU-CPU-FIXTURE')), \
             patch.object(official_raw, 'source', return_value=capture_report['official_source']):
            plan = BenchmarkManager(root).prepare(native_request)
        self.assertTrue(plan['ready'])
        spec = plan['stages'][0]['spec']
        self.assertEqual(spec['modes'], [module.FRAME0_MODE])
        self.assertEqual(spec['max_actions'], 3322)
        self.assertEqual(spec['frame0_capture']['job_id'], request['capture_job'])
        self.assertEqual(spec['frame0_capture']['candidate']['sha256'],
                         '0b877e7c3bbe162a9c55fe39eef113fa4e2122d1d243975637c3baa428f63e19')
        gpu_gate_source = 'benchmarks/b1k2026/simulation/single_arm_pilot.py'
        self.assertEqual(spec['source_sha256'][gpu_gate_source], module.digest(root/gpu_gate_source))
        self.assertEqual(spec['frame0_capture']['matched_group'], spec['requests']['requests'][0]['raw_group'])
        self.assertIn('restore_probe', plan['commands'][0])
        self.assertIn(module.FRAME0_MODE, plan['config']['mode'])
        control = JobControl(None)
        with patch.object(control, '_post', new=AsyncMock(return_value=plan)) as post:
            preview = asyncio.run(control.preview('benchmark', request))
        self.assertEqual(preview['status'], 'preview')
        self.assertEqual(preview['request'], native_request)
        self.assertEqual(post.await_args.args[:2], ('benchmark', 'preview'))
        binding = spec['frame0_contract_sha256']
        with patch.object(module.B1K2026EvaluationMixin, '_v12_config', return_value=dict(
                **behavior)), \
             patch.object(module.subprocess, 'check_output', return_value=module.B1K2026_BEHAVIOR_REVISION), \
             patch('workbench.jobs.benchmarks.local_gpus', return_value=[dict(index=0, free_mb=48000)]), \
             patch('benchmarks.b1k2026.simulation.single_arm_pilot.gpu_available',
                   return_value=(dict(index=0, free_mb=48000), 'GPU-CPU-FIXTURE')), \
             patch.object(official_raw, 'source', return_value=capture_report['official_source']):
            repeated = BenchmarkManager(root).prepare(dict(native_request,
                expected_frame0_contract_sha256=binding))
            with self.assertRaisesRegex(ValueError, 'contract changed after preview'):
                BenchmarkManager(root).prepare(dict(native_request,
                    expected_frame0_contract_sha256='f'*64))
        self.assertEqual(repeated['stages'][0]['spec']['frame0_contract_sha256'], binding)

    def test_frame0_preview_binds_complete_spec_and_rejects_empty_spec(self):
        request = self._real_frame0_request()
        spec = dict(modes=[module.FRAME0_MODE], max_actions=3322, seed=42, gpu=0,
                    behavior_revision=module.B1K2026_BEHAVIOR_REVISION, registry_sha256='e'*64,
                    requests={'requests':[dict(source_episode_id=8180, start_action_index=0,
                        source_action_length=3322, raw_sha256='a'*64)]},
                    official_source={'same_as_audited_raw':True}, source_sha256={'source.py':'b'*64},
                    frame0_capture={'job_id':'20261229-003019-0bbb3b21','report_sha256':'c'*64,
                        'parent_report_sha256':'f'*64,
                        'candidate':{'sha256':'d'*64}})
        spec['frame0_contract_sha256'] = module._frame0_contract_sha256(spec)
        receipt = {'config':request, 'stages':[{'name':'frame0','spec':spec}]}
        first = _preview_digest('benchmark', request, receipt)
        changed = json.loads(json.dumps(spec))
        changed['frame0_capture']['report_sha256'] = 'e'*64
        changed.pop('frame0_contract_sha256')
        changed['frame0_contract_sha256'] = module._frame0_contract_sha256(changed)
        second = _preview_digest('benchmark', request,
            {'config':request, 'stages':[{'name':'frame0','spec':changed}]})
        self.assertNotEqual(first, second)
        with self.assertRaisesRegex(Exception, 'frozen capture/source contract'):
            _preview_digest('benchmark', request,
                {'config':request, 'stages':[{'name':'frame0','spec':{}}]})

    def test_frame0_job_control_start_propagates_preview_binding(self):
        request = self._real_frame0_request()
        binding = 'a'*64
        control = JobControl(None)
        native = {'stages':[{'spec':{'frame0_contract_sha256':binding}}]}
        with patch.object(control, 'preview', new=AsyncMock(return_value={
                'preview_sha256':binding, 'native_preview':native})), \
             patch.object(control, '_post', new=AsyncMock(return_value={
                 'id':'20261229-021000-1234abcd','kind':'b1k2026_stage_restore'})) as post:
            result = asyncio.run(control.start('benchmark', request, binding))
        self.assertEqual(result['status'], 'submitted')
        self.assertEqual(post.await_args.args[2]['expected_frame0_contract_sha256'], binding)

    def _copy_real_capture(self, destination):
        root = Path('/nvme3/projects/memory_vla')
        source = root/'outputs/benchmarks/web/20261229-003019-0bbb3b21'
        destination.mkdir()
        for name in ('state.json', 'plan.json', 'restore-spec.json', 'restore.json',
                     'restore.official_state_capture.json'):
            shutil.copy2(source/name, destination/name)
        report = json.loads((destination/'restore.official_state_capture.json').read_text())
        for candidate in report['snapshots'].values():
            shutil.copy2(source/candidate['path'], destination/candidate['path'])
        return report

    def test_frame0_capture_accepts_current_source_hashes_and_rejects_tampering(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)/'20261229-003019-0bbb3b21'
            report = self._copy_real_capture(directory)
            frozen = json.loads((directory/'restore-spec.json').read_text())
            for name in (module.FRAME0_CAPTURE_SOURCE_SHA256):
                report['source_sha256'][name] = module.digest(root/name)
                frozen['source_sha256'][name] = report['source_sha256'][name]
            (directory/'restore.official_state_capture.json').write_text(json.dumps(report))
            (directory/'restore-spec.json').write_text(json.dumps(frozen))
            plan = json.loads((directory/'plan.json').read_text())
            plan['stages'][0]['spec'] = frozen
            (directory/'plan.json').write_text(json.dumps(plan))
            evidence = module.frame0_capture_evidence(root, directory, frozen)
            self.assertEqual(evidence['job_id'], directory.name)

            bad = dict(report)
            bad['source_sha256'] = dict(report['source_sha256'])
            bad['source_sha256']['benchmarks/b1k2026/simulation/stage_scene.py'] = 'f'*64
            (directory/'restore.official_state_capture.json').write_text(json.dumps(bad))
            frozen['source_sha256'] = dict(bad['source_sha256'])
            (directory/'restore-spec.json').write_text(json.dumps(frozen))
            plan['stages'][0]['spec'] = frozen
            (directory/'plan.json').write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, 'compatibility source changed'):
                module.frame0_capture_evidence(root, directory, frozen)

            (directory/'restore.official_state_capture.json').write_text(json.dumps(report))
            frozen['source_sha256'] = report['source_sha256']
            (directory/'restore-spec.json').write_text(json.dumps(frozen))
            plan['stages'][0]['spec'] = frozen
            (directory/'plan.json').write_text(json.dumps(plan))
            candidate_path = directory/report['snapshots']['skill_0']['path']
            candidate_path.write_bytes(candidate_path.read_bytes()+b'tamper')
            with self.assertRaisesRegex(ValueError, 'official candidate identity changed'):
                module.frame0_capture_evidence(root, directory, frozen)

    def test_frame0_budget_and_termination_contract(self):
        request = self._real_frame0_request()
        with patch('workbench.jobs.benchmarks.local_gpus', return_value=[dict(index=0, free_mb=48000)]), \
             patch('benchmarks.b1k2026.simulation.single_arm_pilot.gpu_available',
                   return_value=(dict(index=0, free_mb=48000), 'GPU-CPU-FIXTURE')):
            with self.assertRaisesRegex(ValueError, 'exact full raw action budget'):
                module.prepare(BenchmarkManager(Path('/nvme3/projects/memory_vla')),
                               dict(request, max_actions=3321))
        success = restore_probe._frame0_replay_status(3322, 3276, True, False, True, 3275)
        self.assertTrue(success['passed'])
        self.assertTrue(success['replay_complete'])
        self.assertFalse(success['raw_demo_exhausted'])
        self.assertEqual(success['termination_action_index'], 3275)
        failure = restore_probe._frame0_replay_status(3322, 3276, True, False, False, 3275)
        truncated = restore_probe._frame0_replay_status(3322, 100, True, True, True, 99)
        self.assertFalse(failure['passed'])
        self.assertFalse(truncated['passed'])
        self.assertFalse(truncated['replay_complete'])

    def test_frame0_default_wrapper_and_physical_api_contract_is_explicit(self):
        root = Path(__file__).resolve().parents[1]
        scene = (root/'benchmarks/b1k2026/simulation/stage_scene.py').read_text()
        probe = (root/'benchmarks/b1k2026/simulation/restore_probe.py').read_text()
        self.assertIn('return DefaultWrapper(env),robot,identity,actions,roles', scene)
        self.assertIn('_, _, terminated, truncated, _ = env.step(action)', probe)
        self.assertIn("bool(env.task.success[0])", probe)
        self.assertIn("physical_equivalence_verified=False", probe)

    def test_frame0_capture_group_mismatch_is_fail_closed(self):
        restore_probe._validate_frame0_capture_group({'matched_group':'demo_0'}, {'raw_group':'demo_0'})
        with self.assertRaisesRegex(ValueError, 'capture group differs from audited raw group'):
            restore_probe._validate_frame0_capture_group(
                {'matched_group':'demo_1'}, {'raw_group':'demo_0'})

    def test_frame0_worker_dispatch_and_parent_receipt_are_cpu_only(self):
        from benchmarks.b1k2026.simulation import heldout_exact

        root = Path(__file__).resolve().parents[1]
        source_sha = {name: module.digest(root/name) for name in module.SOURCES}
        row = dict(source_episode_id=8180, raw_path='/nvme3/datasets/b1k2025_raw_task40_v2_audit/task-0040/episode_00402800.hdf5',
                   raw_sha256='a9ad4856b0756c1c81b09923657ef49d73617bc8aa9c01ec3413242aca9e5812')
        spec = dict(protocol='task040-raw-restore-preflight-v1', registry_sha256='r'*64,
                    source_sha256=source_sha, behavior_revision=module.B1K2026_BEHAVIOR_REVISION,
                    behavior_root='/registered/behavior', python='/registered/python', gpu=0,
                    max_actions=3322, modes=[module.FRAME0_MODE], local_exact_boundaries=True,
                    official_source={'fixture': 'exact-source'}, requests={'requests': [row]})
        with tempfile.TemporaryDirectory() as folder:
            spec_path = Path(folder)/'spec.json'
            output = Path(folder)/'restore.json'
            spec_path.write_text(json.dumps(spec))
            with patch.object(sys, 'argv', ['restore_probe', '--spec', str(spec_path),
                                             '--output', str(output), '--worker',
                                             '--native-mode', module.FRAME0_MODE]), \
                 patch('benchmarks.b1k2026.data.manifest.digest',
                       side_effect=lambda path: row['raw_sha256'] if str(path) == row['raw_path']
                       else module.digest(path)), \
                 patch.object(heldout_exact, 'local_source', return_value=spec['official_source']), \
                 patch.object(restore_probe, 'worker', return_value=0) as worker:
                self.assertEqual(restore_probe.main(), 0)
                self.assertEqual(worker.call_args.args[2], module.FRAME0_MODE)

            for code, child, expected in (
                (0, dict(passed=True, replayed_actions=3276, native_full_task_success=True,
                         replay_complete=True, raw_demo_exhausted=False, native_terminated=True,
                         native_truncated=False, termination_action_index=3275,
                         frame0_equivalence_verified=True, physical_equivalence_verified=False), 0),
                (1, dict(passed=False, replayed_actions=100, native_full_task_success=False,
                         replay_complete=False, raw_demo_exhausted=False, native_terminated=False,
                         native_truncated=True, termination_action_index=99,
                         frame0_equivalence_verified=True, physical_equivalence_verified=False), 1),
            ):
                output.unlink(missing_ok=True)
                child_path = output.with_name('restore.native_frame0_full_replay.json')

                class FakeProcess:
                    def __init__(self, command, **kwargs):
                        child_path.write_text(json.dumps(child))

                    def wait(self, timeout=None):
                        return code

                with patch.object(sys, 'argv', ['restore_probe', '--spec', str(spec_path),
                                                 '--output', str(output)]), \
                     patch('benchmarks.b1k2026.data.manifest.digest',
                           side_effect=lambda path: row['raw_sha256'] if str(path) == row['raw_path']
                           else module.digest(path)), \
                     patch.object(heldout_exact, 'local_source', return_value=spec['official_source']), \
                     patch('benchmarks.b1k2026.simulation.environment.evaluator_environment', return_value={}), \
                     patch('benchmarks.b1k2026.simulation.environment.prepare_isolated_isaac_apps'), \
                     patch.object(restore_probe.signal, 'signal'), \
                     patch.object(restore_probe.subprocess, 'Popen', FakeProcess):
                    self.assertEqual(restore_probe.main(), expected)
                receipt = json.loads(output.read_text())
                self.assertEqual(receipt['execution_verified'], expected == 0)
                self.assertFalse(receipt['physical_equivalence_verified'])
                self.assertEqual(receipt['attempts'][0]['replayed_actions'], child['replayed_actions'])
                self.assertEqual(receipt['attempts'][0]['native_full_task_success'],
                                 child['native_full_task_success'])

    def test_rejects_unbounded_or_training_data(self):
        cases = [dict(episode=8000), dict(max_actions=0), dict(max_actions=3323),
                 dict(max_actions=True), dict(gpu=True), dict(command='arbitrary')]
        with tempfile.TemporaryDirectory() as folder:
            for changes in cases:
                with self.subTest(changes=changes):
                    request = dict(kind=module.KIND, episode=8180, gpu=0,
                                   max_actions=1, notes='check')
                    request.update(changes)
                    with self.assertRaises(ValueError):
                        BenchmarkManager(folder).prepare(request)
