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


def _prefix_fixture_row(tick, x=0.):
    return dict(tick=tick,nominal_control_time_s=tick/30.,
        robot_pose=dict(position=[x,0.,0.],quaternion=[0.,0.,0.,1.]),
        joint_positions=[0.]*28,joint_velocities=[0.]*28,eef_poses={})


def test_registered_prefix_fresh_capture_prepare_preview_and_source_binding(tmp_path):
    """Actual registered manager prepare and JobControl preview on an isolated CPU fixture."""
    from benchmarks.b1k2026.simulation import official_raw
    from benchmarks.b1k2026.simulation.restore_probe import PREFIX_SCHEMA
    from workbench.artifacts.r1pro_control_pose import NAMES
    import pytest
    source_root=Path(__file__).resolve().parents[1]
    for file in set(module.SOURCES)|set(module.PREFIX_SOURCES):
        dest=tmp_path/file;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source_root/file,dest)
    registry=tmp_path/"outputs/b1k2026_stage_registry/task040.json"
    registry.parent.mkdir(parents=True);registry.write_text("{}")
    raw_path=tmp_path/"raw.hdf5";raw_path.write_bytes(b"synthetic raw identity only")
    raw=dict(source_episode_id=8180,raw_group="demo_0",raw_path=str(raw_path),
             raw_sha256=module.digest(raw_path),start_action_index=0,end_action_index_exclusive=780,
             occurrence_id="skill_0",source_action_length=3322)
    requests=dict(registry_sha256="a"*64,requests=[raw])
    behavior_root=tmp_path/"behavior";upstream=behavior_root/"OmniGibson/scripts/learning/replay_obs.py"
    upstream.parent.mkdir(parents=True);upstream.write_text("# synthetic upstream identity")
    registered=dict(behavior_root=behavior_root,behavior_python=Path(sys.executable))
    official=dict(same_as_audited_raw=True,path=str(raw_path))
    capture_job="20261229-210000-1234abcd"
    cap_request=dict(kind=module.KIND,mode=module.CAPTURE,gpu=0,episode=8180,max_actions=2,
        frame0_prefix_reference=True,notes="engineering-only dense prefix reference")
    replay=dict(kind=module.KIND,mode=module.FRAME0_PREFIX_MODE,gpu=0,episode=8180,max_actions=2,
                capture_job=capture_job,notes="no model; exact prefix restore/replay")
    manager=BenchmarkManager(tmp_path)
    with patch.object(module,"requests",return_value=requests), \
         patch.object(module.B1K2026EvaluationMixin,"_v12_config",return_value=registered), \
         patch.object(module.subprocess,"check_output",return_value=module.B1K2026_BEHAVIOR_REVISION), \
         patch("workbench.jobs.benchmarks.local_gpus",return_value=[dict(index=0,free_mb=48000)]), \
         patch("benchmarks.b1k2026.simulation.single_arm_pilot.gpu_available",
               return_value=(dict(index=0,free_mb=48000),"GPU-CPU-FIXTURE")), \
         patch.object(official_raw,"source",return_value=official):
        cap=manager.prepare(_benchmark_config(cap_request))
        frozen=cap["stages"][0]["spec"];assert frozen["frame0_prefix_reference"] is True
        assert _preview_digest("benchmark",cap_request,cap)
        directory=manager.runs/capture_job;directory.mkdir(parents=True)
        snap=directory/"candidate-skill_0.scene.json";snap.write_text("{}")
        (directory/"state.json").write_text(json.dumps(dict(status="complete")))
        (directory/"plan.json").write_text(json.dumps(dict(id=capture_job,config=cap["config"],stages=cap["stages"])))
        (directory/"restore-spec.json").write_text(json.dumps(frozen))
        parent=dict(passed=True,official_probe_mode=module.CAPTURE,native_returncodes={module.CAPTURE:0},
            attempts=[dict(mode=module.CAPTURE,outcome="probe_passed",child_report="restore.official_state_capture.json")])
        (directory/"restore.json").write_text(json.dumps(parent))
        reference=dict(schema=PREFIX_SCHEMA,joint_names=list(NAMES),control_hz=30,max_actions=2,
            samples=[_prefix_fixture_row(t) for t in range(3)],raw_actions=[[0.]*23]*2,
            full_source_action_sha256="c"*64)
        report=dict(passed=True,mode=module.CAPTURE,include_contacts=True,include_robot_control=True,
            official_source=official,registry_sha256=requests["registry_sha256"],
            source_sha256=frozen["source_sha256"],upstream_script_sha256=module.digest(upstream),
            matched_group="demo_0",frames={"0":{}},snapshots={"skill_0":dict(request=raw,
                 path=snap.name,sha256=module.digest(snap),restore_verified=False)},
            frame0_prefix_reference=reference)
        path=directory/"restore.official_state_capture.json"
        path.write_text(json.dumps(report))
        parent.update(prefix_reference_sha256=module._frame0_contract_sha256(reference),prefix_reference_rows=3,
                      prefix_capture_child_sha256=module.digest(path),full_source_action_sha256="c"*64)
        (directory/'restore.json').write_text(json.dumps(parent))
        candidate=manager.prepare(_benchmark_config(replay))
        spec=candidate["stages"][0]["spec"]
        assert candidate["ready"] and spec["max_actions"]==2 and spec["modes"]==[module.FRAME0_PREFIX_MODE]
        assert spec["frame0_capture"]["prefix_reference_rows"]==3
        assert spec["frame0_capture"]["full_source_action_sha256"]=="c"*64
        control=JobControl(None)
        with patch.object(control,"_post",new=AsyncMock(return_value=candidate)):
            preview=asyncio.run(control.preview("benchmark",replay))
        assert preview["status"]=="preview"
        binding=spec["frame0_contract_sha256"]
        assert manager.prepare(dict(replay,expected_frame0_contract_sha256=binding))["ready"]
        with pytest.raises(ValueError,match="contract changed"):
            manager.prepare(dict(replay,expected_frame0_contract_sha256="f"*64))
        corrupted=dict(reference,samples=reference["samples"][:2])
        path.write_text(json.dumps(dict(report,frame0_prefix_reference=corrupted)))
        with pytest.raises(ValueError,match="dense official prefix reference"):
            manager.prepare(replay)
        path.write_text(json.dumps(report))
        with pytest.raises(ValueError,match="fresh source-matched|exact dense"):
            manager.prepare(dict(replay,max_actions=3))
        # Every declared source must still match; no historical exception for prefix.
        changed=tmp_path/module.PREFIX_SOURCES[0]
        changed.write_bytes(changed.read_bytes()+b"\n# changed")
        with pytest.raises(ValueError,match="compatibility source changed"):
            manager.prepare(replay)
        for bad in (0,781,True):
            with pytest.raises(Exception,match="1..780"):
                _benchmark_config(dict(replay,max_actions=bad))
        with pytest.raises(ValueError,match="exact full raw action budget"):
            manager.prepare(dict(replay,mode=module.FRAME0_MODE))
        with pytest.raises(Exception,match="explicit official capture"):
            _benchmark_config(dict(replay,frame0_prefix_reference=True))


def test_prefix_real_runner_applies_only_bounded_actions_and_reports_first_crossing(tmp_path):
    from unittest.mock import Mock
    from benchmarks.b1k2026.simulation.restore_probe import run_frame0_prefix
    actions=[Mock() for _ in range(10)]
    for i,a in enumerate(actions):
        a.detach.return_value.cpu.return_value.tolist.return_value=[float(i)]*23
    expected=[_prefix_fixture_row(i) for i in range(4)]
    actual=[_prefix_fixture_row(i,x=0.003 if i>=2 else 0.) for i in range(4)]
    env=Mock();env.step.return_value=(None,None,[False],[False],None)
    spec=dict(max_actions=3,frame0_capture=dict(prefix_reference_sha256="a"*64))
    report=dict(frame0_equivalence_verified=True,replayed_actions=0)
    target=tmp_path/"restore.native_frame0_prefix_replay.json"
    with patch.object(restore_probe,"prefix_observation",side_effect=actual), \
         patch.object(restore_probe,"prefix_native_physics",return_value={"status":"observed"}) as physics:
        code=run_frame0_prefix(spec,target,restore_probe.write,report,env,Mock(),Mock(),actions,expected,
                              raw_config={},action_sha256="b"*64)
    result=json.loads(target.read_text())
    assert code==0 and env.step.call_count==3 and physics.call_count==1
    assert result["prefix_complete"] and not result["research_denominator_eligible"]
    assert result["native_full_task_success"] is None and not result["physical_equivalence_verified"]
    assert result["prefix_summary"]["first_threshold_crossing_tick"]["base_xy_m"]==2
    assert result["prefix_rows"][2]["raw_action_index"]==1 and result["prefix_rows"][2]["raw_action"]==[1.]*23
    assert result["prefix_rows"][0]["raw_action"] is None
    assert result["prefix_summary"]["target_tcp_status"].startswith("unavailable")


def test_prefix_verified_artifact_uses_existing_pagination_and_rejects_tamper(tmp_path):
    from types import SimpleNamespace
    from workbench.mcp.operations import Operations
    from workbench.mcp.workbench_client import WorkbenchClient,WorkbenchError
    import pytest
    job_id="20261229-210000-1234abcd"
    root=tmp_path/"outputs/benchmarks/web"/job_id;root.mkdir(parents=True)
    path=root/"restore.native_frame0_prefix_replay.json"
    child=dict(mode=module.FRAME0_PREFIX_MODE,prefix_complete=True,
        prefix_reference_sha256="a"*64,full_source_action_sha256="b"*64,replayed_actions=2,prefix_rows=[dict(tick=i) for i in range(3)],
        prefix_summary={"first_any_crossing_tick":1},prefix_physics_readback={"status":"observed"})
    path.write_text(json.dumps(child))
    parent=dict(diagnostic_mode=module.FRAME0_PREFIX_MODE,prefix_complete=True,
        prefix_reference_sha256="a"*64,full_source_action_sha256="b"*64,prefix_child_sha256=module.digest(path),
        native_returncodes={module.FRAME0_PREFIX_MODE:0})
    job=dict(id=job_id,state="complete",config=dict(mode=module.FRAME0_PREFIX_MODE,max_actions=2),
             output=str(root),reports=[dict(data=parent)])
    jobs=SimpleNamespace(_find=AsyncMock(return_value=job),detail=AsyncMock(return_value={"job":job}))
    with patch("workbench.mcp.operations._git_head",return_value="a"*40):
        operations=Operations(WorkbenchClient("http://127.0.0.1:8765"),jobs,tmp_path)
    def read(**kwargs):
        return asyncio.run(operations.artifact("benchmark",job_id,"frame0_prefix_trace",**kwargs))
    assert read(offset=1,limit=1)["items"]==[dict(tick=1)]
    assert read(field="summary")["value"]["first_any_crossing_tick"]==1
    path.write_text("{}")
    with pytest.raises(WorkbenchError,match="bytes changed"):read()


def test_official_prefix_capture_gathers_dense_before_action_without_image_export(tmp_path):
    from types import ModuleType,SimpleNamespace
    from unittest.mock import Mock
    from benchmarks.b1k2026.simulation import official_replay,official_raw,semantic_trace
    gm=SimpleNamespace()
    og=ModuleType("omnigibson");macros=ModuleType("omnigibson.macros");macros.gm=gm
    og.sim=SimpleNamespace(save=lambda json_paths:Path(json_paths[0]).write_text("{}"))
    row=dict(source_episode_id=8180,raw_path="synthetic",raw_group="demo_0",source_action_length=3322,
             occurrence_id="skill_0",start_action_index=0,end_action_index_exclusive=780,stage_id="nav")
    spec=dict(requests=dict(requests=[row]),official_source=dict(path="synthetic"),
        behavior_root="registered",registry_sha256="a"*64,source_sha256={},max_actions=2,
        frame0_prefix_reference=True,modes=[official_replay.CAPTURE])
    env=Mock();env.robots=[[Mock()]]
    def playback(**kwargs):
        cb=kwargs["post_state_update_callback"]
        env.current_episode_step_count=0
        cb();cb()
        for t in range(3):
            env.current_episode_step_count=t
            cb()
            cb()
    env.playback_episode.side_effect=playback
    scene=dict(load_room_instances=[],upstream_script_sha256="b"*64,full_scene_sha256="c"*64)
    def physical(_env,frame):
        return dict(frame=frame,truth={"open":False})
    output=tmp_path/"restore.official_state_capture.json"
    with patch.dict(sys.modules,{"omnigibson":og,"omnigibson.macros":macros}), \
         patch.object(official_raw,"matching_group",return_value="demo_0"), \
         patch.object(official_replay,"official_scene_spec",return_value=scene), \
         patch.object(official_replay,"create_official_playback",return_value=env) as create, \
         patch.object(official_replay,"capture_rgb") as rgb, \
         patch.object(official_replay,"scene_bindings",return_value={}), \
         patch.object(official_replay,"pose_inventory",return_value={}), \
         patch.object(semantic_trace,"physical_observation",side_effect=physical), \
         patch.object(restore_probe,"prefix_source_actions",return_value=("c"*64,[[0.]*23]*2)), \
         patch.object(restore_probe,"prefix_observation",side_effect=lambda _,t:_prefix_fixture_row(t)):
        code=restore_probe.run_frame0_prefix_capture(spec,output,restore_probe.write)
    actual=json.loads(output.read_text())
    assert code==0 and actual["passed"] and actual["observation_profile"]=="proprio_only_no_image_export"
    assert create.call_args.kwargs["rgb"] is False and create.call_args.kwargs["dynamic"] is True
    assert create.call_args.kwargs["render_iterations"]==0 and rgb.call_count==0
    assert [r["tick"] for r in actual["frame0_prefix_reference"]["samples"]]==[0,1,2]
    assert actual["frame0_prefix_reference"]["raw_actions"]==[[0.]*23]*2
    assert actual["frame0_prefix_reference"]["full_source_action_sha256"]=="c"*64
    assert list(actual["snapshots"])==["skill_0"] and list(actual["frames"])==["0"]
    assert actual["include_contacts"] and actual["include_robot_control"]
    from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS
    from benchmarks.b1k2026.simulation.official_stage_certify import goal_for
    from benchmarks.b1k2026.evaluation.stage_bundle import DIRECT_SETTINGS
    import pytest
    with pytest.raises(KeyError):
        goal_for(dict(row,stage_id=STAGE_IDS[0]),actual["frames"],DIRECT_SETTINGS)
    assert restore_probe.restore_adapter(official_replay.CAPTURE,spec)[0] is restore_probe.run_frame0_prefix_capture
    assert restore_probe.restore_adapter(official_replay.CAPTURE,{})[0] is official_replay.run_replay


def test_prefix_parent_main_receipt_is_diagnostic_not_formal_success(tmp_path):
    from unittest.mock import Mock
    from benchmarks.b1k2026.simulation import official_raw
    mode=module.FRAME0_PREFIX_MODE
    row=dict(source_episode_id=8180,raw_path="/audited/raw.hdf5",raw_sha256="a"*64)
    spec=dict(protocol="task040-raw-restore-preflight-v1",registry_sha256="a"*64,
        source_sha256={},behavior_revision="registered",gpu=0,behavior_root=str(tmp_path),
        python=sys.executable,max_actions=2,modes=[mode],requests=dict(requests=[row]),
        frame0_capture=dict(prefix_reference_sha256="b"*64),official_source={})
    from workbench.artifacts.r1pro_control_pose import NAMES
    refs=[_prefix_fixture_row(i) for i in range(3)]
    reference=dict(schema=restore_probe.PREFIX_SCHEMA,joint_names=list(NAMES),
        control_hz=30,max_actions=2,samples=refs,raw_actions=[[0.]*23]*2,full_source_action_sha256="c"*64)
    ref_sha=module._frame0_contract_sha256(reference)
    spec["frame0_capture"].update(prefix_reference_sha256=ref_sha,full_source_action_sha256="c"*64)
    config=tmp_path/"spec.json";config.write_text(json.dumps(spec))
    output=tmp_path/"restore.json";target=tmp_path/f"restore.{mode}.json"
    rows=[]
    for i,ref in enumerate(refs):
        actual=_prefix_fixture_row(i,x=.003 if i==2 else 0.)
        rows.append(dict(tick=i,raw_action_index=i-1 if i else None,raw_action=[0.]*23 if i else None,
            expert=ref,native=actual,deviation=restore_probe.prefix_deviation(ref,actual),
            native_terminated=False,native_truncated=False))
    child=dict(mode=mode,passed=True,prefix_complete=True,replayed_actions=2,
        official_task_score=False,research_denominator_eligible=False,
        frame0_equivalence_verified=True,source_sha256={},prefix_reference_sha256=ref_sha,
        full_source_action_sha256="c"*64,prefix_rows=rows,prefix_summary=restore_probe.prefix_summary(rows,2),
        prefix_physics_readback={"status":"observed"})
    def run(payload, *, timeout=False):
        target.write_text(json.dumps(payload))
        native=Mock();native.wait.return_value=0
        if timeout:native.wait.side_effect=subprocess.TimeoutExpired("native",1800)
        with patch.object(sys,"argv",["restore_probe","--spec",str(config),"--output",str(output)]), \
         patch("benchmarks.b1k2026.data.manifest.digest",side_effect=lambda path:
                   row["raw_sha256"] if str(path)==row["raw_path"] else module.digest(path)), \
         patch.object(official_raw,"verify_source"), \
         patch("benchmarks.b1k2026.simulation.environment.evaluator_environment",return_value={}), \
         patch("benchmarks.b1k2026.simulation.environment.prepare_isolated_isaac_apps"), \
         patch.object(restore_probe.signal,"signal"), \
         patch("benchmarks.b1k2026.simulation.environment.stop_native_child",return_value=0), \
         patch.object(restore_probe.subprocess,"Popen",return_value=native) as proc:
            code=restore_probe.main()
        assert mode in proc.call_args.args[0]
        return code,json.loads(output.read_text())
    code,receipt=run(child)
    assert code==0 and receipt["passed"] and receipt["prefix_complete"]
    assert receipt["prefix_child_sha256"]==module.digest(target)
    assert not receipt["execution_verified"] and not receipt["physical_equivalence_verified"]
    assert not receipt["official_task_score"] and not receipt["research_denominator_eligible"]
    assert receipt["prefix_summary"]["first_any_crossing_tick"]==2 and "prefix_rows" not in receipt
    code,receipt=run(dict(child,prefix_reference_sha256="c"*64))
    assert code==1 and not receipt["prefix_complete"] and receipt["prefix_child_sha256"] is None
    wrong=json.loads(json.dumps(child));wrong["prefix_rows"][1]["expert"]["joint_positions"][0]=1.
    code,receipt=run(wrong)
    assert code==1 and receipt["prefix_summary"] is None and receipt["attempts"][0]["outcome"]=="failed"
    wrong=json.loads(json.dumps(child));wrong["prefix_rows"][1]["raw_action"][0]=0.123
    code,receipt=run(wrong)
    assert code==1 and not receipt["prefix_complete"] and receipt["prefix_child_sha256"] is None
    code,receipt=run(dict(child,full_source_action_sha256="d"*64))
    assert code==1 and not receipt["prefix_complete"]
    code,receipt=run(child,timeout=True)
    assert code==1 and not receipt["prefix_complete"] and mode in receipt["timeouts"]
    for bad in (dict(child,mode=restore_probe.FRAME0_FULL),dict(child,official_task_score=True)):
        code,receipt=run(bad)
        assert code==1 and not receipt["prefix_complete"]


def test_shared_frame0_restore_runner_reaches_full_and_prefix_native_step(tmp_path):
    """Exercise the actual common restore function, not just its prefix helper."""
    import contextlib
    import pytest
    from types import ModuleType,SimpleNamespace
    from unittest.mock import Mock
    from benchmarks.b1k2026.simulation import (official_replay,official_stage_store,
        semantic_trace,stage_scene,stage_states)
    from workbench.artifacts.r1pro_control_pose import NAMES

    capture=tmp_path/"capture";capture.mkdir()
    snapshot=capture/"candidate-skill_0.scene.json";snapshot.write_text("{}")
    parent=capture/"restore.json";parent.write_text("{}")
    source=capture/"restore.official_state_capture.json"
    rows=[_prefix_fixture_row(t) for t in range(3)]
    reference=dict(schema=restore_probe.PREFIX_SCHEMA,joint_names=list(NAMES),
        control_hz=30,max_actions=2,samples=rows,raw_actions=[[0.]*23]*2,full_source_action_sha256="c"*64)
    source.write_text(json.dumps(dict(frame0_prefix_reference=reference)))
    row=dict(source_episode_id=8180,raw_group="demo_0",raw_path="/audited/raw.hdf5",
        raw_sha256="a"*64,start_action_index=0,end_action_index_exclusive=780,source_action_length=3322)
    truth=dict(open=False,toggled_on=False,held=False,grasp_unknown=False)
    packet=dict(matched_group="demo_0",job_id="20261229-210000-1234abcd",
        report_sha256=module.digest(source),parent_report_sha256=module.digest(parent),
        prefix_reference_sha256=module._frame0_contract_sha256(reference),prefix_reference_rows=3,
        full_source_action_sha256="c"*64,candidate=dict(path=str(snapshot),sha256=module.digest(snapshot),request=row,
            bindings={},pose_inventory={},truth=truth))
    raw_config=dict(robots=[dict(controller_config={},grasping_mode="assisted",action_normalize=False)],
                    env=dict(action_frequency=30,rendering_frequency=30))
    class FakeDataset(dict):
        pass
    data=FakeDataset(demo_0=dict(action=SimpleNamespace(shape=(3322,23))))
    data.attrs={"config":json.dumps(raw_config)}
    h5py=ModuleType("h5py")
    h5py.File=lambda *a,**k:contextlib.nullcontext({"data":data})
    og=ModuleType("omnigibson")
    og.sim=Mock();og.sim.save.return_value=["{}"]
    robot=Mock();env=Mock()
    env.robots=[[robot]];env.scene.active_systems={};env.scene.objects=[];env.task.success=[True]
    action=Mock();action.detach.return_value.cpu.return_value.tolist.return_value=[0.]*23
    class Actions(list):
        shape=(3322,23)
    actions=Actions([action]*3322)
    identity={"fixture":"actual common runner"}
    store=Mock();store.probe_restore.return_value=dict(roundtrip={"passed":True},stability={"passed":True})
    common=dict(requests=dict(requests=[row]),frame0_capture=packet,behavior_root="/registered",
        registry_sha256="b"*64,behavior_revision="pinned",seed=42,simulation_gpu_uuid="GPU-CPU",
        source_sha256={})
    with patch.dict(sys.modules,{"h5py":h5py,"omnigibson":og}), \
         patch.object(stage_scene,"load_raw_scene",return_value=(env,robot,identity,actions,{})) as load, \
         patch.object(official_stage_store,"OfficialSceneStore",return_value=store), \
         patch.object(official_stage_store,"state_fields",return_value={}), \
         patch.object(stage_states,"action_digest",return_value="c"*64), \
         patch.object(stage_states,"compare_state",return_value={"passed":True}), \
         patch.object(official_replay,"restore_bindings"), \
         patch.object(official_replay,"pose_inventory",return_value={}), \
         patch.object(official_replay,"pose_errors",return_value={"position":0.,"joint":0.}), \
         patch.object(semantic_trace,"physical_observation",side_effect=lambda _,t:dict(frame=t,truth=truth)), \
         patch.object(restore_probe,"prefix_observation",side_effect=lambda _,t:rows[t]), \
         patch.object(restore_probe,"prefix_native_physics",return_value={"status":"observed"}):
        # This must reach the former unchanged full-loop success/termination.
        env.step.return_value=(None,None,[True],[False],None)
        full=tmp_path/"restore.native_frame0_full_replay.json"
        assert restore_probe.run_native_frame0_replay(dict(common,modes=[restore_probe.FRAME0_FULL],
            max_actions=3322),full,restore_probe.write)==0
        result=json.loads(full.read_text())
        assert env.step.call_count==1 and result["native_full_task_success"] is True
        assert result["replayed_actions"]==1 and result["replay_complete"] is True
        # Exact same shared restore, but prefix never executes unapproved action 3.
        env.step.reset_mock();env.step.return_value=(None,None,[False],[False],None)
        output=tmp_path/"restore.native_frame0_prefix_replay.json"
        spec=dict(common,modes=[restore_probe.FRAME0_PREFIX],max_actions=2)
        assert restore_probe.run_native_frame0_replay(spec,output,restore_probe.write)==0
        result=json.loads(output.read_text())
        assert env.step.call_count==2 and result["prefix_complete"] is True
        assert restore_probe.verified_prefix_rows(result,spec)
        assert result["native_full_task_success"] is None and not result["research_denominator_eligible"]
        # Even a correctly hashed capture file cannot be used with a wrong
        # reference digest. Reject before calling the native scene loader.
        load.reset_mock()
        broken=dict(spec,frame0_capture=dict(packet,prefix_reference_sha256="f"*64))
        with pytest.raises(ValueError,match="prefix reference identity"):
            restore_probe.run_native_frame0_replay(broken,output,restore_probe.write)
        load.assert_not_called()
        env.step.reset_mock()
        action.detach.return_value.cpu.return_value.tolist.return_value=[0.123]+[0.]*22
        with pytest.raises(ValueError,match="actual raw HDF5 actions"):
            restore_probe.run_native_frame0_replay(spec,output,restore_probe.write)
        env.step.assert_not_called()


def test_prefix_source_actions_reads_exact_frozen_hdf5_tensor(tmp_path):
    """Native HDF5/Torch I/O fixtures; real action_digest canonical bytes."""
    import contextlib,hashlib
    import numpy as np
    import pytest
    from types import ModuleType
    from unittest.mock import Mock
    raw=tmp_path/"raw.hdf5";raw.write_bytes(b"synthetic audited raw bytes")
    original=np.arange(3322*23,dtype=np.float32).reshape(3322,23)/100.
    class Tensor:
        def __init__(self,array):
            self.array=np.asarray(array,dtype=np.float32)
            self.shape=self.array.shape
            self.dtype="torch.float32"
        def detach(self):return self
        def cpu(self):return self
        def contiguous(self):return self
        def numpy(self):return self.array
        def tolist(self):return self.array.tolist()
        def __getitem__(self,key):return Tensor(self.array[key])
    torch=ModuleType("torch")
    torch.as_tensor=lambda v: v if isinstance(v,Tensor) else Tensor(v)
    torch.isfinite=lambda v:np.isfinite(v.array)
    h5py=ModuleType("h5py")
    h5py.File=Mock(side_effect=lambda *a,**k:contextlib.nullcontext({"data":{"demo_0":{"action":original}}}))
    row=dict(raw_path=str(raw),raw_sha256=module.digest(raw),raw_group="demo_0",source_action_length=3322)
    expected=hashlib.sha256(str(("torch.float32",(3322,23))).encode())
    expected.update(original.tobytes())
    with patch.dict(sys.modules,{"torch":torch,"h5py":h5py}):
        sha,commands=restore_probe.prefix_source_actions(row,3)
        assert sha==expected.hexdigest() and commands==original[:3].tolist()
        h5py.File.assert_called_once_with(str(raw),"r")
        raw.write_bytes(b"changed file")
        h5py.File.reset_mock()
        with pytest.raises(ValueError,match="HDF5 changed"):
            restore_probe.prefix_source_actions(row,3)
        h5py.File.assert_not_called()


def test_official_prefix_reference_parent_receipt_excludes_formal_denominator(tmp_path):
    from unittest.mock import Mock
    from benchmarks.b1k2026.simulation import official_raw
    from workbench.artifacts.r1pro_control_pose import NAMES
    row=dict(source_episode_id=8180,raw_path="/audited/raw.hdf5",raw_sha256="a"*64,raw_group="demo_0")
    spec=dict(protocol="task040-raw-restore-preflight-v1",registry_sha256="a"*64,
        source_sha256={},behavior_revision="registered",gpu=0,behavior_root=str(tmp_path),
        python=sys.executable,max_actions=2,modes=[module.CAPTURE],requests=dict(requests=[row]),
        frame0_prefix_reference=True,official_source={"exact":True})
    config=tmp_path/"spec.json";config.write_text(json.dumps(spec))
    output=tmp_path/"restore.json";target=tmp_path/"restore.official_state_capture.json"
    reference=dict(schema=restore_probe.PREFIX_SCHEMA,joint_names=list(NAMES),control_hz=30,max_actions=2,
        samples=[_prefix_fixture_row(t) for t in range(3)],raw_actions=[[0.]*23]*2,
        full_source_action_sha256="c"*64)
    child=dict(passed=True,source_sha256={},mode=module.CAPTURE,matched_group="demo_0",
        official_task_score=False,research_denominator_eligible=False,
        official_source=spec["official_source"],frame0_prefix_reference=reference)
    target.write_text(json.dumps(child))
    with patch.object(sys,"argv",["restore_probe","--spec",str(config),"--output",str(output)]), \
         patch("benchmarks.b1k2026.data.manifest.digest",side_effect=lambda path:
               row["raw_sha256"] if str(path)==row["raw_path"] else module.digest(path)), \
         patch.object(official_raw,"verify_source"), \
         patch("benchmarks.b1k2026.simulation.environment.evaluator_environment",return_value={}), \
         patch("benchmarks.b1k2026.simulation.environment.prepare_isolated_isaac_apps"), \
         patch.object(restore_probe.signal,"signal"), \
         patch.object(restore_probe.subprocess,"Popen",return_value=Mock(**{"wait.return_value":0})):
        assert restore_probe.main()==0
    receipt=json.loads(output.read_text())
    assert receipt["passed"] and receipt["prefix_capture_child_sha256"]==module.digest(target)
    assert receipt["full_source_action_sha256"]=="c"*64
    assert not receipt["official_task_score"] and not receipt["research_denominator_eligible"]
