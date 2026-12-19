import contextlib
import inspect
import io
from pathlib import Path
import runpy
import subprocess
import sys
import json
import unittest
from unittest.mock import Mock, patch

from benchmarks.b1k2026.simulation import expert_se3_candidate as c


def existing_qualifications():
    return dict(same_registered_sources=True, old_tcp_sha256=c.REFERENCE_SHA,new_tcp_sha256=c.REFERENCE_SHA,
        byte_equal_to_old_430_tcp=True, original_contact_and_hold_gate=True, terminal_15_tick_hold=True,
        first_right_finger_door_link_closed_command_tick=197,first_goal_angle_tick=394), \
        {'se3_fixed_eef_axes':{'both_hands_pass':True}}


def result_fixture():
    base=dict(peak21=.30,p95_21=.18,peak18=.17,p95_18=.16)
    low=dict(peak21=.259,p95_21=.17,peak18=.16,p95_18=.15)
    finite=dict(peak_position_m=.005,peak_position_state=422,
                peak_orientation_rad=.004,peak_orientation_state=14)
    return dict(state='kinematic_candidate_only',candidate_sha256='1'*64,max_lateral_m=.025,
        baseline_fd=dict.fromkeys(('pull','outside','full'),dict(base)),
        baseline_native=dict.fromkeys(('pull','outside','full'),dict(base)),
        candidate_fd={k:dict(low) for k in ('pull','outside','full')},
        inputs=dict(samples=430,actions=429,scoring_action_window=[197,395],fixed_state_endpoints=[167,425]),
        required=dict(max_rated_21=c.ABSOLUTE_CAP),
        candidate_pose={'left':dict(finite),'right':dict(finite)})


class CombinedContract(unittest.TestCase):
    def test_native_dependency_script_success_path_uses_only_pinned_numpy(self):
        script=Path(__file__).resolve().parent/'engineering'/'task40_expert_se3_candidate_dependencies.py'
        body=script.read_text()
        self.assertNotIn('scipy',body)
        original=list(sys.path)
        try:
            entry=runpy.run_path(str(script))['main']
        finally:
            sys.path[:]=original
        out=io.StringIO()
        with patch('sys.executable','/nvme3/envs/b1k2026-sim/bin/python'),contextlib.redirect_stdout(out):
            self.assertEqual(entry(),0)
        result=json.loads(out.getvalue())
        self.assertTrue(result['native_runtime_exact'])
        self.assertTrue(result['bounded_spline_projection_and_rotation'])
        self.assertFalse(result['gpu_used'])


    def test_production_preview_dependency_probe_fixed_scope_and_failure(self):
        path=Path('/fixture')
        spec=dict(python=c.NATIVE_PYTHON,behavior_root='/fixture/native')
        env=Mock(returncode=0,stdout=b'PYTHONPATH=/trusted/runtime_compat:/trusted/site-packages\0LD_LIBRARY_PATH=/trusted/libs\0')
        fake=Mock(returncode=0,stdout='task40_native_numeric_ready\n')
        with patch('pathlib.Path.is_file',return_value=True),patch('subprocess.run',side_effect=[env,fake]) as run:
            self.assertTrue(c.probe_native_cpu(spec,path))
            first,args=run.call_args_list
            self.assertEqual(first.args[0][:2],['/bin/bash','-c'])
            self.assertEqual(args.args[0],[c.NATIVE_PYTHON,'-c',c._NUMERIC_PROBE])
            self.assertEqual(args.kwargs['env']['CUDA_VISIBLE_DEVICES'],'')
            self.assertEqual(args.kwargs['env']['NVIDIA_VISIBLE_DEVICES'],'void')
            self.assertEqual(args.kwargs['stderr'],subprocess.DEVNULL)
            self.assertEqual(args.kwargs['env']['PYTHONPATH'],'/trusted/runtime_compat:/trusted/site-packages')
            self.assertEqual(args.kwargs['env']['LD_LIBRARY_PATH'],'/trusted/libs')
            self.assertTrue(args.kwargs['env']['LD_PRELOAD'].endswith('/kit/libcarb.so'))
            self.assertIn('/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages',first.kwargs['env']['PYTHONPATH'])
        with patch('subprocess.run') as run:
            with self.assertRaisesRegex(ValueError,'unverified simulator interpreter'):
                c.probe_native_cpu(dict(spec,python='/usr/bin/python'),path)
            run.assert_not_called()
        fake.returncode=21;fake.stdout='unverified private detail'
        with patch('pathlib.Path.is_file',return_value=True),patch('subprocess.run',side_effect=[env,fake]):
            with self.assertRaisesRegex(ValueError,'NumPy import unavailable'):
                c.probe_native_cpu(spec,path)

    def test_no_old_pose_or_event_substitution_and_no_earlier_call(self):
        for change in (dict(first_goal_angle_tick=395),dict(first_right_finger_door_link_closed_command_tick=196),
                       dict(new_tcp_sha256='0'*64),dict(terminal_15_tick_hold=False)):
            ref,coords=existing_qualifications()
            ref.update(change)
            solve=Mock()
            answer=c.evaluate_one(object(),[None]*430,ref,coords,solve)
            self.assertEqual(answer['state'],'not_attempted_positive_control')
            self.assertFalse(answer['attempted'])
            solve.assert_not_called()
        ref,coords=existing_qualifications()
        coords['se3_fixed_eef_axes']['both_hands_pass']=False
        solve=Mock()
        self.assertFalse(c.evaluate_one(object(),[None]*430,ref,coords,solve)['attempted'])
        solve.assert_not_called()

    def test_only_one_solver_and_raw_rows_never_return(self):
        ref,coords=existing_qualifications()
        raw=[{'world_tcp': [[999.9]],'secret':'invented'}]*430
        sample=result_fixture()
        sample['raw_rows']=raw
        sample['candidate_fd']['pull']['sometimes_raw']=raw
        sample['candidate_pose']['right']['raw_q']=raw
        sample['reason']='details raw/sensitive path'
        s=Mock(return_value=sample)
        model=object()
        answer=c.evaluate_one(model,raw,ref,coords,s)
        self.assertEqual(answer['state'],'kinematic_candidate_only')
        s.assert_called_once_with(model,tuple(raw),pull=(197,395))
        payload=json.dumps(answer,allow_nan=False)
        self.assertNotIn('raw',payload)
        self.assertNotIn('999.9',payload)
        self.assertFalse(answer['authorize_simulation_followup'])
        self.assertFalse(answer['physical_pair_released'])
        self.assertFalse(answer['collision_evidence'])

    def test_true_label_cannot_bypass_same_old_thresholds_and_frozen_endpoint(self):
        for k in ('rate','joint','outside','p95','tcp','wrist','endpoint','relative'):
            x=result_fixture()
            if k=='rate': x['candidate_fd']['pull']['peak21']=.285
            if k=='joint': x['candidate_fd']['pull']['peak18']=.19
            if k=='outside': x['candidate_fd']['outside']['peak21']=.31
            if k=='p95': x['candidate_fd']['full']['p95_18']=.169
            if k=='tcp': x['candidate_pose']['right']['peak_position_m']=.017
            if k=='wrist': x['candidate_pose']['left']['peak_orientation_rad']=.081
            if k=='endpoint': x['inputs']['fixed_state_endpoints']=[166,424]
            if k=='relative': x['baseline_native']['pull']['peak21']=.28
            self.assertEqual(c.reduce_candidate(x)['state'],'candidate_analysis_error',msg=k)

    def test_rejected_single_solver_does_not_replay_or_publish(self):
        ref,coords=existing_qualifications()
        solve=Mock(side_effect=ValueError("sensitive q size"))
        result=c.evaluate_one(object(),[None]*430,ref,coords,solve)
        solve.assert_called_once()
        self.assertEqual(result['state'],'candidate_analysis_error')
        self.assertFalse(result['authorize_simulation_followup'])
        self.assertNotIn('sensitive',json.dumps(result))

    def test_in_process_only_and_dependency_gate_precedes_scene(self):
        source=inspect.getsource(c.run)
        self.assertNotIn('open(',source)
        self.assertNotIn('trace.jsonl',source)
        self.assertNotIn('subprocess',source)
        self.assertLess(source.index('readiness=ensure_cpu_ready()'),source.index('=load_raw_scene('))
        self.assertIn('readback_hash.update(',source)
        self.assertIn('raw_rows.clear()',source)
        self.assertIn('raw_trace_retained=False',source)
        self.assertEqual(source.count('env.step('),1)


if __name__=='__main__':
    unittest.main()
