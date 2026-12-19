"""Execute a bounded raw-state compatibility probe inside a Workbench job.

Uses the fixed native simulator and recorded scene/controller without editing
the upstream or suppressing asset/schema checks. A failed scene load is a real
failed preflight, never a certified snapshot. No model or policy is loaded.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
from benchmarks.b1k2026.simulation.official_replay import MODES as OFFICIAL_MODES, SMOKE
from benchmarks.b1k2026.simulation.official_stage_certify import MODES as OFFICIAL_CERT_MODES, CERTIFY, CALIBRATE

from benchmarks.b1k2026.simulation.official_failure_trace import MODE as FAILURE_TRACE
from benchmarks.b1k2026.simulation.geometry_capture import MODES as GEOMETRY_MODES, MODE as GEOMETRY_CAPTURE, RECORDING as GEOMETRY_RECORDING
from benchmarks.b1k2026.simulation.spatial_capture import MODE as SPATIAL_CAPTURE

PAIRED_DOOR_SPEED = 'task40_paired_door_speed'


def write(path, result):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    temporary.replace(path)


def worker(spec, output, native_mode):
    from benchmarks.b1k2026.evaluation.evaluator import (
        preload_cffi, preload_numba, preload_transport, configure_simulation_app)
    report = dict(protocol=spec['protocol'], source_sha256=spec['source_sha256'],
                  registry_sha256=spec['registry_sha256'], episode=spec['requests']['requests'][0]['source_episode_id'],
                  behavior_revision=spec['behavior_revision'], passed=False,
                  execution_verified=False, attempts=[])
    write(output, report)
    try:
        preload_cffi()
        preload_numba()
        preload_transport()
        configure_simulation_app(output.parent)
        import h5py
        import torch
        import omnigibson as og
        from omnigibson.macros import gm
        gm.HEADLESS = True
        gm.USE_GPU_DYNAMICS = False  # same pinned native evaluator setting
        gm.ENABLE_TRANSITION_RULES = True
        if native_mode == PAIRED_DOOR_SPEED:
            from benchmarks.b1k2026.simulation.paired_door_speed import run
            result = run(spec, output, write)
            report = json.loads(output.read_text())
            return result
        if native_mode == 'p1_recovery':
            from benchmarks.b1k2026.simulation.p1_recovery import run
            result = run(spec, output, write)
            report = json.loads(output.read_text())
            return result
        if native_mode == SPATIAL_CAPTURE:
            from benchmarks.b1k2026.simulation.spatial_capture import run
            result=run(spec,output,write)
            report=json.loads(output.read_text())
            return result
        if native_mode in GEOMETRY_MODES:
            from benchmarks.b1k2026.simulation.geometry_capture import run,run_recording
            result=(run if native_mode==GEOMETRY_CAPTURE else run_recording)(spec,output,write)
            report=json.loads(output.read_text())
            return result
        if native_mode == FAILURE_TRACE:
            from benchmarks.b1k2026.simulation.official_failure_trace import run
            result=run(spec,output,write)
            report=json.loads(output.read_text())
            return result
        if native_mode in OFFICIAL_CERT_MODES:
            from benchmarks.b1k2026.simulation.official_stage_certify import run
            result=run(spec,output,write,native_mode)
            report=json.loads(output.read_text())
            return result
        if native_mode in OFFICIAL_MODES:
            from benchmarks.b1k2026.simulation.official_replay import run_replay,run_smoke
            if spec.get('local_exact_boundaries'):
                from benchmarks.b1k2026.simulation.heldout_exact import capture
                result=capture(spec,output,write)
            else:
                result=run_smoke(spec,output,write) if native_mode==SMOKE else run_replay(spec,output,write,native_mode)
            report=json.loads(output.read_text())
            return result
        if native_mode == 'native_stage_certification':
            from benchmarks.b1k2026.simulation.stage_certify import run_certification
            result = run_certification(spec, output, write)
            report = json.loads(output.read_text())
            return result
        row = spec['requests']['requests'][0]
        with h5py.File(row['raw_path'], 'r') as h5:
            config = json.loads(h5['data'].attrs['config'])
            scene = json.loads(h5['data'].attrs['scene_file'])
            demo = h5['data'][row['raw_group']]
            sizes = demo['state_size'][:]
            states = demo['state'][:2]
            actions = torch.as_tensor(demo['action'][:spec['max_actions']])
        # Same scene-file restoration convention as native DataPlaybackWrapper,
        # retaining original physics/action frequencies and robot controllers.
        config['scene']['scene_file'] = scene
        config['objects'] = []
        config['env']['automatic_reset'] = False
        if config['task']['type'] == 'BehaviorTask':
            config['task']['online_object_sampling'] = False
            config['task']['use_presampled_robot_pose'] = False
        for mode in (native_mode,):
            attempt = dict(mode=mode, scene_loaded=False, replayed_actions=0,
                           initial_state_verified=False, frame_convention_verified=False)
            report['attempts'].append(attempt)
            write(output, report)
            try:
                env = og.Environment(configs=copy.deepcopy(config))
                attempt['scene_loaded'] = True
                if mode == 'legacy_initial_state':
                    expected = torch.as_tensor(states[0, :int(sizes[0])], device=og.sim.device)
                    og.sim.load_state(expected, serialized=True)
                    actual = og.sim.dump_state(serialized=True)
                    attempt['serialized_roundtrip_shape'] = list(actual.shape)
                    attempt['initial_state_verified'] = bool(torch.equal(expected, actual))
                else:
                    # The recorded nonserialized scene is the only fallback.
                    # Do not inject the incompatible serialized vector per tick.
                    attempt['initial_state_verified'] = False
                from benchmarks.b1k2026.simulation.semantic_trace import boundary_frames, physical_observation
                boundaries = boundary_frames(spec['requests']['requests'], len(actions))
                attempt['physical_trace'] = []
                def sample(frame):
                    try:
                        attempt['physical_trace'].append(physical_observation(env, frame))
                    except Exception as exc:
                        attempt['physical_trace'].append(dict(frame=frame, error=str(exc)))
                    write(output, report)
                sample(0)
                for action in actions:
                    _, _, terminated, truncated, info = env.step(action=action)
                    attempt['replayed_actions'] += 1
                    cursor = attempt['replayed_actions']
                    if cursor in boundaries or bool(terminated[0]) or bool(truncated[0]):
                        sample(cursor)
                    if bool(terminated[0]) or bool(truncated[0]):
                        attempt['native_done_info'] = str(info[0].get('done', {}))
                        attempt['native_episode_terminated'] = bool(terminated[0])
                        attempt['native_episode_truncated'] = bool(truncated[0])
                        break
                attempt['outcome'] = 'replayed_without_certification'
                # No invented tolerances, navigation target or implicit schema
                # migration. Record the first physical successor comparison.
                actual = og.sim.dump_state(serialized=True).detach().cpu()
                cursor = attempt['replayed_actions']
                with h5py.File(row['raw_path'], 'r') as h5:
                    demo = h5['data'][row['raw_group']]
                    expected = torch.as_tensor(demo['state'][cursor, :int(sizes[cursor])])
                attempt['recorded_comparison_frame'] = cursor
                attempt['recorded_successor_size'] = len(expected)
                attempt['native_state_size'] = len(actual)
                if len(actions) == 1 and actual.shape == expected.shape:
                    attempt['successor_exact'] = bool(torch.equal(expected, actual))
                    attempt['successor_max_abs_error'] = float((expected-actual).abs().max())
            except Exception as exc:
                attempt.update(outcome='failed', exception_type=type(exc).__name__,
                               error=str(exc), traceback=traceback.format_exc())
            finally:
                write(output, report)
        report['reason'] = 'physical restore/frame convention/stage remainder certification still required'
    except Exception as exc:
        # Preserve partial official replay evidence rather than overwriting it
        # with the empty outer report on a mid-trajectory schema failure.
        if native_mode in (*OFFICIAL_MODES,*OFFICIAL_CERT_MODES,FAILURE_TRACE,*GEOMETRY_MODES,SPATIAL_CAPTURE,'p1_recovery',PAIRED_DOOR_SPEED) and output.is_file():
            report = json.loads(output.read_text())
        report.update(passed=False, exception_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    finally:
        write(output, report)
        if 'omnigibson' in sys.modules:
            # Never og.clear() and recreate a simulator with default viewer
            # dimensions between attempts. The parent owns one process/mode.
            sys.modules['omnigibson'].shutdown(due_to_signal=True)
    return 1  # this compatibility probe never issues an execution capability


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--native-mode', choices=('legacy_initial_state', 'native_scene_action_rebuild', 'native_stage_certification', *OFFICIAL_MODES, *OFFICIAL_CERT_MODES, FAILURE_TRACE, *GEOMETRY_MODES,SPATIAL_CAPTURE,'p1_recovery',PAIRED_DOOR_SPEED))
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    from benchmarks.b1k2026.data.manifest import digest
    for name, sha in spec['source_sha256'].items():
        if digest(ROOT/name) != sha:
            raise ValueError('restore preflight source changed: '+name)
    row = spec['requests']['requests'][0]
    if digest(row['raw_path']) != row['raw_sha256']:
        raise ValueError('raw HDF5 changed after preview')
    if any(mode in (*OFFICIAL_MODES,*OFFICIAL_CERT_MODES,FAILURE_TRACE) for mode in spec['modes']):
        if spec.get('local_exact_boundaries'):
            from benchmarks.b1k2026.simulation.heldout_exact import local_source
            if local_source(ROOT,row)!=spec['official_source']:
                raise ValueError('audited local exact source changed')
        else:
            from benchmarks.b1k2026.simulation.official_raw import verify_source
            verify_source(spec,ROOT)
    if args.worker:
        if args.native_mode not in spec['modes']:
            raise ValueError('native worker mode differs from frozen preflight')
        return worker(spec, args.output, args.native_mode)
    from benchmarks.b1k2026.simulation.environment import prepare_isolated_isaac_apps
    env = dict(os.environ, OMNIGIBSON_DATA_PATH='/nvme3/datasets/b1k2026-assets/data',
               OMNIGIBSON_NO_OMNI_LOGS='True', CUDA_VISIBLE_DEVICES=str(spec['gpu']))
    behavior = Path(spec['behavior_root'])
    env['PYTHONPATH'] = os.pathsep.join([
        str(Path(spec['python']).parent.parent/'lib/python3.11/site-packages'),
        str(behavior/'OmniGibson'), str(behavior), str(behavior/'bddl3'), str(behavior/'joylo'),
        str(ROOT/'evaluation/V_1_2/runtime_compat'),
        '/nvme3/projects/GR00T/lerobot-b1k-py311/src',
        '/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages',
        '/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages', str(ROOT)])
    prepare_isolated_isaac_apps(behavior, env)
    aggregate = dict(protocol=spec['protocol'], registry_sha256=spec['registry_sha256'],
                     source_sha256=spec['source_sha256'], behavior_revision=spec['behavior_revision'],
                     episode=spec['requests']['requests'][0]['source_episode_id'], passed=False, execution_verified=False, attempts=[])
    write(args.output, aggregate)
    native = None
    stopping = False
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        if native is not None and native.poll() is None:
            native.terminate()
            try:
                native.wait(timeout=20)
            except subprocess.TimeoutExpired:
                native.kill()
                native.wait()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for mode in spec['modes']:
        if stopping:
            break
        target = args.output.with_name(args.output.stem+'.'+mode+'.json')
        command = [spec['python'], '-u', '-m', 'benchmarks.b1k2026.simulation.restore_probe',
                   '--spec', str(args.spec), '--output', str(target), '--worker', '--native-mode', mode]
        native = subprocess.Popen(command, env=env, cwd=ROOT)
        try:
            # Native paired diagnostics restore the scene several times.
            # The single-replay watchdog would stop valid loads too early.
            timeout = (3600 if mode in ('p1_recovery', PAIRED_DOOR_SPEED) else
                       7200 if mode in ('native_stage_certification',*OFFICIAL_CERT_MODES,FAILURE_TRACE)
                       else 900 + spec['max_actions']//2)
            code = native.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            native.terminate()
            try:
                code = native.wait(timeout=20)
            except subprocess.TimeoutExpired:
                native.kill()
                code = native.wait()
            aggregate.setdefault('timeouts', []).append(mode)
        child = json.loads(target.read_text()) if target.is_file() else {}
        if mode in (*OFFICIAL_MODES,*OFFICIAL_CERT_MODES,FAILURE_TRACE,*GEOMETRY_MODES,SPATIAL_CAPTURE,'p1_recovery',PAIRED_DOOR_SPEED):
            aggregate['attempts'].append(dict(mode=mode,outcome='probe_passed' if code==0 and child.get('passed') is True else 'failed',
                child_report=target.name,error=child.get('error'),execution_verified=False))
        else:
            aggregate['attempts'].extend(child.get('attempts') or [dict(mode=mode,
                outcome='failed', error=child.get('error', 'native worker produced no attempt record'))])
        aggregate.setdefault('native_returncodes', {})[mode] = code
        if mode in (*OFFICIAL_MODES,CALIBRATE,FAILURE_TRACE,*GEOMETRY_MODES,SPATIAL_CAPTURE,'p1_recovery',PAIRED_DOOR_SPEED) and code==0 and child.get('passed') is True:
            aggregate.update(passed=True,official_probe_mode=mode,execution_verified=False,
                physical_equivalence_verified=False)
        if mode == 'p1_recovery':
            aggregate['physical_diagnostic'] = {
                key:child[key] for key in ('error','results','pair','control_steps','phase','trace_sha256',
                                         'snapshot_sha256','reference','actual_physics','reason') if key in child
            }
        if mode == PAIRED_DOOR_SPEED:
            aggregate['paired_door_diagnostic'] = {
                key: child[key] for key in ('error','phase','control_steps','pair','reference',
                    'results','comparison','validity','screening','snapshot_sha256','actual_physics',
                    'reason','speed_semantics','contact_scope','trace_sha256','criteria') if key in child
            }
        if mode in ('native_stage_certification',CERTIFY) and code==0 and child.get('passed') is True:
            aggregate.update(passed=True,scene_protocol=child['scene_protocol'],
                bundle_sha256=child['bundle_sha256'],certified_stage_ids=child['certified_stage_ids'])
        write(args.output, aggregate)
    if spec['modes']==list(GEOMETRY_MODES):
        # Both distinct native measurements must complete. No partial
        # serving-only result is presented as complete geometry calibration.
        aggregate['passed']=False
        if not stopping and all(aggregate.get('native_returncodes',{}).get(m)==0 for m in GEOMETRY_MODES):
            try:
                children=[json.loads(args.output.with_name(args.output.stem+'.'+m+'.json').read_text())
                          for m in GEOMETRY_MODES]
                if not all(c.get('passed') is True and c.get('control_actions')==0 for c in children):
                    raise ValueError('geometry capture child evidence incomplete')
                from benchmarks.b1k2026.simulation.geometry_capture import combine_calibration
                aggregate['combined_calibration']=combine_calibration(args.output.parent)
                aggregate['passed']=True
            except Exception as exc:
                aggregate['error']=str(exc)
        write(args.output,aggregate)
    return 130 if stopping else 0 if aggregate['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
