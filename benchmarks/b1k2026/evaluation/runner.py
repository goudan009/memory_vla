#!/usr/bin/env python3
"""Run one official GR00T N1.7/B1K-2026 evaluation under workbench control."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.b1k2026.simulation.environment import (
    ASSET_DATA, compatibility_paths, evaluator_environment, prepare_isolated_isaac_apps)
from benchmarks.b1k2026.evaluation.parallel_specs import read_parallel_specs_file
from benchmarks.b1k2026.evaluation.full_scene_protocol import (
    validate_paired_instance_seeds, validate_paired_resume_instances)


def _json(value):
    return json.loads(value)


def paired_seed_argv(evaluate):
    if evaluate.get("paired_instance_seeds") is None:
        if evaluate.get('paired_resume_instances') is not None:
            raise ValueError('paired resume instances require a frozen paired seed map')
        return []
    mapping = validate_paired_instance_seeds(tuple(range(301,311)),evaluate["paired_instance_seeds"])
    argv = ["--b1k2026-paired-instance-seeds",json.dumps(mapping,sort_keys=True)]
    if evaluate.get('paired_resume_instances') is not None:
        instances = validate_paired_resume_instances(evaluate['paired_resume_instances'], mapping)
        argv.extend(['--b1k2026-paired-resume-instances', json.dumps(list(instances))])
    return argv


def evaluator_command(evaluate):
    evaluator_argv = evaluate["argv"]
    if evaluator_argv[1:3] != ["-m", "omnigibson.eval.eval"]:
        raise ValueError("unexpected V1.2 evaluator module")
    evaluator_argv = [
        evaluator_argv[0], str(Path(__file__).with_name("evaluator.py")),
        "--b1k2026-seed", str(evaluate["seed"]),
        "--b1k2026-seed-stride", str(evaluate.get('seed_stride', 1)),
        "--b1k2026-video-steps", str(evaluate.get('video_steps_per_render', 1)),
        *evaluator_argv[3:],
    ]
    from benchmarks.b1k2026.task40_controls import controls, cli_flags
    evaluator_argv[2:2] = paired_seed_argv(evaluate) + cli_flags(controls(evaluate))
    return evaluator_argv


def aa_trace_hashes(output):
    """Seal the evaluator's original application and service journals at exit."""
    from benchmarks.b1k2026.contracts import file_sha256
    return {path.relative_to(output).as_posix(): file_sha256(path)
            for pattern in ('action_mux_source/*/*.jsonl', 'action_mux_server/*.jsonl',
                            'action_mux_applied/*.jsonl', 'json/*.json', 'initial-scene-checks.jsonl')
            for path in output.glob(pattern)}


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def stage_retry_decision(returncode, diagnostic, remaining, retries, paused):
    """Bound native segfault recovery to a frozen diagnostic stage plan."""
    from .stage_runner import REAL_NAV_ANCHOR
    if paused or not diagnostic or (isinstance(diagnostic,dict) and ('source_parts' in diagnostic or 'stage_chunk_ack' in diagnostic or diagnostic.get('navigation_observation_mode')==REAL_NAV_ANCHOR)) or returncode != -signal.SIGSEGV:
        return 'stop'
    if remaining == 0:
        return 'complete'
    return 'retry' if retries < 2 else 'stop'


def _health(spec, timeout=180):
    url = f"http://{spec['host']}:{spec['port']}{spec.get('health_path', '/healthz')}"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urlopen(Request(url, method="GET"), timeout=3) as response:
                if response.status == 200:
                    return
        except (OSError, URLError):
            pass
        time.sleep(1)
    raise RuntimeError(f"official policy server health check timed out: {url}")


def _terminate(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
        process.wait(timeout=10)


def configure_wb_blas(env, selected):
    # Must precede the *child's* first NumPy import. Do not alter torch/PhysX
    # OpenMP settings, the policy process, or the legacy evaluator environment.
    if selected and selected.get("task40_wb_avoidance") == "v1":
        env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1")


def policy_command(serve):
    from benchmarks.b1k2026.task40_controls import server_controls, verify_service, cli_flags
    selected = server_controls(serve)
    verify_service(serve, selected)
    argv = list(serve['argv'])
    language = serve.get('language', {})
    isolated = serve.get('session_isolation') == 'connection-v1'
    runtime = serve.get('kinematic_runtime')
    behavior = []
    if 'behavior_seed' in serve:
        from benchmarks.b1k2026.inference.server import validate_behavior_seed_spec
        validate_behavior_seed_spec(serve)
        behavior = ['--behavior-seed', str(serve['behavior_seed']), '--behavior-seed-output',
                    serve['behavior_seed_output'], '--diagnostic-checkpoint-sha', serve['checkpoint_sha256']]
    visual = []
    if 'visual_grounding' in serve:
        from benchmarks.b1k2026.diagnostics.visual_grounding_service import validate_spec
        validate_spec(serve)
        visual = ['--visual-grounding', serve['visual_grounding'], '--visual-grounding-output', serve['visual_grounding_output'], '--diagnostic-checkpoint-sha', serve['checkpoint_sha256']]
    action_mux = []
    if serve.get('action_mux') is not None:
        if not isolated or serve.get('execution_steps') is not None:
            raise ValueError('Action Mux requires isolated per-step inference without cached chunks')
        from benchmarks.b1k2026.inference.workbench import action_mux_settings_from_service
        settings = action_mux_settings_from_service(serve)
        if settings is None:
            raise ValueError('invalid enabled Action Mux service identity')
        output = Path(serve['action_mux'].get('output', ''))
        if not output.is_absolute() or '..' in output.parts:
            raise ValueError('Action Mux requires an absolute output directory')
        action_mux = [
            '--action-mux',
            '--action-mux-output', str(output),
            '--action-mux-mode', settings['mode'],
            '--action-mux-thresholds', json.dumps(settings['thresholds'], sort_keys=True, separators=(',', ':')),
        ]
    from benchmarks.b1k2026.inference.action_chunk import gripper_te_identity
    gripper_te = []
    mode = gripper_te_identity(serve)
    if mode is not None:
        output = Path(serve.get('gripper_te_output', ''))
        if (not isolated or serve.get('control_mode') != 'temporal_ensemble'
                or serve.get('rtc') is not False or serve.get('version') != 'V_0_2'
                or serve.get('task_name') != 'make_microwave_popcorn'
                or serve.get('method') != 'self_trained'
                or serve.get('execution_steps') is not None or action_mux or behavior or visual
                or serve.get('spatial_diagnostics') or serve.get('residual_diagnostic')
                or runtime or not output.is_absolute() or '..' in output.parts
                or output.parent.name != mode or output.parent.parent.name != 'gripper_te'
                or output.name != str(serve['port'])+'-'+serve['checkpoint_sha256']):
            raise ValueError('invalid isolated gripper TE comparison service identity')
        gripper_te = ['--gripper-te-mode', mode, '--gripper-te-output', str(output)]
    elif 'gripper_te_output' in serve:
        raise ValueError('gripper TE output requires an explicit comparison mode')
    if (serve.get('version') == 'V_0_1') != bool(runtime):
        raise ValueError('V0.1 requires exact geometry runtime; V0.0 must not use it')
    if runtime and not isolated:
        raise ValueError('geometry requires connection-local temporal state')
    if isolated or language.get('mode') in ('task_description', 'native_tasks'):
        script = str(Path(serve['cwd']) / 'scripts/b1k/serve_b1k.py')
        if argv[1:3] != ['-u', script]:
            raise ValueError('unexpected native policy server script')
        entry = (Path(__file__).parents[1] / 'inference/server.py') if isolated else Path(__file__).with_name('server.py')
        prompt = ['--text-prompt', language['text_prompt']] if language.get('mode') in ('task_description', 'native_tasks') else []
        geometry = ['--kinematic-runtime', json.dumps(runtime, sort_keys=True)] if runtime else []
        diagnostic = ['--spatial-diagnostics', serve['spatial_diagnostics'], '--diagnostic-checkpoint-sha', serve['checkpoint_sha256']] if serve.get('spatial_diagnostics') else []
        if serve.get('residual_diagnostic'):
            if not runtime or diagnostic:
                raise ValueError('isolated residual diagnosis requires only the trained V0.1 geometry runtime')
            diagnostic = ['--residual-diagnostic', serve['residual_diagnostic'], '--residual-diagnostic-output',
                          serve['residual_diagnostic_output'], '--diagnostic-checkpoint-sha', serve['checkpoint_sha256']]
        native = []
        if serve.get('native_diagnostics_capability'):
            from benchmarks.b1k2026.evaluation.native_diagnostic_contract import CAPABILITY
            if serve['native_diagnostics_capability'] != CAPABILITY or not isolated or diagnostic or behavior or visual:
                raise ValueError('incompatible native diagnostics capability')
            native = ['--native-diagnostic-output',serve['native_diagnostic_output'],'--diagnostic-checkpoint-sha',serve['checkpoint_sha256']]
        chunk = []
        if serve.get('execution_steps') is not None:
            from benchmarks.b1k2026.inference.action_chunk import validate_execution_steps
            if not isolated or serve.get('control_mode') != 'receeding_horizon' or diagnostic or behavior or visual:
                raise ValueError('invalid action chunk service identity')
            chunk = ['--execution-steps', str(validate_execution_steps(serve['execution_steps']))]
        if 'stage_chunk_ack' in serve:
            from benchmarks.b1k2026.evaluation.stage_runner import validate_stage_chunk_service
            validate_stage_chunk_service(serve)
            chunk.append('--stage-chunk-ack')
        argv = [argv[0], '-u', str(entry), '--official-script', script, *prompt, *geometry, *diagnostic, *behavior, *visual, *native, *chunk, *action_mux, *gripper_te, *cli_flags(selected), *argv[3:]]
    return argv


def policy_environment(serve):
    env = os.environ.copy()
    env.update(serve.get('env', {}))
    env.setdefault('HF_HUB_CACHE', '/nvme3/models/.hf-cache/hub')
    env.setdefault('GROOT_HF_LOCAL_FIRST', '1')
    env.setdefault('GROOT_PATCH_MISTRAL', '1')
    return env


_prepare_isolated_isaac_apps = prepare_isolated_isaac_apps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve-spec", type=_json)
    parser.add_argument("--eval-spec", type=_json)
    parser.add_argument("--output", required=True, type=Path)
    parallel = parser.add_mutually_exclusive_group()
    parallel.add_argument("--parallel-specs", type=_json)
    parallel.add_argument("--parallel-specs-file", type=Path)
    parser.add_argument("--worker-slot", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    parallel_argv = None
    if args.parallel_specs_file is not None:
        try:
            args.parallel_specs = read_parallel_specs_file(args.parallel_specs_file, args.output if args.worker_slot is None else args.output.parent)
        except ValueError as error:
            parser.error(str(error))
        parallel_argv = ["--parallel-specs-file", str(args.parallel_specs_file.resolve())]
    if args.worker_slot is not None:
        if args.parallel_specs_file is None:
            parser.error('worker slot requires the digest-bound manifest')
        # The child's output is a direct child of the immutable manifest owner.
        if not 0<=args.worker_slot<len(args.parallel_specs):
            parser.error('invalid worker slot')
        row=args.parallel_specs[args.worker_slot]
        if Path(row['output']).resolve()!=args.output.resolve():
            parser.error('worker slot output mismatch')
        args.serve_spec,args.eval_spec=row['serve_spec'],row['eval_spec']
        args.parallel_specs=None
    started_monotonic = time.monotonic()
    started_epoch = time.time()
    if args.parallel_specs:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        children = []
        paused = False
        def pause_children(signum, frame):
            nonlocal paused
            paused = True
            for process, _, _ in children:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
        signal.signal(signal.SIGINT, pause_children)
        summary = {'state': 'starting', 'started_epoch': started_epoch, 'parallel_environments': [],
                   'evaluator_argv': [sys.executable, str(Path(__file__).resolve()),
                                      *(parallel_argv or ['--parallel-specs', json.dumps(args.parallel_specs)]),
                                      '--output', str(output)]}
        _write(output / 'runner.json', summary)
        for slot,child in enumerate(args.parallel_specs):
            if paused:
                break
            if child['eval_spec'].get('stage_plan'):
                from benchmarks.b1k2026.evaluation.stage_artifacts import read_stage_artifact
                folder = Path(child['output'])
                completed = read_stage_artifact(folder, child['eval_spec']['stage_plan']) if folder.exists() else None
                if completed is not None and completed['remaining_units'] == 0:
                    continue
            argv = [sys.executable, '-u', str(Path(__file__).resolve()),
                    '--serve-spec', json.dumps(child['serve_spec'], ensure_ascii=False),
                    '--eval-spec', json.dumps(child['eval_spec'], ensure_ascii=False),
                    '--output', child['output']]
            if args.parallel_specs_file is not None and child['eval_spec'].get('stage_plan',{}).get('source_parts'):
                argv=[sys.executable,'-u',str(Path(__file__).resolve()),*parallel_argv,
                      '--worker-slot',str(slot),'--output',child['output']]
            log = (output / Path(child['output']).name / 'evaluator-parent.log')
            log.parent.mkdir(parents=True, exist_ok=True)
            stream = log.open('ab')
            children.append((subprocess.Popen(argv, cwd=REPO_ROOT, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT), stream, child))
            summary['parallel_environments'].append({'instance': child['instance'],
                'output': child['output'], 'pid': children[-1][0].pid})
            _write(output / 'runner.json', summary)
        results = []
        for process, stream, child in children:
            code = process.wait()
            stream.close()
            results.append({'instance': child['instance'], 'output': child['output'], 'returncode': code})
        job_path = output/'job.json'
        if job_path.is_file():
            job = _json(job_path.read_text())
            if job.get('stage_plan', {}).get('environments'):
                from benchmarks.b1k2026.evaluation.stage_artifacts import read_stage_artifact, write_stage_artifact
                stage_plan = job['stage_plan']
                payload = read_stage_artifact(output, stage_plan, include_records=True)
                try:
                    from benchmarks.b1k2026.evaluation.execution_summary_adapter import (
                        summarize_parallel_stage_execution,
                    )
                    execution_summary = summarize_parallel_stage_execution(output, stage_plan)
                except (OSError, ValueError, TypeError, KeyError, AttributeError):
                    execution_summary = dict(
                        schema='b1k2026-execution-summary-v1', status='incomplete',
                        coverage=dict(listed_episodes=0, complete_episodes=0),
                        episodes=[], unknown=['parallel_terminal_execution_evidence_unavailable'])
                write_stage_artifact(output, stage_plan, payload['records'],
                                     execution_summary=execution_summary)
        summary.update(state='paused' if paused else 'complete' if all(r['returncode'] == 0 for r in results) else 'failed',
                       parallel_environments=results, elapsed_wall_s=time.monotonic() - started_monotonic)
        _write(output / 'runner.json', summary)
        return 130 if paused else 0 if all(r['returncode'] == 0 for r in results) else 1
    if not args.serve_spec or not args.eval_spec:
        parser.error('--serve-spec and --eval-spec are required for a single environment')
    serve = args.serve_spec
    evaluate = args.eval_spec
    from benchmarks.b1k2026.inference.action_chunk import gripper_te_identity
    from benchmarks.b1k2026.task40_controls import controls, verify_service
    selected = controls(evaluate)
    stage_chunk = evaluate.get('stage_chunk_ack') is True
    verify_service(serve, selected, stage_chunk=stage_chunk)
    if selected and (evaluate.get('stage_plan') or evaluate.get('native_diagnostics')
                     or evaluate.get('task_name') != 'make_microwave_popcorn' or not serve.get('external_process')):
        raise ValueError('full Task40 controls require the matching complete native evaluator')
    if ((stage_chunk and not evaluate.get('stage_plan')) or
            (not stage_chunk and serve.get('stage_chunk_ack') is not evaluate.get('stage_chunk_ack'))):
        raise ValueError('stage chunk cannot be used for a different evaluation')
    mode = gripper_te_identity(serve)
    if mode != gripper_te_identity(evaluate):
        raise ValueError('runner gripper TE service/evaluation mode mismatch')
    if mode is not None:
        diagnostic = evaluate.get('stage_plan') or {}
        if not diagnostic or diagnostic.get('stage_base_pose') is not None or diagnostic.get('navigation_observation_mode') is not None:
            raise ValueError('gripper TE requires its independent unperturbed stage plan')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if Path(evaluate["output"]).resolve() != output:
        raise ValueError("evaluator output does not match workbench allocation")
    if serve.get("protocol") != "b1k2026_websocket" or evaluate.get("protocol") != "b1k2026_websocket":
        raise ValueError("V1.2 runner only accepts the native B1K-2026 protocol")
    # Bind the published identity and existing process; never read full
    # model/optimizer files on the evaluation startup path.
    sys.path.insert(0, str(REPO_ROOT / 'src'))
    from benchmarks.b1k2026.contracts import inspect_inference_checkpoint, inspect_checkpoint
    checkpoint = serve['checkpoint']['path']
    remote = serve.get('external_verifier')
    act = serve.get('method_family') == 'ACT'
    if act:
        if remote and remote.get('kind') == 'act':
            from benchmarks.b1k2026.act.remote_inference import verify_remote_act_policy
            if serve.get('training_identity', {}).get('checkpoint_sha256') != serve.get('checkpoint_sha256'):
                raise ValueError('ACT remote training identity changed after preview')
            verify_remote_act_policy(serve)
        else:
            from benchmarks.b1k2026.act.workbench import checkpoint_identity
            if checkpoint_identity(checkpoint) != serve.get('training_identity'):
                raise ValueError('ACT checkpoint identity changed after preview')
    elif remote:
        from benchmarks.b1k2026.inference.remote_workbench import verify_remote_policy
        from benchmarks.b1k2026.evaluation.full_scene_protocol import aa_policy_identity
        expected = aa_policy_identity(serve)
        if expected is None:
            verify_remote_policy(serve)
        else:
            verify_remote_policy(serve, expected_identity=expected)
    elif serve.get('method') == 'self_trained':
        if inspect_inference_checkpoint(checkpoint) != serve['training_identity']:
            raise ValueError('self-trained checkpoint identity changed after preview')
    else:
        inspect_checkpoint(checkpoint, role='official_2026_radio')

    (output / "server.log").touch()
    (output / "evaluator.log").touch()
    _write(output / "runner.json", {
        "version": serve.get("version"),
        "protocol": serve.get("protocol"),
        "task": evaluate.get("task_name"),
        "checkpoint_sha256": serve.get("checkpoint_sha256"),
        "source_revision": serve.get("source", {}).get("revision"),
        "instance_indices": evaluate.get("instance_indices"),
        "num_rollouts": evaluate.get("num_rollouts"),
        "evaluation_seed": evaluate.get("seed"),
        "evaluation_data_sha256": evaluate.get("evaluation_data", {}).get("sha256"),
        "state": "starting", "started_epoch": started_epoch,
    })

    env = policy_environment(serve)
    behavior_root = Path(evaluate["cwd"]).resolve()
    # Keep configured evaluator paths and policy-server environment separate.
    base = dict(env, **evaluate.get('env', {}))
    configured = base.get("B1K2026_EVAL_COMPAT_PATHS")
    compat = configured.split(os.pathsep) if configured else compatibility_paths(Path("/nvme3/projects/memory_vla"))
    site = Path(sys.prefix) / "lib/python3.11/site-packages"
    eval_env = evaluator_environment(base, behavior_root, site, compat,
                                     suffix=base.get("PYTHONPATH"), assets=base.get("B1K2026_ASSETS_DATA", ASSET_DATA))
    _prepare_isolated_isaac_apps(behavior_root, eval_env)
    configure_wb_blas(eval_env, selected)
    evaluator_argv = evaluator_command(evaluate)
    diagnostic = evaluate.get('stage_plan')
    capture = evaluate.get('native_diagnostics')
    if capture:
        from benchmarks.b1k2026.evaluation.native_diagnostic_contract import CAPABILITY, config
        capture = config(capture)
        if serve.get('native_diagnostics_capability') != CAPABILITY:
            raise ValueError('selected inference service does not support native diagnostics')
        owner = Path(evaluate.get('owner_output', str(output))).resolve()
        job = _json((owner/'job.json').read_text())
        if job.get('native_diagnostics') != capture or job.get('checkpoint_sha256') != serve['checkpoint_sha256']:
            raise ValueError('native diagnostic evaluation identity changed')
        diagnostic_spec = dict(configuration=capture,job_id=job['job_id'],checkpoint_sha256=serve['checkpoint_sha256'])
        eval_env['PYTHONPATH'] += os.pathsep+str(REPO_ROOT)
        if diagnostic is None:
            spec_file=output/'native-diagnostic-spec.json'
            _write(spec_file,diagnostic_spec)
            evaluator_argv[2:2]=['--native-diagnostic-spec',str(spec_file)]
    benchmark_source = evaluate.get("benchmark_source")
    if benchmark_source is not None:
        if diagnostic is None or capture:
            raise ValueError("detached benchmark source is stage engineering only")
        owner = Path(evaluate.get("owner_output", str(output))).resolve()
        frozen_job = _json((owner / "job.json").read_text())
        if (frozen_job.get("benchmark_source") != benchmark_source
                or frozen_job.get("engineering_smoke") is not True
                or frozen_job.get("research_denominator_eligible") is not False
                or frozen_job.get("stage_plan") != diagnostic):
            raise ValueError("detached benchmark launch does not match frozen engineering plan")
        from benchmarks.b1k2026.evaluation.benchmark_source import checkout_worker
        worker_root = checkout_worker(REPO_ROOT, benchmark_source, diagnostic["source_sha256"])
        eval_env["B1K2026_REGISTERED_DATA_ROOT"] = str(REPO_ROOT)
        eval_env["B1K_FLEXOELECTRIC"] = "1"
        eval_env["PYTHONPATH"] = str(worker_root) + os.pathsep + eval_env["PYTHONPATH"]
        _write(output / "benchmark-source.json", benchmark_source)
    if diagnostic is not None:
        spec_path=output/'stage-native-spec.json'
        stage_spec = dict(stage_plan=diagnostic,behavior_root=str(behavior_root),
            host=serve['host'],port=serve['port'],owner_output=evaluate.get('owner_output',str(output)),
            native_diagnostics=capture,benchmark_source=benchmark_source)
        if evaluate.get('action_mux') is not None:
            stage_spec['action_mux'] = evaluate['action_mux']
        if diagnostic.get('stage_base_pose') is not None:
            stage_spec['stage_base_pose_sha256']=evaluate['stage_base_pose_sha256']
        if evaluate.get('stage_chunk_ack') is True:
            stage_spec['stage_chunk_sha256']=evaluate['stage_chunk_sha256']
        _write(spec_path,stage_spec)
        evaluator_argv=[evaluate['argv'][0],'-u','-m','benchmarks.b1k2026.evaluation.stage_native',
            '--spec',str(spec_path),'--output',str(output)]
        eval_env['PYTHONPATH'] += os.pathsep+str(REPO_ROOT)
    server_log = (output / "server.log").open("ab")
    evaluator_log = (output / "evaluator.log").open("ab")
    server = None
    evaluator = None
    paused = False
    def pause_evaluator(signum, frame):
        nonlocal paused
        paused = True
        if evaluator is not None and evaluator.poll() is None:
            evaluator.send_signal(signal.SIGINT)
        else:
            raise KeyboardInterrupt
    signal.signal(signal.SIGINT, pause_evaluator)
    try:
        if act:
            if not serve.get('external_process'):
                raise ValueError('ACT evaluation requires an already-ready policy service')
            server_argv = list(serve.get('argv') or [])
        else:
            server_argv = policy_command(serve)
        language = serve.get('language', {})
        external = serve.get('external_process')
        from benchmarks.b1k2026.evaluation.full_scene_protocol import aa_service_binding
        binding = aa_service_binding(serve)
        eval_env.pop('B1K2026_AA_PROCESS', None)
        if binding is not None:
            eval_env['B1K2026_AA_PROCESS'] = json.dumps({k: external[k] for k in ('pid', 'start_ticks')})
        if external and not remote:
            from benchmarks.b1k2026.inference.workbench import process_ticks
            if process_ticks(external['pid']) != external['start_ticks']:
                raise ValueError('selected policy process is no longer running')
        elif not external:
            server = subprocess.Popen(
                server_argv, cwd=serve["cwd"], env=env, stdin=subprocess.DEVNULL,
                stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        _health(serve)
        _write(output / "runner.json", {
            "version": serve.get("version"), "protocol": serve.get("protocol"),
            "task": evaluate.get("task_name"), "checkpoint_sha256": serve.get("checkpoint_sha256"),
            "source_revision": serve.get("source", {}).get("revision"),
            "instance_indices": evaluate.get("instance_indices"), "num_rollouts": evaluate.get("num_rollouts"),
            "evaluation_seed": evaluate.get("seed"),
            "evaluation_data_sha256": evaluate.get("evaluation_data", {}).get("sha256"),
            "started_epoch": started_epoch,
            "state": "ready", "server_pid": external['pid'] if external else server.pid, "evaluator_argv": evaluator_argv,
            "server_argv": server_argv, "language": language,
        })
        crash_history=[]
        effective_returncode=None
        part=0
        parts=(diagnostic or {}).get('source_parts')
        while True:
            if parts:
                _write(spec_path,dict(stage_spec,source_part=part))
            evaluator = subprocess.Popen(
                evaluator_argv, cwd=evaluate["cwd"], env=eval_env, stdin=subprocess.DEVNULL,
                stdout=evaluator_log, stderr=subprocess.STDOUT,
            )
            evaluator.wait()
            completed = evaluator
            effective_returncode=completed.returncode
            if parts and not paused and completed.returncode==0 and part+1<len(parts):
                part+=1
                continue
            if not diagnostic or paused or completed.returncode != -signal.SIGSEGV:
                break
            from benchmarks.b1k2026.evaluation.stage_artifacts import read_stage_artifact
            summary=read_stage_artifact(output,diagnostic)
            remaining=summary['remaining_units'] if summary is not None else len(diagnostic['units'])
            decision=stage_retry_decision(completed.returncode,diagnostic,remaining,len(crash_history),paused)
            crash_history.append(dict(at=time.time(),returncode=completed.returncode,
                remaining_units=remaining,decision=decision))
            receipt=output/'stage_crash_recovery.json'
            pending=receipt.with_suffix('.pending')
            _write(pending,dict(attempts=crash_history,checkpoint_sha256=serve['checkpoint_sha256'],
                bundle_job=diagnostic['bundle_job'],bundle_sha256=diagnostic['bundle_sha256']))
            pending.replace(receipt)
            print('NATIVE_STAGE_CRASH_RECOVERY '+json.dumps(crash_history[-1]),flush=True)
            if decision=='complete':
                effective_returncode=0
                break
            if decision!='retry':
                break
            # Only this child is relaunched. The stage journal skips terminal
            # valid units and archives interrupted traces/videos. Same frozen
            # source, checkpoint, seed, prompt, and physical scene are used.
            time.sleep(3)
            if paused:
                break
            _health(serve)
        if capture:
            try:
                # The outer runner is intentionally dependency-light. Use the
                # same isolated evaluator environment for NumPy/PIL collection.
                code=("import json,sys; from pathlib import Path; "
                      "from benchmarks.b1k2026.evaluation.native_diagnostic_client import collect; "
                      "p=json.load(sys.stdin); collect(Path(p['output']),p['serve'],p['evaluate'])")
                result=subprocess.run([evaluate["argv"][0],"-c",code],
                    input=json.dumps(dict(output=str(output),serve=serve,evaluate=evaluate)),
                    text=True,cwd=REPO_ROOT,env=eval_env,timeout=600)
                if result.returncode:
                    raise RuntimeError("native diagnostic collector failed: "+str(result.returncode))
            except Exception as error:
                print('NATIVE_DIAGNOSTICS_COLLECTION_UNAVAILABLE '+type(error).__name__,flush=True)
        native = sorted((output / "json").glob("*.json"))
        if effective_returncode == 0:
            if diagnostic is not None:
                from benchmarks.b1k2026.evaluation.stage_artifacts import read_stage_artifact
                summary=read_stage_artifact(output,diagnostic)
                if not summary or summary['remaining_units']:
                    raise RuntimeError('diagnostic evaluator exited without all planned terminal units')
            elif not native:
                raise RuntimeError("official evaluator exited without native JSON rollout output")
        _write(output / "runner.json", {
            "version": serve.get("version"), "protocol": serve.get("protocol"),
            "task": evaluate.get("task_name"), "checkpoint_sha256": serve.get("checkpoint_sha256"),
            "source_revision": serve.get("source", {}).get("revision"),
            "instance_indices": evaluate.get("instance_indices"), "num_rollouts": evaluate.get("num_rollouts"),
            "evaluation_seed": evaluate.get("seed"),
            "evaluation_data_sha256": evaluate.get("evaluation_data", {}).get("sha256"),
            "started_epoch": started_epoch,
            "elapsed_wall_s": time.monotonic() - started_monotonic,
            "state": "complete" if effective_returncode == 0 else "failed",
            "evaluator_returncode": effective_returncode,
            "native_last_returncode": completed.returncode, "stage_crash_recovery": crash_history,
            "evaluator_argv": evaluator_argv,
            "server_argv": server_argv, "language": language,
            **({"aa_service_sha256": binding, "server_pid": external["pid"],
                "server_start_ticks": external["start_ticks"],
                "aa_trace_sha256": aa_trace_hashes(output)} if binding else {}),
            **({"task40_controls": selected} if selected else {}),
            "native_json": [str(path.relative_to(output)) for path in native],
            "native_video": [str(path.relative_to(output)) for path in sorted((output / "videos").glob("*")) if path.is_file()],
        })
        return 130 if paused else effective_returncode
    except KeyboardInterrupt:
        return 130
    finally:
        if paused:
            if evaluator is not None and evaluator.poll() is None:
                evaluator.send_signal(signal.SIGINT)
                evaluator.wait()
            metadata = json.loads((output / 'runner.json').read_text())
            metadata['state'] = 'paused'
            metadata['started_epoch'] = started_epoch
            metadata['elapsed_wall_s'] = time.monotonic() - started_monotonic
            _write(output / 'runner.json', metadata)
        _terminate(server)
        server_log.close()
        evaluator_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
