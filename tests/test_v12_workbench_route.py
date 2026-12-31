import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))
from groot_web_launch import LaunchManager
from v1_2_groot_baseline import contracts as c


def test_task_language_reaches_official_wrapper_and_restores_module():
    from types import SimpleNamespace
    from v12_b1k2026_server import task_language

    class OfficialWrapper:
        def __init__(self, policy, text_prompt="pick up the object and place it on the table"):
            self.policy, self.text_prompt = policy, text_prompt

    module = SimpleNamespace(B1KPolicyWrapper=OfficialWrapper)
    prompt = "Turn on the radio receiver that's on the table in the living room."
    assert module.B1KPolicyWrapper("checkpoint").text_prompt != prompt
    with task_language(module, prompt):
        policy = module.B1KPolicyWrapper(policy="checkpoint")
        assert policy.text_prompt == prompt
        assert policy.policy == "checkpoint"
    assert module.B1KPolicyWrapper is OfficialWrapper


def _fixture_checkpoint(root):
    (root / "config.json").write_text(json.dumps({
        "model_type": "Gr00tN1d7", "action_horizon": 40,
        "max_action_dim": 132, "max_state_dim": 132,
    }))
    modes = {
        k: {"modality_keys": list(v), "delta_indices": list(range(16)) if k == "action" else [0]}
        for k, v in {"state": c.STATE_GROUPS_2026, "action": c.ACTION_GROUPS,
                     "video": ["head", "left_wrist", "right_wrist"],
                     "language": ["annotation.human.task_description"]}.items()
    }
    modes["state"]["modality_keys"] = list(c.STATE_GROUPS_2026)
    modes["action"]["action_configs"] = [
        {"rep": "RELATIVE" if k in ("torso", "left_arm", "right_arm") else "ABSOLUTE",
         "type": "NON_EEF", "format": "DEFAULT",
         "state_key": k if k in ("torso", "left_arm", "right_arm") else None,
         "is_gripper": "gripper" in k}
        for k in c.ACTION_GROUPS
    ]
    (root / "processor_config.json").write_text(json.dumps({
        "processor_class": "Gr00tN1d7Processor", "processor_kwargs": {
            "modality_configs": {"new_embodiment": modes}, "max_action_horizon": 40,
            "max_action_dim": 132, "max_state_dim": 132, "use_relative_action": True,
        }}))
    stats = {}
    for kind, layout in (("state", c.STATE_GROUPS_2026), ("action", c.ACTION_GROUPS),
                         ("relative_action", {k: c.ACTION_GROUPS[k] for k in ("torso", "left_arm", "right_arm")})):
        stats[kind] = {k: {"min": [-1] * (b - a), "max": [1] * (b - a)} for k, (a, b) in layout.items()}
    (root / "statistics.json").write_text(json.dumps({"new_embodiment": stats}))
    (root / "model.safetensors").write_bytes(b"fixture")


def test_v12_preview_binds_native_route(tmp_path):
    manager = LaunchManager(tmp_path, log_root=tmp_path / "logs")
    request = {"version": "V_1_2", "protocol": c.B1K2026, "instance": 3,
               "rollouts": 1, "gpu_index": 1, "notes": "V1.2 / N1.7 / B1K2026: official radio, RTC off"}
    with pytest.raises(ValueError, match='V1.2 已移除'):
        manager.prepare(request)


def test_completed_native_run_survives_primary_workbench_reload(tmp_path):
    from view_results import restore_evaluation_jobs

    manager = LaunchManager(tmp_path, log_root=tmp_path / "logs")
    manager.log_root.mkdir()
    (manager.log_root / "native-radio.log").write_text("native evaluator finished\n")
    output = manager.evaluation / "V_1_2/official/public_test_instance_18"
    output.mkdir(parents=True)
    plan = dict(job_id="native-radio", output=str(output), kind=c.B1K2026,
                version="V_1_2", task_id="turning_on_radio", gpus=[0],
                started_at="2026-11-28 13:29:55", notes="V1.2 / N1.7 / B1K2026: RTC off")
    (output / "job.json").write_text(json.dumps(plan))
    (output / "runner.json").write_text(json.dumps(dict(
        state="complete", evaluator_returncode=0, evaluator_argv=["python", "evaluator.py"])))
    (output / "json").mkdir()
    (output / "json/radio.json").write_text(json.dumps(dict(
        instance_id=319, steps=120, success=False, q_score=dict(final=0.5))))
    restore_evaluation_jobs(manager, [])
    restore_evaluation_jobs(manager, [])
    jobs = manager.snapshot()
    assert len(jobs) == 1
    assert jobs[0]["state"] == "complete"
    assert jobs[0]["benchmark"] == 'b1k2026'
    assert jobs[0]["notes"] == plan["notes"]
    metric = jobs[0]['native_metrics'][0]
    assert {key:metric[key] for key in ('instance_id','steps','success','q_score')} == dict(instance_id=319, steps=120, success=False, q_score=0.5)
    assert metric['task_progress'] is None and metric['time'] is None
    assert jobs[0]["native_episode_keys"] == ['json/radio.json']
    assert any(item["path"] == "json/radio.json" for item in jobs[0]["artifacts"])


def test_continuation_native_evaluation_survives_primary_workbench_reload(tmp_path):
    from view_results import restore_evaluation_jobs

    manager = LaunchManager(tmp_path, log_root=tmp_path / "logs")
    manager.log_root.mkdir()
    output = (tmp_path / "Output/B1k2026/v0/v00/train007/continuations/append001"
              / "step012000/eval/task040/eval001")
    output.mkdir(parents=True)
    plan = dict(job_id="train007-step012000-task040", output=str(output),
                kind=c.B1K2026, benchmark="b1k2026", version="V_0_0",
                task_id=40, gpus=[0], started_at="fixture")
    (output / "job.json").write_text(json.dumps(plan))
    (output / "runner.json").write_text(json.dumps(dict(
        state="complete", evaluator_returncode=0, evaluator_argv=["python", "evaluator.py"])))

    restore_evaluation_jobs(manager, [])
    jobs = manager.snapshot()
    assert [job["id"] for job in jobs] == [plan["job_id"]]
    assert jobs[0]["folder"].endswith(
        "train007/continuations/append001/step012000/eval/task040/eval001")


@pytest.mark.parametrize('relative', [
    'V_1_2/official/public_test_instance_18_attempt_02',
    'b1k2026/V_0_0/official/b1k2026__v0_0__official__instance18__attempt02',
])
def test_same_instance_retry_artifact_is_readable_over_http(tmp_path, relative):
    import threading
    import urllib.request
    import view_results as viewer

    manager = LaunchManager(tmp_path)
    output = manager.evaluation / relative
    (output / 'json').mkdir(parents=True)
    result = dict(instance_id=319, steps=3225, success=False, q_score=dict(final=0.0))
    (output / 'json/radio.json').write_text(json.dumps(result))

    class Handler(viewer.Handler):
        launch_manager = manager

    with viewer.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/api/launch/artifact?run={output.name}&path=json%2Fradio.json'
            with urllib.request.urlopen(url, timeout=5) as response:
                assert json.load(response) == result
        finally:
            server.shutdown()
            thread.join(timeout=5)


def _training_checkpoint(checkpoint):
    _fixture_checkpoint(checkpoint)
    for name in c.TRAINING_STATE_FILES:
        (checkpoint/name).write_text(json.dumps({'global_step':4} if name=='trainer_state.json' else {}))
    identity=dict(version='V_0_0',benchmark='b1k2026',run_id='b1k2026__v0__v00__train001',
        complete=True,parameter_update_verified=True,optimizer_step=4,tasks=[40],
        source_revision=c.FORK_REVISION,recipe_sha256='a'*64,data_manifest_sha256='b'*64,
        language_mode='task_description',task_prompts={'40':'Make microwave popcorn.'},
        checkpoint_sha256=c.checkpoint_digest(checkpoint),
        training_state_sha256={name:c.file_sha256(checkpoint/name) for name in c.TRAINING_STATE_FILES})
    (checkpoint/'b1k2026_training.json').write_text(json.dumps(identity))
    return identity


def test_self_trained_task40_route_does_not_unlock_official_radio(tmp_path,monkeypatch):
    upstream=tmp_path/'upstream';upstream.mkdir()
    behavior=tmp_path/'behavior';behavior.mkdir()
    python=tmp_path/'python';python.touch()
    checkpoint=tmp_path/'Output/B1k2026/v0/v00/train001/step000004/checkpoint'
    checkpoint.mkdir(parents=True)
    identity=_training_checkpoint(checkpoint)
    # Evaluation now requires an exact published training-scope marker.
    # This fixture represents a full-task run, so record that scope explicitly.
    (checkpoint.parent.parent/'job.json').write_text(json.dumps(dict(
        run_id=identity['run_id'],
        data_manifest_sha256=identity['data_manifest_sha256'],
        request=dict())))
    monkeypatch.setattr(c,'inspect_upstream',lambda root:dict(root=str(root),revision=c.FORK_REVISION))
    manager=LaunchManager(tmp_path,log_root=tmp_path/'logs')
    config=dict(python=python,upstream=upstream,behavior_python=python,behavior_root=behavior,
                checkpoint=checkpoint,checkpoint_sha256=identity['checkpoint_sha256'])
    monkeypatch.setattr(manager,'_v12_config',lambda:config)
    request=dict(version='V0_0',benchmark='b1k2026',protocol=c.B1K2026,task='make_microwave_popcorn',
        model_role='self_trained',engineering_only=True,checkpoint=str(checkpoint),
        checkpoint_sha256=identity['checkpoint_sha256'],instance=0,rollouts=1,gpu_index=1,
        policy_host='127.0.0.1',policy_port=8040,notes='V0_0 / N1.7: self-trained engineering checkpoint')
    mapping = {str(301 + i): 42 + i for i in range(10)}
    paired = manager.prepare(dict(request, rollouts=10, paired_instance_seeds=mapping))['plan']
    assert paired['rollouts'] == 10
    assert paired['evaluator']['paired_instance_seeds'] == mapping
    assert paired['request']['paired_instance_seeds'] == mapping
    with pytest.raises(ValueError, match='all ten|ten frozen|十个'):
        manager.prepare(dict(request, paired_instance_seeds=mapping))
    for invalid in ({'301': 42}, dict(mapping, **{'301': True})):
        with pytest.raises(ValueError, match='paired Task40 seed'):
            manager.prepare(dict(request, paired_instance_seeds=invalid))
    plan=manager.prepare(request)['plan']
    assert 'paired_instance_seeds' not in plan['evaluator']
    assert plan['official'] is False and plan['task_id']=='make_microwave_popcorn'
    assert plan['language']['text_prompt']=='Make microwave popcorn.'
    assert plan['policy_identity']['training_identity']==identity
    assert plan['evaluator']['group']=='self_trained'
    assert '/Output/B1k2026/v0/v00/train001/step000004/eval/task040/eval001' in plan['output']
    assert plan['seed'] == plan['evaluator']['seed'] == 0
    assert plan['evaluation_data']['task_id'] == 40
    assert plan['evaluation_data']['instance_index'] == 0
    assert len(plan['evaluation_data']['sha256']) == 64
    assert plan['version'] == 'V_0_0'
    with pytest.raises(ValueError,match='官方 radio'):
        manager.prepare({**request,'model_role':'official'})
    with pytest.raises(ValueError,match='not in this training'):
        manager.prepare({**request,'task':'turning_on_radio'})
    with pytest.raises(ValueError,match='language'):
        manager.prepare({**request,'language_mode':'official_default'})
    legacy=tmp_path/'training/b1k2026/legacy'
    legacy.mkdir(parents=True)
    with pytest.raises(ValueError,match='legacy output is read-only'):
        manager.prepare({**request, 'checkpoint':str(legacy)})
    # Evaluation validates the published inference identity, not optimizer bytes.
    # Strict training-state integrity is enforced only on resume paths.
    (checkpoint/'optimizer.pt').write_bytes(b'changed')
    reprepared = manager.prepare(request)['plan']
    assert reprepared['policy_identity']['training_identity'] == identity


@pytest.mark.parametrize('version,prefix,directory', [
    ('V_1_2', 'v1_2', 'V_1_2'),
    ('V_0_0', 'v0_0', 'b1k2026/V_0_0'),
])
def test_self_trained_artifacts_and_restoration_use_native_outputs(tmp_path, version, prefix, directory):
    import threading
    import urllib.request
    import view_results as viewer
    manager=LaunchManager(tmp_path,log_root=tmp_path/'logs')
    manager.log_root.mkdir()
    (manager.log_root/'trained.log').touch()
    name=f'{prefix}__test99__exp99__run999__step000004__task40__instance00__attempt01'
    output=manager.evaluation/directory/'self_trained'/name
    (output/'json').mkdir(parents=True)
    (output/'videos').mkdir()
    native=dict(instance_id=5,steps=12,success=False,q_score=dict(final=.2))
    (output/'json/popcorn.json').write_text(json.dumps(native))
    (output/'videos/popcorn.mp4').write_bytes(b'fixture-video')
    (output/'job.json').write_text(json.dumps(dict(job_id='trained',output=str(output),gpus=[1],
        kind=c.B1K2026,version=version,official=False,started_at='fixture',task_id='make_microwave_popcorn',
        display_version='V0_0' if version=='V_0_0' else None,
        method_family='V0' if version=='V_0_0' else None)))
    (output/'runner.json').write_text(json.dumps(dict(state='complete',evaluator_argv=['python','evaluator.py'])))
    viewer.restore_evaluation_jobs(manager,[])
    jobs=manager.snapshot()
    assert jobs[0]['native_episode_keys']==['json/popcorn.json']
    assert jobs[0]['official'] is False
    assert jobs[0]['version'] == version
    if version == 'V_0_0':
        assert jobs[0]['display_version'] == 'V0_0' and jobs[0]['method_family'] == 'V0'

    class Handler(viewer.Handler):
        launch_manager=manager

    with viewer.ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            for artifact in jobs[0]['artifacts']:
                with urllib.request.urlopen(f'http://127.0.0.1:{server.server_port}'+artifact['url'],timeout=5) as response:
                    assert response.read()==(output/artifact['path']).read_bytes()
        finally:
            server.shutdown();thread.join(timeout=5)


@pytest.mark.parametrize('evaluation_suffix', ['eval001', 'eval/task040/eval001'])
def test_b1k2026_benchmark_path_artifacts_resolve_over_workbench_http(tmp_path, evaluation_suffix):
    import threading
    import urllib.request
    import view_results as viewer

    manager = LaunchManager(tmp_path, log_root=tmp_path / 'logs')
    manager.log_root.mkdir()
    (manager.log_root / 'new-layout.log').touch()
    relative_output = f'Output/B1k2026/v0/v00/train001/step000004/{evaluation_suffix}'
    output = tmp_path / relative_output
    (output / 'json').mkdir(parents=True)
    (output / 'videos').mkdir()
    (output / 'json/popcorn.json').write_text(json.dumps(dict(instance_id=5, steps=12, success=False)))
    (output / 'videos/popcorn.mp4').write_bytes(b'fixture-video')
    plan = dict(job_id='new-layout', kind=c.B1K2026, version='V_0_0', benchmark='b1k2026',
        output=str(output), artifact_path=relative_output,
        gpus=[1], official=False, started_at='fixture', task_id='make_microwave_popcorn',
        notes='V0_0 / N1.7: path routing check')
    (output / 'job.json').write_text(json.dumps(plan))
    (output / 'runner.json').write_text(json.dumps(dict(state='complete', evaluator_argv=['python', 'evaluator.py'])))
    viewer.restore_evaluation_jobs(manager, [])
    job = manager.snapshot()[0]
    assert job['folder'] == relative_output
    assert all('run=Output%2F' in artifact['url'] for artifact in job['artifacts'])

    class Handler(viewer.Handler):
        launch_manager = manager

    with viewer.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            artifact = next(item for item in job['artifacts'] if item['path'] == 'json/popcorn.json')
            with urllib.request.urlopen(f'http://127.0.0.1:{server.server_port}' + artifact['url'], timeout=5) as response:
                assert json.load(response)['instance_id'] == 5
        finally:
            server.shutdown()
            thread.join(timeout=5)
