import tempfile
import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.b1k2026.offline_policy_diagnostic import run_grouped_failure_anchor
from workbench.artifacts.grouped_offline_screen import registered_anchor
from benchmarks.b1k2026.grouped_offline_remote import freeze_inputs, verify_remote_inputs


JOB = "eaf029ce67bd"
EPISODE = "native:env01-ep8180-f1377-f1840-r001-a01"
REQUEST = "b45486a20e3a67d5c05c64ce8aad1c0990a6b3b327ade3ea4c4b38b04c22da2f"
CHECKPOINT = "d8fca5139d6f47380739231c3f186c859f9da055772fe1179387080ba720e783"


def test_registered_anchor_rechecks_npz_fingerprint():
    root = Path("/nvme3/projects/memory_vla")
    if not (root / "Output/research_data/evaluations.csv").is_file():
        pytest.skip("registered evaluation index unavailable")
    anchor = registered_anchor(root, JOB, EPISODE, 0, REQUEST)
    assert anchor["request"]["request_id"] == REQUEST
    assert anchor["replay_receipt"]["status"] == "exact_wire_observation_only"
    assert len(anchor["replay_fields"]) == 6
    assert anchor["source_language"]["text_prompt"]


def test_cpu_fake_native_worker_returns_prediction_without_score():
    root = Path("/nvme3/projects/memory_vla")
    if not (root / "Output/research_data/evaluations.csv").is_file():
        pytest.skip("registered evaluation index unavailable")
    spec = dict(kind="b1k2026_offline_diagnostic", mode="grouped_failure_anchor", gpu=0,
                notes="cpu fake integration", run_id="b1k2026__v0__v02__train001",
                step=10000, checkpoint_sha256=CHECKPOINT, evaluation_job_id=JOB,
                episode_key=EPISODE, observation_tick=0,
                observation_request_sha256=REQUEST, repository_root=str(root),
                anchor_manifest={"evaluation_job_id": JOB, "episode_key": EPISODE,
                                 "observation_tick": 0,
                                 "observation_request_sha256": REQUEST,
                                 "target_checkpoint_sha256": CHECKPOINT})
    with tempfile.TemporaryDirectory() as tmp:
        result = run_grouped_failure_anchor(spec, Path(tmp) / "report.json", fake_model=True)
    assert result["native_reset_decode"]["status"] == "candidate"
    assert len(result["native_reset_decode"]["anchors"]) == 31
    anchors = result["native_reset_decode"]["anchors"]
    assert len({row["request_id"] for row in anchors}) == 31
    assert len({row["execution_seed"] for row in anchors}) == 31
    assert len({row["groups"]["left_arm"]["first_step"][0] for row in anchors}) > 1
    assert "failure_categories" in result and "historical_observation" in result
    assert "score" not in result


def test_registered_anchor_rejects_missing_or_changed_exact_npz_binding(monkeypatch):
    from benchmarks.b1k2026.evaluation import native_diagnostic_client
    from workbench.artifacts.grouped_offline_screen import load_verified_replay

    root = Path("/nvme3/projects/memory_vla")
    if not (root / "Output/research_data/evaluations.csv").is_file():
        pytest.skip("registered evaluation index unavailable")
    anchor = registered_anchor(root, JOB, EPISODE, 0, REQUEST)
    with pytest.raises(ValueError, match="receipt is unavailable"):
        load_verified_replay(anchor["replay_root"], anchor["request"], {})
    monkeypatch.setattr(native_diagnostic_client, "_verified_replay",
                        lambda output, request, receipt: {"relative": anchor["replay_receipt"]["relative"]})
    changed = dict(anchor["request"], observation_sha256="0" * 64)
    with pytest.raises(ValueError, match="fingerprint differs"):
        load_verified_replay(anchor["replay_root"], changed, anchor["replay_receipt"])


def test_real_receipt_bundle_rehashes_each_npz_and_remote_manifest(tmp_path):
    root = Path("/nvme3/projects/memory_vla")
    if not (root / "Output/research_data/evaluations.csv").is_file():
        pytest.skip("registered evaluation index unavailable")
    request = dict(kind="n17_validation", mode="grouped_failure_anchor", benchmark="b1k2026",
        device="a100", run= "b1k2026__v0__v02__train001", run_id="b1k2026__v0__v02__train001",
        step=10000, checkpoint_sha256=CHECKPOINT, gpu=0, notes="CPU transfer contract",
        evaluation_job_id=JOB, episode_key=EPISODE, observation_tick=0,
        observation_request_sha256=REQUEST)
    bundle = tmp_path / "bundle"
    manifest = freeze_inputs(root, request, bundle)
    assert len(manifest["anchors"]) == 31
    assert len({item["request_id"] for item in manifest["anchors"]}) == 31
    assert len({item["observation_sha256"] for item in manifest["anchors"]}) == 31
    assert manifest["source_model_identity"]["control_mode"] == "temporal_ensemble"
    assert manifest["source_language"]["text_prompt"]

    deployment_root = tmp_path / "deployments" / "b1k2026_grouped_inputs"
    deployment_root.mkdir(parents=True)
    snapshot = deployment_root / "candidate-snapshot"
    bundle.rename(snapshot)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in snapshot.iterdir() if p.is_file()}
    (snapshot / "web_source_manifest.json").write_text(json.dumps({"files": files}))
    class Training:
        experiment_root = tmp_path
    forwarded = {**request, "grouped_input_snapshot": str(snapshot),
                 "grouped_input_manifest_sha256": manifest["manifest_sha256"]}
    _, verified = verify_remote_inputs(Training(), forwarded)
    assert len(verified["anchors"]) == 31
    changed = snapshot / verified["anchors"][0]["npz"]
    changed.write_bytes(changed.read_bytes() + b"x")
    with pytest.raises(ValueError, match="hash/size mismatch"):
        verify_remote_inputs(Training(), forwarded)


def test_mcp_preview_start_stop_use_existing_a100_validation_routes(monkeypatch):
    from workbench.mcp.job_control import JobControl

    request = dict(kind="b1k2026_offline_diagnostic", mode="grouped_failure_anchor", gpu=0,
        notes="registered grouped screen", run_id="b1k2026__v0__v02__train001", step=10000,
        checkpoint_sha256=CHECKPOINT, evaluation_job_id=JOB, episode_key=EPISODE,
        observation_tick=0, observation_request_sha256=REQUEST)
    import copy
    from workbench.mcp.workbench_client import WorkbenchError
    calls = []
    run = '20261225-030000-abcdef12'
    native_config = dict(kind='b1k2026_grouped_remote',mode='grouped_failure_anchor',benchmark='b1k2026',
                         gpu=0,run_id=request['run_id'],step=request['step'],checkpoint_sha256=CHECKPOINT,
                         input_manifest_sha256='a'*64)
    spec={k:request[k] for k in ('evaluation_job_id','episode_key','observation_tick','observation_request_sha256',
                                  'run_id','step','checkpoint_sha256')}
    spec.update(repeats=1,grouped_input_manifest_sha256='a'*64)
    plan=dict(config=native_config,stages=[dict(name='anchor',spec=spec)],ready=True,required_free_mb=22000,
              environment=dict(PYTHONPATH='/registered/snapshot:/upstream',TOKEN='injected_secret_token'))
    good=dict(job=dict(id=run,kind='b1k2026_grouped_remote',config=native_config,status='starting'),
              plan=dict(plan,id=run),reports=[{'secret':'injected_secret_report'}],log='injected_secret_log')
    start_receipt=good
    async def post(kind, action, config, **kwargs):
        calls.append((kind, action, config, kwargs))
        if action == "validation-preview":return copy.deepcopy(plan)
        if action == "validation-start":
            if isinstance(start_receipt,Exception):raise start_receipt
            return start_receipt
        return {"job_id": run, "status": "stopping"}

    control = JobControl(object())
    monkeypatch.setattr(control, "_post", post)
    async def rows(kind, **kwargs):
        return []
    monkeypatch.setattr(control, "_rows", rows)
    preview = asyncio.run(control.preview("benchmark", request))
    submitted = asyncio.run(control.start("benchmark", request, preview["preview_sha256"],
                                         submission_request_id="grouped-native-test-0001"))
    assert 'injected_secret' not in json.dumps(preview)
    assert 'injected_secret' not in json.dumps(submitted)
    assert submitted['native_receipt']['job']['id']==run
    assert 'plan' not in submitted['native_receipt'] and 'reports' not in submitted['native_receipt']
    stopped = asyncio.run(control.stop("benchmark", submitted["job_id"]))
    assert [call[1] for call in calls] == [
        "validation-preview", "validation-preview", "validation-start", "validation-stop"]
    assert calls[0][2]["device"] == "a100"
    assert calls[2][3]["submission_key"] == "grouped:grouped-native-test-0001"
    assert calls[2][2]['expected_grouped_input_manifest_sha256']=='a'*64
    assert stopped["job_id"] == submitted["job_id"]
    bads=[{'job_id':run},dict(good,id='20261225-030000-00000000')]
    for key in ('run_id','checkpoint_sha256','input_manifest_sha256'):
        bad=copy.deepcopy(good);bad['job']['config'][key]='wrong';bads.append(bad)
    bad=copy.deepcopy(good);bad['plan']['stages'][0]['spec']['episode_key']='native:other';bads.append(bad)
    for start_receipt in bads:
        with pytest.raises(WorkbenchError) as exc:
            asyncio.run(control.start('benchmark',request,preview['preview_sha256'],submission_request_id='fresh-fixture'))
        assert exc.value.code=='submission_unknown'
    start_receipt=WorkbenchError('submission_unknown','injected_secret_log 登记 '+('e'*64),status=503)
    with pytest.raises(WorkbenchError) as exc:
        asyncio.run(control.start('benchmark',request,preview['preview_sha256'],submission_request_id='fresh-fixture'))
    assert exc.value.code=='submission_unknown' and exc.value.status==503
    assert 'injected_secret' not in str(exc.value) and 'e'*64 in str(exc.value)


def test_grouped_remote_log_tail_is_sanitized():
    from benchmarks.b1k2026.training.validation_workbench import safe_validation_log
    text=safe_validation_log('Traceback (most recent call last):\n  File "/private/user/token/offline_policy_diagnostic.py", line 471, in run\n'
        'ValueError: registered A100 checkpoint identity changed\n'
        'ModuleNotFoundError: No module named \'workbench.artifacts\'\n'
        'RuntimeError: https://secret.example/key=12345\nENV_TOKEN=secret123\n')
    assert 'offline_policy_diagnostic.py:471' in text
    assert 'registered A100 checkpoint identity changed' in text
    assert "No module named 'workbench.artifacts'" in text
    assert 'RuntimeError: [detail omitted]' in text
    assert all(s not in text for s in ('/private','secret','https','ENV_TOKEN'))


def test_remote_request_fail_closed_on_unregistered_or_partial_identity():
    from benchmarks.b1k2026.grouped_offline_remote import paired_execution_seed, validate_native_request
    native = dict(kind="n17_validation", mode="grouped_failure_anchor", benchmark="b1k2026",
        device="a100", run="b1k2026__v0__v02__train001", run_id="b1k2026__v0__v02__train001",
        step=10000, checkpoint_sha256=CHECKPOINT, gpu=0, notes="registered test",
        evaluation_job_id=JOB, episode_key=EPISODE, observation_tick=0,
        observation_request_sha256=REQUEST)
    assert validate_native_request(native)["repeats"] == 1
    assert paired_execution_seed(JOB, EPISODE, 10) == paired_execution_seed(JOB, EPISODE, 10)
    assert paired_execution_seed(JOB, EPISODE, 10) != paired_execution_seed(JOB, EPISODE, 11)
    with pytest.raises(ValueError, match="registered A100 training run"):
        validate_native_request({**native, "run_id": "latest", "run": "latest"})
    with pytest.raises(ValueError, match="snapshot and manifest"):
        validate_native_request({**native, "grouped_input_snapshot": "/tmp/input"})


def test_remote_repeats_are_fresh_pairs_and_cross_checkpoint_stable():
    from benchmarks.b1k2026.grouped_offline_remote import iter_anchor_repeats, paired_execution_seed
    manifest = {"source_job_id": JOB, "episode_key": EPISODE, "repeats": 2,
                "anchors": [{"control_tick": 10, "request_id": "a", "request": {"fields": "a"}},
                            {"control_tick": 20, "request_id": "b", "request": {"fields": "b"}}]}
    rows = list(iter_anchor_repeats(manifest))
    assert len(rows) == 4
    assert [(row[0]["request_id"], row[1]) for row in rows] == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    assert len({row[2] for row in rows}) == 4
    assert rows[0][2] == paired_execution_seed(JOB, EPISODE, 10, 0)
    # Target checkpoint identity is deliberately not part of the paired seed.
    assert rows[0][2] == paired_execution_seed(JOB, EPISODE, 10, 0)
    assert paired_execution_seed(JOB, EPISODE, 10, 0) != paired_execution_seed(JOB, EPISODE, 10, 1)
    calls = []
    for item, repeat, seed in rows:
        calls.append((item["request_id"], item["request"]["fields"], repeat, seed))
    assert calls == [("a", "a", 0, rows[0][2]), ("a", "a", 1, rows[1][2]),
                    ("b", "b", 0, rows[2][2]), ("b", "b", 1, rows[3][2])]


def test_remote_action_contract_matches_local_and_rejects_missing_fields():
    from workbench.artifacts.grouped_offline_screen import r1pro_action_contract, validate_r1pro_action_contract
    processor = {"examples/b1k/r1pro.py": "a" * 40}
    contract = r1pro_action_contract(processor)
    assert contract["action_keys"] == ["base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"]
    assert contract["action_shape"] == [1, 16, 23]
    assert contract["absolute_groups"] == ["base", "left_gripper", "right_gripper"]
    assert contract["relative_groups"] == ["torso", "left_arm", "right_arm"]
    validate_r1pro_action_contract(contract, processor)
    with pytest.raises(ValueError, match="contract mismatch"):
        validate_r1pro_action_contract({**contract, "action_units": {}}, processor)


def test_prepare_propagates_repeats_into_worker_spec_and_executes_each_pair(tmp_path, monkeypatch):
    import benchmarks.b1k2026.grouped_offline_remote as remote
    request = dict(run_id="b1k2026__v0__v02__train001", step=10000,
                   checkpoint_sha256=CHECKPOINT, source_job_id=JOB, episode_key=EPISODE,
                   observation_tick=0, observation_request_sha256=REQUEST, gpu=0,
                   repeats=2, checkpoint=str(tmp_path / "checkpoint"),
                   grouped_input_manifest_sha256="b" * 64)
    (tmp_path / "checkpoint").mkdir()
    monkeypatch.setattr(remote, "verify_remote_inputs", lambda *_: (tmp_path / "snapshot", {}))
    monkeypatch.setattr("workbench.jobs.benchmarks.local_gpus",
                        lambda: [{"index": 0, "free_mb": 50000}])
    class TrainingAdapter:
        experiment_root = tmp_path
    class Manager:
        root = tmp_path/"immutable_code_snapshot"
        training_adapter = TrainingAdapter()
    plan = remote.prepare(Manager(), request)
    assert plan["stages"][0]["spec"]["repository_root"] == str(tmp_path)
    spec = plan["stages"][0]["spec"]
    assert spec["repeats"] == 2
    manifest = {"source_job_id": spec["evaluation_job_id"], "episode_key": spec["episode_key"],
                "repeats": spec["repeats"],
                "anchors": [{"control_tick": 1, "request_id": "a", "request": {"fields": "a"}},
                            {"control_tick": 2, "request_id": "b", "request": {"fields": "b"}}]}
    calls = [(item["request_id"], repeat, seed)
             for item, repeat, seed in remote.iter_anchor_repeats(manifest)]
    assert len(calls) == 4
    assert [row[:2] for row in calls] == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    assert calls[0][2] != calls[1][2]


def test_exact_grouped_job_artifact_rejects_foreign_or_ambiguous_identity(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch
    from workbench.mcp.operations import Operations
    from workbench.mcp.workbench_client import WorkbenchError
    run='b1k2026__v0__v02__train001'; jid='20261229-212105-6f1bec05'
    row=dict(id=jid,kind='b1k2026_grouped_remote',status='failed',returncode=1,
             validation_log_tail='ModuleNotFoundError: No module named \'workbench.artifacts\'\nRuntimeError: private_raw_log_should_not_escape',
             config=dict(kind='b1k2026_grouped_remote',run_id=run,checkpoint_sha256='a'*64,input_manifest_sha256='b'*64),
             raw_log='private_raw_log_should_not_escape')
    response={'grouped_offline_jobs':[row]}
    wb=SimpleNamespace(_request=AsyncMock(return_value=response))
    jobs=SimpleNamespace(_find=AsyncMock(return_value={'run':run}))
    with patch('workbench.mcp.operations._git_head',return_value='a'*40):
        ops=Operations(wb,jobs,tmp_path)
    async def exercise():
        result=await ops.artifact('training',run,'grouped_offline_job',field=jid)
        assert result['value']['id']==jid and result['value']['returncode']==1
        assert 'workbench.artifacts' in result['value']['validation_log_tail']
        assert 'raw_log' not in result['value']
        assert 'private_raw_log_should_not_escape' not in json.dumps(result)
        row['validation_log_tail']=('RuntimeError: private_raw_log_should_not_escape\n'*2000)+row['validation_log_tail']
        bounded=await ops.artifact('training',run,'grouped_offline_job',field=jid)
        assert len(bounded['value']['validation_log_tail'])<=4000
        assert 'private_raw_log_should_not_escape' not in json.dumps(bounded)
        assert wb._request.call_args.kwargs['params']['run']==run
        for field in ('../somefile','20261229-212105-00000000'):
            with pytest.raises(WorkbenchError):await ops.artifact('training',run,'grouped_offline_job',field=field)
        response['grouped_offline_jobs']=[row,row]
        with pytest.raises(WorkbenchError):await ops.artifact('training',run,'grouped_offline_job',field=jid)
        response['grouped_offline_jobs']=[dict(row,config=dict(row['config'],run_id='foreign'))]
        with pytest.raises(WorkbenchError):await ops.artifact('training',run,'grouped_offline_job',field=jid)
    asyncio.run(exercise())


def test_grouped_start_rejects_changed_frozen_manifest_before_publish(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from benchmarks.b1k2026 import grouped_offline_remote as remote
    from benchmarks.b1k2026.training import source_sync
    native=dict(kind='n17_validation',mode='grouped_failure_anchor',benchmark='b1k2026',device='a100',
                run='b1k2026__v0__v02__train001',run_id='b1k2026__v0__v02__train001',step=10000,
                checkpoint_sha256=CHECKPOINT,gpu=0,notes='exact preview',evaluation_job_id=JOB,
                episode_key=EPISODE,observation_tick=0,observation_request_sha256=REQUEST,
                expected_grouped_input_manifest_sha256='a'*64)
    freeze=Mock(return_value={'manifest_sha256':'b'*64})
    publish=Mock(side_effect=AssertionError('native publish must not occur'))
    monkeypatch.setattr(remote,'freeze_inputs',freeze)
    monkeypatch.setattr(source_sync,'publish',publish)
    with pytest.raises(ValueError,match='exact preview manifest'):
        remote.publish_inputs(SimpleNamespace(root=tmp_path,live=str(tmp_path/'live')),native)
    freeze.assert_called_once();publish.assert_not_called()
    with pytest.raises(ValueError,match='exact preview manifest'):
        remote.verify_remote_inputs(SimpleNamespace(experiment_root=tmp_path),dict(native,grouped_input_manifest_sha256='b'*64))
    with pytest.raises(ValueError,match='exact preview manifest'):
        remote.validate_native_request(dict(native,expected_grouped_input_manifest_sha256='bad'))


def test_grouped_serving_config_requires_official_and_registered_blob(tmp_path,monkeypatch):
    from benchmarks.b1k2026 import contracts
    from benchmarks.b1k2026.offline_policy_diagnostic import load_r1pro_serving_config
    relative='examples/b1k/r1pro.json'
    path=tmp_path/relative;path.parent.mkdir(parents=True)
    expected={'action':{'right_gripper':{'start':22,'end':23}},'state':{'right_gripper':{'start':49,'end':51}}}
    raw=json.dumps(expected).encode();path.write_bytes(raw)
    blob=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
    monkeypatch.setitem(contracts.UPSTREAM_FILES,relative,blob)
    assert load_r1pro_serving_config(tmp_path,{relative:blob})==expected
    assert load_r1pro_serving_config(tmp_path,{relative:hashlib.sha256(raw).hexdigest()})==expected
    with pytest.raises(ValueError,match='identity unavailable'):
        load_r1pro_serving_config(tmp_path,{})
    with pytest.raises(ValueError,match='identity mismatch'):
        load_r1pro_serving_config(tmp_path,{relative:'a'*64})
    path.write_bytes(raw+b' ')
    with pytest.raises(ValueError,match='identity mismatch'):
        load_r1pro_serving_config(tmp_path,{relative:hashlib.sha256(path.read_bytes()).hexdigest()})
