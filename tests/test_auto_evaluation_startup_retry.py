"""Regression coverage for safe, bounded startup retry."""
from workbench.jobs.auto_evaluation import verified_isaac_startup_failure


def test_exact_zero_rollout_isaac_failure_only(tmp_path):
    sha = "a" * 64
    pipeline = dict(id="p", state="submitted", evaluation_id="e",
                    request={"evaluation": {"checkpoint_sha256": sha, "environment_gpus": [0, 0]}})
    item = dict(checkpoint_sha256=sha, evaluation_id="e")
    record = dict(id="e", state="failed", checkpoint_sha256=sha, output=str(tmp_path))
    for name in ("env01", "env02"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "evaluator.log").write_text(
            "RuntimeError: isolated Isaac extension path is not a symlink: /test/extsUser")
    assert verified_isaac_startup_failure(pipeline, [record], item)
    assert not verified_isaac_startup_failure(pipeline, [dict(record, native_metrics=[{}])], item)
    assert not verified_isaac_startup_failure(pipeline, [dict(record, state="running")], item)
    assert not verified_isaac_startup_failure(pipeline, [record], dict(item, startup_environment_retries=1))
    assert not verified_isaac_startup_failure(pipeline, [record], dict(item, user_paused=True))
    (tmp_path / "env02" / "evaluator.log").write_text("unrelated error")
    assert not verified_isaac_startup_failure(pipeline, [record], item)


def test_explicit_restart_failed_checkpoint(tmp_path):
    import threading
    import pytest
    from workbench.jobs.auto_evaluation import AutoEvaluation

    sha = "a" * 64
    class Adapter:
        def training_jobs(self):
            return [dict(id="run", category="formal_training", max_steps=20000,
                         checkpoint_interval=5000, training_scope=dict(kind="full", task_ids=[40]),
                         output="/test/run")]
        def evaluations(self):
            return [dict(id="old", state="failed", checkpoint_sha256=sha)]
    adapter = Adapter()
    auto = AutoEvaluation(tmp_path, None, adapter, threading.RLock())
    config = dict(steps=[10000, 15000, 20000], episodes=10, require_dual_environment=True)
    preview = auto.attach("run", config)
    original = auto.attach("run", config, preview=False, expected_revision=preview["expected_revision"])
    auto._update(original["id"], "10000", state="failed", evaluation_id="old", checkpoint_sha256=sha)
    retry = dict(config, steps=[10000], restart_plan_id=original["id"])
    p = auto.attach("run", retry)
    new = auto.attach("run", retry, preview=False, expected_revision=p["expected_revision"])
    assert new["id"] != original["id"]
    assert new["items"]["10000"]["state"] == "waiting_checkpoint"
    assert auto.attach("run", retry)["already_registered"]
    assert auto.plans[original["id"]]["items"]["20000"]["state"] == "waiting_checkpoint"
    auto._update(original["id"], "15000", state="failed", evaluation_id="old", checkpoint_sha256=sha)
    adapter.evaluations = lambda: [dict(id="old", state="failed", checkpoint_sha256=sha, native_metrics=[{}])]
    with pytest.raises(ValueError):
        auto.attach("run", dict(retry, steps=[15000]))

def test_paired_full_restart_ignores_only_distinct_paused_history(tmp_path):
    import json
    from workbench.jobs.auto_evaluation import _paused_different_protocol
    cfg = {"scope": "full", "episodes": 10, "paired_instance_seeds": {"301": 762301}}
    stopped = dict(id="older", state="paused", returncode=1, command="old argv",
                   output=str(tmp_path), checkpoint_sha256="abc")
    staged = dict(stopped, stage_plan={"selection": {"stage_ids": ["put_in"]}})
    assert _paused_different_protocol(staged, cfg)
    assert not _paused_different_protocol(dict(staged, state="running"), cfg)
    assert not _paused_different_protocol(dict(staged, returncode=None), cfg)
    assert not _paused_different_protocol(staged, dict(cfg, scope="stage"))
    smoke = dict(job_id="older", checkpoint_sha256="abc", requested_episodes=1, request={"seed": 42})
    assert not _paused_different_protocol(stopped, cfg)
    file = tmp_path / "job.json"
    file.write_text(json.dumps(smoke))
    assert _paused_different_protocol(stopped, cfg)
    for changes in ({"job_id":"other"}, {"checkpoint_sha256":"zzz"}, {"request":{}},
                    {"requested_episodes":10}, {"request":{"paired_instance_seeds":{"301":762301}}}):
        file.write_text(json.dumps(dict(smoke, **changes)))
        assert not _paused_different_protocol(stopped, cfg)

def test_paired_policy_timeout_retries_only_whole_unscored_original(tmp_path):
    from workbench.jobs.auto_evaluation import verified_paired_heartbeat_failure
    seeds = {"301": 760301, "302": 760302}
    config = dict(scope="full", episodes=2, paired_instance_seeds=seeds)
    req = dict(checkpoint_sha256="sum", paired_instance_seeds=seeds, environment_gpus=[0, 0])
    p = dict(id="pipeline", state="submitted", evaluation_id="job",
             request={"evaluation": req})
    item = dict(state="evaluating", checkpoint_sha256="sum", evaluation_id="job")
    row = dict(id="job", state="failed", checkpoint_sha256="sum", output=str(tmp_path))
    msg = ("RuntimeError: Websocket connection error: received 1011 (internal error) keepalive ping timeout; "
           "then sent 1011 (internal error) keepalive ping timeout")
    for env in ("env01", "env02"):
        directory = tmp_path / env
        directory.mkdir()
        (directory / "evaluator.log").write_text(msg)
    def check(row=row, item=item, config=config):
        return verified_paired_heartbeat_failure(p, [row], item, config)
    assert check()
    assert not check(item=dict(item, policy_heartbeat_retries=1))
    assert not check(item=dict(item, user_paused=True))
    assert not check(item=dict(item, state="failed"))
    assert not check(item=dict(item, checkpoint_sha256="other"))
    assert not check(config=dict(config, restart_plan_id="original"))
    assert not check(config=dict(config, paired_instance_seeds={"301": 1, "302": 2}))
    assert not check(row=dict(row, state="running"))
    assert not check(row=dict(row, native_episode_keys=["301"]))
    (tmp_path / "env02" / "evaluator.log").write_text("RuntimeError: missing JSON")
    assert not check()
    (tmp_path / "env02" / "evaluator.log").write_text(msg)
    (tmp_path / "env02" / "json").mkdir()
    (tmp_path / "env02" / "json" / "episode.json").touch()
    assert not check()  # Even ambiguous on-disk result is never replayed wholesale.


def test_zero_result_paused_descendant_allows_original_protocol_retry(tmp_path):
    import threading
    import pytest
    from workbench.jobs.auto_evaluation import AutoEvaluation

    sha = "a" * 64
    output = tmp_path / "paused"
    output.mkdir()
    class Adapter:
        def training_jobs(self):
            return [dict(id="run", category="formal_training", max_steps=20000,
                         checkpoint_interval=5000, training_scope=dict(kind="full", task_ids=[40]),
                         output="/test/run")]
        def evaluations(self):
            return [dict(id="old", state="failed", checkpoint_sha256=sha),
                    dict(id="paused", state="paused", checkpoint_sha256=sha,
                         output=str(output), progress={"completed_episodes": 0})]
    adapter = Adapter()
    auto = AutoEvaluation(tmp_path, None, adapter, threading.RLock())
    cfg = dict(steps=[10000], episodes=10, scope="full", require_dual_environment=True)
    p = auto.attach("run", cfg)
    first = auto.attach("run", cfg, preview=False, expected_revision=p["expected_revision"])
    auto._update(first["id"], "10000", state="failed", evaluation_id="old", checkpoint_sha256=sha)
    # The descendant was previously admitted before it was paused.
    adapter.evaluations = lambda: [dict(id="old", state="failed", checkpoint_sha256=sha)]
    second_cfg = dict(cfg, restart_plan_id=first["id"])
    p = auto.attach("run", second_cfg)
    second = auto.attach("run", second_cfg, preview=False, expected_revision=p["expected_revision"])
    auto._update(second["id"], "10000", state="review", evaluation_id="paused", checkpoint_sha256=sha)
    adapter.evaluations = Adapter().evaluations
    third_cfg = dict(cfg, restart_plan_id=second["id"])
    assert not auto.attach("run", third_cfg)["already_registered"]
    (output / "env01" / "json").mkdir(parents=True)
    (output / "env01" / "json" / "episode.json").write_text("{}")
    with pytest.raises(ValueError):
        auto.attach("run", third_cfg)
