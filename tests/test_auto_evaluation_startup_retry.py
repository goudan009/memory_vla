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

def test_paired_full_restart_ignores_only_distinct_paused_history():
    from workbench.jobs.auto_evaluation import _paused_different_protocol
    cfg = {"scope": "full", "episodes": 10, "paired_instance_seeds": {"301": 762301}}
    staged = dict(state="paused", stage_plan={"selection": {"stage_ids": ["put_in"]}})
    smoke = dict(state="paused", requested_episodes=1, evaluation_request={}, catalog_only=True)
    assert _paused_different_protocol(staged, cfg)
    assert _paused_different_protocol(smoke, cfg)
    for row in (dict(state="paused"), dict(staged, state="running"), dict(smoke, active=True),
                dict(smoke, requested_episodes=10), dict(smoke, evaluation_request=None),
                dict(smoke, command="live"), dict(smoke, evaluation_request={"paired_instance_seeds": {"301": 762301}})):
        assert not _paused_different_protocol(row, cfg)
    assert not _paused_different_protocol(staged, dict(cfg, scope="stage"))
