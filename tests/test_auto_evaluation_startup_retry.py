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
