"""Isolated contract tests for the rebuildable diagnostic query sidecar."""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from workbench.artifacts import episode_diagnostics, episode_query_index

CHECKPOINT = "a" * 64


def fixture(tmp_path):
    row = dict(
        unit_id="unit-a",
        key="native:unit-a",
        seed=42,
        attempt=1,
        attempt_index=1,
        valid=True,
        steps=3,
        source_episode_id=8187,
        instance_id=8187,
        state_ref="certified-state",
        termination_reason="success",
    )
    row["video_ref"] = "env02/videos/unit-a.mp4"
    (tmp_path / "job.json").write_text(
        json.dumps(dict(checkpoint_sha256=CHECKPOINT))
    )
    progress = tmp_path / "env02" / "progress"
    progress.mkdir(parents=True)
    trace = progress / "unit-a.jsonl"

    def state(tick):
        joints = [tick * 0.01, 0] + [0] * 26
        joints[24] = 0.01
        return dict(
            frame=tick,
            joint_positions=joints,
            joint_velocities=[0.3] * 28,
            object_poses={
                "bag": {
                    "position": [0, 0, tick * 0.01],
                    "quaternion": [0, 0, 0, 1],
                }
            },
            truth={"held": tick == 2, "grasp_unknown": False},
        )

    records = [
        dict(
            event="unit_start",
            control_tick=0,
            unit_id="unit-a",
            seed=42,
            attempt=1,
            checkpoint_sha256=CHECKPOINT,
        ),
        dict(event="restored", control_tick=0, physical_state=state(0)),
    ]
    for tick in range(1, 4):
        action = [0.1] * 23
        records.extend([
            dict(event="model_action", control_tick=tick - 1, action=action),
            dict(
                event="step",
                control_tick=tick,
                action=action,
                physical_state=state(tick),
            ),
        ])
    records.append(dict(event="unit_stop", control_tick=3, paused=False))
    trace.write_text("\n".join(map(json.dumps, records)))
    evaluation = dict(
        schema="b1k2026-evaluation-v1",
        state="complete",
        workbench_job_id="0123456789ab",
        task_id=40,
        stage_protocol="diagnostic-stage-v1",
        stage_records=[row],
    )
    (tmp_path / "evaluation.json").write_text(json.dumps(evaluation))
    return row, trace


def test_sidecar_hit_is_exact_and_interval_index_is_queryable(tmp_path, monkeypatch):
    row, _ = fixture(tmp_path)
    raw = episode_diagnostics._failure_uncached(tmp_path, row)
    assert raw["available"] is True
    assert episode_query_index.after_finalize(tmp_path) is True
    assert episode_query_index.cache_complete(tmp_path) is True

    def unexpected(*args, **kwargs):
        raise AssertionError("cache hit returned to raw diagnostics")

    monkeypatch.setattr(episode_diagnostics, "_failure_uncached", unexpected)
    cached = episode_diagnostics.read_failure(tmp_path, row)
    assert cached == raw
    interval = episode_query_index.query_interval(tmp_path, row, 1, 2)
    assert [tick["tick"] for tick in interval["ticks"]] == [1, 2]
    assert interval["ticks"][0]["action"] == pytest.approx([0.1] * 23)
    expected_joints = [0.01, 0] + [0] * 26
    expected_joints[24] = 0.01
    assert interval["ticks"][0]["joint_positions"] == pytest.approx(expected_joints)
    assert interval["ticks"][0]["left_gripper_positions"] == pytest.approx(
        [0.01, 0]
    )


def test_source_evaluation_and_detector_changes_invalidate(tmp_path):
    from workbench.artifacts import failure_timeline

    row, trace = fixture(tmp_path)
    episode_query_index.after_finalize(tmp_path)
    assert episode_query_index.cached_failure(tmp_path, row) is not None

    trace.write_text(trace.read_text() + "\n")
    assert episode_query_index.cached_failure(tmp_path, row) is None

    with (tmp_path / "evaluation.json").open("a") as stream:
        stream.write("\n")
    assert episode_query_index.cached_failure(tmp_path, row) is None
    episode_query_index.after_finalize(tmp_path)
    assert episode_query_index.cached_failure(tmp_path, row) is not None

    original = failure_timeline.CONFIG["tracking_error_deg"]
    failure_timeline.CONFIG["tracking_error_deg"] = original + 0.125
    try:
        assert episode_query_index.cached_failure(tmp_path, row) is None
    finally:
        failure_timeline.CONFIG["tracking_error_deg"] = original
    assert episode_query_index.cached_failure(tmp_path, row) is not None


def test_corrupt_or_missing_sidecar_falls_back_without_api_change(tmp_path, monkeypatch):
    row, _ = fixture(tmp_path)
    raw = episode_diagnostics._failure_uncached(tmp_path, row)
    episode_query_index.after_finalize(tmp_path)
    db = episode_query_index.cache_path(tmp_path)
    db.chmod(0o644)
    db.write_bytes(b"not a sqlite database")
    monkeypatch.setattr(episode_query_index, "request_lazy_build", lambda *args: False)
    assert episode_diagnostics.read_failure(tmp_path, row) == raw
    db.unlink()
    assert episode_diagnostics.read_failure(tmp_path, row) == raw


def test_concurrent_reads_and_atomic_rebuild_keep_exact_results(tmp_path):
    row, _ = fixture(tmp_path)
    raw = episode_diagnostics._failure_uncached(tmp_path, row)
    episode_query_index.after_finalize(tmp_path)

    def read_many(_):
        return [
            episode_diagnostics.read_failure(tmp_path, row)
            for _ in range(8)
        ]

    with ThreadPoolExecutor(max_workers=8) as pool:
        rebuild = pool.submit(episode_query_index.after_finalize, tmp_path)
        reads = [item for result in pool.map(read_many, range(8)) for item in result]
        assert rebuild.result() is True
    assert all(value == raw for value in reads)
    assert episode_query_index.cache_complete(tmp_path) is True


def test_requested_finalize_build_is_deduplicated(tmp_path, monkeypatch):
    import time

    fixture(tmp_path)
    started = []
    finished = []
    original = episode_query_index.after_finalize

    def delayed(directory):
        started.append(directory)
        time.sleep(0.05)
        finished.append(directory)
        return original(directory)

    monkeypatch.setattr(episode_query_index, "after_finalize", delayed)
    assert episode_query_index.request_finalize_build(tmp_path) is True
    for _ in range(20):
        assert episode_query_index.request_finalize_build(tmp_path) is False
    for _ in range(100):
        if finished:
            break
        time.sleep(0.01)
    assert started == [tmp_path]
    assert finished == [tmp_path]


def test_completed_finalize_is_not_rebuilt(tmp_path):
    fixture(tmp_path)
    assert episode_query_index.after_finalize(tmp_path) is True
    cache = episode_query_index.cache_path(tmp_path)
    before = cache.stat()
    assert episode_query_index.after_finalize(tmp_path) is True
    after = cache.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino, before.st_size, before.st_mtime_ns
    )

def test_contact_evidence_exact_samples_summary_cache_fallback_and_mcp(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from workbench.mcp import server
    from workbench.mcp.operations import Operations

    row, trace = fixture(tmp_path)
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    pair = dict(robot_link="/robot/right_arm_link4", other_link="/countertop/base_link", kind="external")
    ground = dict(robot_link="/robot/wheel", other_link="/floor", kind="ground")
    for r in records:
        if r.get("event") == "step":
            tick = r["control_tick"]
            r["spatial_truth"] = dict(contacts={
                1: dict(available=True, pairs=[]),
                2: dict(available=True, pairs=[pair, ground, pair]),
                3: dict(available=False, reason="sensor unavailable"),
            }[tick])
    trace.write_text("\n".join(map(json.dumps, records)))
    raw = episode_query_index.read_contact_evidence(tmp_path,row)
    expected = dict(recorded_ticks=4, available_samples=2, unknown_samples=1,
                    unrecorded_ticks=1, contact_samples=1,
                    no_external_contact_samples=1, external_contact_sample_rate=.5)
    assert all(raw["summary"][k] == value for k,value in expected.items())
    assert raw["samples"] == [
        dict(tick=1, available=True, pairs=[]),
        dict(tick=2, available=True, pairs=[pair]),
        dict(tick=3, available=False, pairs=None),
    ]
    assert len(raw["intervals"]) == 1
    interval = raw["intervals"][0]
    assert interval["start_tick"] == interval["end_tick"] == 2
    assert interval["robot_part"] == "right_arm_link4"
    assert interval["other_link"] == pair["other_link"]
    view = episode_diagnostics.read(tmp_path,row,profile="behavior")
    assert view["summary"]["physical_contact_rate"] == .5
    assert view["summary"]["contact_coverage"] == raw["summary"]
    assert "contact pairs" not in view["summary"]["missing_fields"]
    assert episode_query_index.after_finalize(tmp_path) is True
    indexed = episode_query_index.read_contact_evidence(tmp_path,row)
    assert indexed["source"] == "verified_episode_query_index"
    assert {k:v for k,v in indexed.items() if k != "source"} == {
        k:v for k,v in raw.items() if k != "source"}
    job = dict(output=str(tmp_path), stage_protocol="diagnostic-stage-v1",
               stage_records=[row])
    jobs = SimpleNamespace(_find=AsyncMock(return_value=job))
    monkeypatch.setattr(server,"operations",Operations(SimpleNamespace(),jobs,tmp_path))
    async def through_mcp(**kwargs):
        _, payload = await server.mcp.call_tool("get_results",dict(
            view="diagnostics",job_id="0123456789ab",section="contacts",**kwargs))
        return payload
    catalog = asyncio.run(through_mcp(episode_key=row["key"]))
    assert catalog["ok"] and catalog["available"]
    assert catalog["summary"] == raw["summary"]
    assert catalog["field_catalog"] == [
        dict(field="samples",type="list",count=3),
        dict(field="intervals",type="list",count=1)]
    page = asyncio.run(through_mcp(episode_key=row["key"],field="samples",offset=1,limit=1))
    assert page["items"] == raw["samples"][1:2] and page["next_offset"] == 2
    page = asyncio.run(through_mcp(episode_key=row["key"],field="intervals"))
    assert page["items"] == raw["intervals"] and page["next_offset"] is None
    assert not asyncio.run(through_mcp(episode_key="native:wrong"))["ok"]
    assert not asyncio.run(through_mcp(episode_key=row["key"],limit=201))["ok"]


def test_contact_unknown_not_zero_and_malformed_available_is_unknown(tmp_path):
    row, trace = fixture(tmp_path)
    empty = episode_query_index.read_contact_evidence(tmp_path,row)
    assert empty["summary"]["available_samples"] == 0
    assert empty["summary"]["external_contact_sample_rate"] is None
    assert empty["summary"]["unrecorded_ticks"] == 4
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    next(r for r in records if r.get("event") == "step")["spatial_truth"] = {
        "contacts": {"available": True}}
    trace.write_text("\n".join(map(json.dumps,records)))
    unknown = episode_query_index.read_contact_evidence(tmp_path,row)
    assert unknown["summary"]["unknown_samples"] == 1
    assert unknown["summary"]["external_contact_sample_rate"] is None
    assert unknown["samples"] == [dict(tick=1, available=False, pairs=None)]

def test_contact_intervals_bridge_only_short_unsampled_gaps_and_break_unknown():
    def row(tick, available=1):
        return dict(tick=tick, contact_available=available,
                    contact_pairs_json='[["robot/link","countertop/base"]]' if available else None)
    intervals = episode_query_index._contact_intervals("unit", [
        row(1),row(2,None),row(6),row(12,0),row(18),row(27),row(28,None),
    ])
    assert [(x["start_tick"],x["end_tick"],x["sample_count"]) for x in intervals] == [
        (1,6,2),(18,18,1),(27,27,1)]

def test_full_task_contact_query_uses_validated_native_motion(tmp_path):
    from benchmarks.b1k2026.evaluation.common_motion import MotionRecorder
    directory=tmp_path/"env01"
    (directory/"json").mkdir(parents=True)
    motion=MotionRecorder(directory,301,0)
    pair=dict(robot_link="/robot/base",other_link="/cabinet/link",kind="external")
    for tick, truth in enumerate([dict(available=True,pairs=[pair]),
                                   dict(available=True,pairs=[]),
                                   dict(available=False)],1):
        motion.record(tick,[0.]*23,[0.]*28,[0.]*28,spatial_truth=dict(contacts=truth))
    receipt=motion.finish(3)
    native=dict(instance_id=301,rollout_id=0,steps=3,success=False,
                workbench=dict(common_motion=receipt))
    (directory/"json"/"301_0.json").write_text(json.dumps(native))
    row=dict(key="native:env01/json/301_0.json",instance_id=301,rollout_id=0,
             steps=3,success=False,valid=True)
    result=episode_query_index.read_contact_evidence(tmp_path,row)
    assert result["summary"]["available_samples"] == 2
    assert result["summary"]["unknown_samples"] == 1
    assert result["summary"]["external_contact_sample_rate"] == .5
    assert result["samples"][0]["pairs"] == [pair]
    view=episode_diagnostics.read(tmp_path,row,profile="behavior")
    assert view["summary"]["contact_coverage"] == result["summary"]
    with pytest.raises(ValueError,match="identity"):
        episode_query_index.read_contact_evidence(tmp_path,dict(row,instance_id=302))
