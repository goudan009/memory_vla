import json

import pytest

from workbench.jobs import a3_gpu_admission as a3


GUID = "GPU-af33-5c97"
DEVICE = {"index": 1, "total_mb": 49140}
CONFIG = {"kind": a3.A3_KIND, "mode": a3.A3_MODE, "gpu": 1}


def _row(root, suffix, pid=None, start="101", peak=16000):
    run_id = "20261220-210000-" + f"{suffix:08x}"
    directory = root / run_id
    directory.mkdir()
    (directory / "plan.json").write_text(
        json.dumps({"id":run_id,"config":CONFIG,"required_free_mb":peak}),
        encoding="utf-8",
    )
    if pid is not None:
        (directory / "process.json").write_text(json.dumps({"pid":pid,"start":start}), encoding="utf-8")
    return {"id":run_id, "kind":a3.A3_KIND, "config":dict(CONFIG), "status":"running"}


def _state(monkeypatch, used, gpu_processes, sessions, starts, total=49140):
    monkeypatch.setattr(a3, "_telemetry", lambda index:(GUID,used,total,gpu_processes))
    monkeypatch.setattr(a3, "_process_start", starts.get)
    monkeypatch.setattr(a3.os, "getsid", lambda pid:sessions.get(pid, pid))


def test_resident_allows_other_registered_worker_without_double_counting(tmp_path, monkeypatch):
    row = _row(tmp_path, 1, pid=7)
    _state(monkeypatch, 18000, {8:11000, 9:3000, 44:1500}, {7:7,8:7,9:7}, {7:"101"})
    result = a3.check_a3_admission(tmp_path, DEVICE, [row], 16000)
    assert result["observed_mib"] == 18000
    assert result["attributed_resident_mib"] == 14000
    assert result["unattributed_observed_mib"] == 4000
    assert result["held_out_reserved_mib"] == 2000
    assert result["forecast_mib"] == 36000


def test_registered_pid_reuse_reserves_full_not_unrelated_memory_credit(tmp_path, monkeypatch):
    row = _row(tmp_path, 1, pid=7, start="100")
    _state(monkeypatch, 9000, {8:9000}, {7:7,8:7}, {7:"101"})
    result = a3.check_a3_admission(tmp_path, DEVICE, [row], 16000)
    assert result["active_a3"][0]["session_verified"] is False
    assert result["attributed_resident_mib"] == 0
    assert result["held_out_reserved_mib"] == 16000
    assert result["forecast_mib"] == 41000


def test_startup_with_no_gpu_allocation_still_reserves_peak(tmp_path, monkeypatch):
    row = _row(tmp_path, 1, pid=7)
    _state(monkeypatch, 3000, {44:2500}, {7:7}, {7:"101"})
    result = a3.check_a3_admission(tmp_path, DEVICE, [row], 16000)
    assert result["active_a3"][0]["session_verified"] is True
    assert result["forecast_mib"] == 35000


def test_missing_registration_process_cannot_bypass_ceiling(tmp_path, monkeypatch):
    row = _row(tmp_path, 1)
    _state(monkeypatch, 12000, {44:11000}, {}, {})
    with pytest.raises(ValueError, match=r"observed 12000 MiB \+ pending 16000 MiB .* 44000 MiB >= 42000"):
        a3.check_a3_admission(tmp_path, DEVICE, [row], 16000)


def test_external_memory_counted_once_and_physical_cap_has_safety_margin(tmp_path, monkeypatch):
    _state(monkeypatch, 29000, {44:28300}, {}, {}, total=44000)
    with pytest.raises(ValueError, match=r"45000 MiB >= 39904"):
        a3.check_a3_admission(tmp_path, {"index":1, "total_mb":44000}, [], 16000)
    _state(monkeypatch, 24000, {44:23000}, {}, {}, total=49140)
    result = a3.check_a3_admission(tmp_path, DEVICE, [], 16000)
    assert result["forecast_mib"] == 40000
    assert result["held_out_reserved_mib"] == 0


def test_unknown_pid_memory_and_duplicate_entries_do_not_discount_reservation(monkeypatch):
    def smi(query):
        if "query-gpu" in query:
            return f"1, {GUID}, 19000, 49140\n"
        assert query == "--query-compute-apps=gpu_uuid,pid,used_gpu_memory"
        return f"{GUID}, 7, 9000\n{GUID}, 7, 9000\n{GUID}, 8, [N/A]\nGPU-f, 7, 12\n"
    monkeypatch.setattr(a3, "_smi", smi)
    assert a3._telemetry(1) == (GUID, 19000, 49140, {7:None, 8:None})



def test_warmup_tail_releases_only_after_first_committed_progress(tmp_path, monkeypatch):
    first = _row(tmp_path, 1, pid=7)
    second = _row(tmp_path, 2, pid=9)
    first.update(step=120, steps=583)
    second.update(step=60, steps=583)
    _state(monkeypatch, 17800, {8:8230, 10:8300, 44:600}, {7:7,8:7,9:9,10:9}, {7:"101",9:"101"})
    result = a3.check_a3_admission(tmp_path, DEVICE, [first, second], 16000)
    assert result["held_out_reserved_mib"] == 8192
    assert result["forecast_mib"] == 41992
    assert all(row["initialization_observed"] for row in result["active_a3"])
    second.update(step=59)
    with pytest.raises(ValueError, match="headroom insufficient"):
        a3.check_a3_admission(tmp_path, DEVICE, [first, second], 16000)


def test_reported_progress_without_mapped_gpu_memory_cannot_reduce_peak(tmp_path, monkeypatch):
    row = _row(tmp_path, 1, pid=7)
    row.update(step=60, steps=583)
    _state(monkeypatch, 4000, {44:3100, 8:None}, {7:7,8:7}, {7:"101"})
    result = a3.check_a3_admission(tmp_path, DEVICE, [row], 16000)
    assert result["active_a3"][0]["initialization_observed"] is False
    assert result["held_out_reserved_mib"] == 16000


def test_admission_ceiling_is_strict_at_42000_mib(tmp_path, monkeypatch):
    _state(monkeypatch, 26000, {}, {}, {})
    with pytest.raises(ValueError, match="42000 MiB >= 42000"):
        a3.check_a3_admission(tmp_path, DEVICE, [], 16000)
