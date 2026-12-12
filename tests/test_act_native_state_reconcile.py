import tempfile
from pathlib import Path
from unittest.mock import patch
from benchmarks.b1k2026.act import remote

def test_act_refresh_requires_verified_worker_before_training_state():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        log=path/"train.log"
        log.write_text("step:10 loss:2.5 updt_s:0.1 data_s:0.5\n")
        original={"state":"starting","status":"starting","pid":123,"process_start":456,
                  "run":"b1k2026__act__task40__engineering999","output":str(path/"run"),
                  "log":str(log),"config":{"steps":100}}
        with patch.object(remote,"_record_dir",return_value=path),patch.object(remote,"_process_ticks",return_value=456):
            row=remote._refresh_job({},dict(original))
            assert row["state"]=="training" and row["worker_alive"] is True
            assert row["progress"]["step"]==10
            unknown=remote._refresh_job({},dict(original,process_start=None))
            assert unknown["state"]=="starting" and unknown["worker_alive"] is None
        with patch.object(remote,"_record_dir",return_value=path),patch.object(remote,"_process_ticks",return_value=999):
            row=remote._refresh_job({},dict(original))
            assert row["state"]=="stopped" and row["worker_alive"] is False

def test_act_initialization_without_steps_is_not_training():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        original={"state":"starting","status":"starting","pid":123,"process_start":456,
                  "run":"b1k2026__act__task40__engineering999","output":str(path/"run"),
                  "log":str(path/"missing.log"),"config":{"steps":100}}
        with patch.object(remote,"_record_dir",return_value=path),patch.object(remote,"_process_ticks",return_value=456):
            row=remote._refresh_job({},original)
            assert row["state"]=="starting" and row["worker_alive"] is True
