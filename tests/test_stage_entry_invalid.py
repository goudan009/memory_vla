import pytest
from benchmarks.b1k2026.evaluation.stage_bundle import validate_capture_entry
from benchmarks.b1k2026.evaluation import stage_job

PLACE = "task040_188a33b94c78"
GRASP = "task040_1967bff4ce71"

def test_capture_physical_gate():
    truth = dict(open=True, inside=False, held=True, on_bar=False, toggled_on=False, grasp_unknown=False)
    validate_capture_entry(PLACE, truth)
    with pytest.raises(ValueError, match="precondition false"):
        validate_capture_entry(PLACE, dict(truth, held=False))
    with pytest.raises(ValueError, match="grasp truth unknown"):
        validate_capture_entry(PLACE, dict(truth, grasp_unknown=True))
    validate_capture_entry(GRASP, dict(truth, held=False, on_bar=True), door_condition="closed")

def test_repeated_zero_step_invalid_stops_worker(tmp_path, monkeypatch, capsys):
    units=[dict(unit_id=str(i), seed=i, attempt=1, execution="independent",
                state_ref="same", budgets={"skill":10}, hold_steps=1)
           for i in range(10)]
    plan=dict(protocol=stage_job.PROTOCOL,units=units)
    records=[]
    monkeypatch.setattr(stage_job,"read_stage_artifact",lambda *a: {"remaining_units":10-len(records)} if records else None)
    def write(root, plan, rows):
        records[:]=rows
    monkeypatch.setattr(stage_job,"write_stage_artifact",write)
    monkeypatch.setattr(stage_job,"run_stage_unit",lambda u,*a,**k:dict(unit_id=u["unit_id"],valid=False,steps=0,invalid_reason="snapshot precondition false"))
    summary=stage_job.execute_stage_plan(tmp_path,plan,None,initialize_unit=lambda u:None,finalize_unit=lambda u:None)
    assert len(records)==2 and summary["remaining_units"]==8
    assert "STAGE_INVALID_STOP" in capsys.readouterr().out

def test_valid_timeout_does_not_trigger_entry_stop(tmp_path, monkeypatch):
    units=[dict(unit_id=str(i), seed=i, attempt=1, execution="independent",
                state_ref="same", budgets={"skill":10}, hold_steps=1)
           for i in range(4)]
    plan=dict(protocol=stage_job.PROTOCOL,units=units)
    records=[]
    monkeypatch.setattr(stage_job,"read_stage_artifact",lambda *a: {"remaining_units":4-len(records)} if records else None)
    monkeypatch.setattr(stage_job,"write_stage_artifact",lambda root,plan,rows: records.__setitem__(slice(None), rows))
    monkeypatch.setattr(stage_job,"run_stage_unit",lambda u,*a,**k:dict(unit_id=u["unit_id"],valid=True,steps=10,sequence_success=False))
    assert stage_job.execute_stage_plan(tmp_path,plan,None,initialize_unit=lambda u:None,finalize_unit=lambda u:None)["remaining_units"]==0
    assert len(records)==4
