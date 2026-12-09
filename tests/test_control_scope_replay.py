import pytest
from benchmarks.b1k2026.simulation.control_scope_replay import validate_request,MODE
from workbench.mcp.job_control import _benchmark_config
def test_registered_replay_typed_request():
    r=dict(kind='b1k2026_stage_restore',mode=MODE,gpu=1,seed=42,attempt=1,
           report_id='task040-right-retarget-v005',notes='fixed right arm pilot')
    validate_request(r)
    assert _benchmark_config(r)==r
    for bad in (dict(r,report_id='../fake'),dict(r,seed=None),dict(r,gpu=2),dict(r,extra='fake')):
        with pytest.raises(ValueError):validate_request(bad)
