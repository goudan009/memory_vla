import pytest
from benchmarks.b1k2026.evaluation.isaac_stage_backend import (
    door_open_fraction, door_goal, DOOR_OPEN_STAGE, DOOR_CLOSE_STAGE, DOOR_HOLD_TICKS)
from benchmarks.b1k2026.evaluation.stage_runner import run_stage_unit
from benchmarks.b1k2026.evaluation.stage_bundle import validate_capture_entry


def test_partial_open_is_not_complete():
    truth=dict(open=True,inside=False,held=False)
    assert not door_goal(DOOR_OPEN_STAGE,truth,.06)
    assert not door_goal(DOOR_OPEN_STAGE,truth,.89)
    assert door_goal(DOOR_OPEN_STAGE,truth,.90)
    assert not door_goal(DOOR_CLOSE_STAGE,dict(truth,open=False,inside=True),.06)
    assert door_goal(DOOR_CLOSE_STAGE,dict(truth,open=False,inside=True),.04)
    assert not door_goal(DOOR_CLOSE_STAGE,dict(truth,open=False,inside=True,held=True),.04)


def test_signed_hinge_range():
    assert door_open_fraction(0.,0.,2.,1)==0.
    assert door_open_fraction(1.8,0.,2.,1)==.9
    assert door_open_fraction(-1.8,-2.,0.,-1)==.9


def test_door_requires_sustained_opening():
    class Backend:
        tick=0
        def restore(self, ref): pass
        def reset_policy(self,prompt): pass
        def precondition(self,stage): return True
        def goal_hold_steps(self,stage,default): return DOOR_HOLD_TICKS
        def observe(self): return None
        def infer_chunk(self,obs,prompt): return [None]
        def step(self,action):
            self.tick+=1
            return False
        def goal(self,ref):
            # Brief crossing, then reset and a sustained opening.
            return self.tick in (1,2) or self.tick>=5
    unit=dict(unit_id="u",source_episode_id=8180,state_ref="s",stages=[
        dict(stage_id=DOOR_OPEN_STAGE,occurrence_id="o",goal_ref="g",prompt="open")])
    record=run_stage_unit(unit,Backend(),execution="independent",budgets={"o":30},hold_steps=3)
    assert record["valid"] and record["sequence_success"] and record["steps"]==19


def test_capture_boolean_cannot_reject_partial_door_open():
    validate_capture_entry(DOOR_OPEN_STAGE,dict(open=True,inside=False,held=False,on_bar=True,toggled_on=False,grasp_unknown=False))


def test_recorded_opening_target_not_mechanical_fraction():
    truth=dict(open=True,inside=False,held=False)
    calibration=dict(start_rad=0.,target_rad=1.5495857000350952,tolerance_rad=.03)
    assert not door_goal(DOOR_OPEN_STAGE,truth,.95,angle_rad=1.4,completion=calibration)
    assert door_goal(DOOR_OPEN_STAGE,truth,.70,angle_rad=1.525,completion=calibration)
    assert not door_goal(DOOR_OPEN_STAGE,truth,.99,angle_rad=1.519,completion=calibration)
    calibration.update(start_rad=0.,target_rad=-1.55)
    assert door_goal(DOOR_OPEN_STAGE,truth,.70,angle_rad=-1.53,completion=calibration)


def test_recorded_opening_target_accepts_exact_calibrated_endpoint_only():
    truth=dict(open=True,inside=False,held=False)
    target=1.5495857000350952
    tolerance=.03
    calibration=dict(start_rad=0.,target_rad=target,tolerance_rad=tolerance)
    endpoint=target-tolerance
    assert door_goal(DOOR_OPEN_STAGE,truth,.90,angle_rad=endpoint,completion=calibration)
    assert not door_goal(DOOR_OPEN_STAGE,truth,.90,
                         angle_rad=endpoint-1e-12,completion=calibration)
    reverse=dict(start_rad=0.,target_rad=-target,tolerance_rad=tolerance)
    reverse_endpoint=-target+tolerance
    assert door_goal(DOOR_OPEN_STAGE,truth,.90,angle_rad=reverse_endpoint,completion=reverse)
    assert not door_goal(DOOR_OPEN_STAGE,truth,.90,
                         angle_rad=reverse_endpoint+1e-12,completion=reverse)


def test_native_door_goal_trace_does_not_duplicate_control_tick(monkeypatch):
    from types import SimpleNamespace
    from benchmarks.b1k2026.evaluation import isaac_stage_backend as module
    b=object.__new__(module.IsaacStageBackend)
    b.cancelled=lambda:False
    b.control_ticks=0
    b.base_pose=None
    calibration=dict(start_rad=0.,target_rad=1.5495857,tolerance_rad=.03)
    b.predicates=SimpleNamespace(goals={"g":{"stage_id":DOOR_OPEN_STAGE,"door_completion":calibration}},
        objects={"microwave":object()},truth=lambda ref:dict(open=True,inside=False,held=False))
    monkeypatch.setattr(module,"microwave_door_readback",lambda obj:dict(angle_rad=1.5495857,fraction=.99))
    events=[]
    # Match the actual native callback signature and dict construction.
    b.record_event=lambda event,**data: events.append(dict(event=event,control_tick=b.control_ticks,monotonic_s=0.,**data))
    assert b.goal("g") is True
    assert events[0]["control_tick"]==0 and events[0]["reached"] is True
