"""Synthetic regression, not scientific trial data."""
from workbench.artifacts.task40_operations import analyze,counts
from workbench.artifacts.task40_flow import analyze as flow_analyze

def row(t,held=False,inside=False,on=False):
    return {"tick":t,"action":[0.]*23,"spatial_truth":{"task40_interaction":{
        "held":held,"inside":inside,"open":False,"toggled_on":on,
        "microwave_held_by_arm":{"left":False,"right":False}}}}

def classify(rows,events=(),steps=None):
    steps=steps or len(rows)
    return analyze(rows,steps=steps,flow=flow_analyze([],rows,steps=steps,success=False),
        timeline={"events":list(events)})

def test_bag_release_then_loss():
    x=classify([row(1),row(2,True),row(3,True,True),row(4,False,True),row(5)])
    assert x["labels"]["placement_lost"]["tick"]==5
    assert x["windows"][0]["release_tick"]==4
    assert x["labels"]["prediction_deviation"]["status"]=="unknown"

def test_early_toggle_not_intent():
    x=classify([row(1),row(2,on=True),row(3,on=True)])
    assert x["labels"]["physical_early_start"]["status"]=="confirmed"
    assert x["labels"]["stage_miscut"]["status"]=="unknown"

def test_microwave_miss_and_no_retry_are_candidates():
    es=[dict(kind="grasp_attempt_failed",start_tick=1,end_tick=2,confidence="observed",evidence={"attempt":{"target":"microwave"}}),
        dict(kind="no_retry_observed",start_tick=2,end_tick=3,confidence="observed")]
    x=classify([row(1),row(2),row(3)],es)
    assert x["labels"]["grasp_miss"]["status"]=="candidate"
    assert x["labels"]["no_retry_window"]["status"]=="candidate"

def test_near_window_bag_grip_not_miss():
    es=[dict(kind="grasp_attempt_failed",start_tick=1,end_tick=2,confidence="observed",evidence={"attempt":{"target":"bag"}})]
    x=classify([row(1),row(2),row(3,True)],es)
    assert x["labels"]["grasp_miss"]["status"]=="unknown"

def test_execution_overlap_is_not_global_anomaly():
    es=[dict(kind="tracking_stall",start_tick=1,end_tick=2,confidence="observed")]
    x=classify([row(i,i>=8) for i in range(1,10)],es)
    assert x["labels"]["execution_anomaly"]["status"]=="confirmed"
    assert x["labels"]["execution_in_operation"]["status"]=="unknown"
    assert classify([row(i,i>=3) for i in range(1,6)],es)["labels"]["execution_in_operation"]["status"]=="confirmed"

def test_unknown_and_gap():
    x=classify([],steps=5)
    assert x["labels"]["physical_early_start"]["status"]=="unknown"
    assert counts([{"valid":True,"flow":{"operation_mvp":x}},{"valid":False}])["grasp_miss"]["unknown"]==1
    assert classify([row(1,True),row(3)],steps=3)["windows"][0]["end_reason"]=="evidence_gap"
