"""Task40 fixed diagnosis uses true angles and existing detector evidence."""
import math
from workbench.artifacts.task40_flow import analyze, compact_diagnosis

def flow(angles, steps=None):
    return analyze([], [
        {"tick": i, "spatial_truth": {"task40_interaction": {"open": deg>=30, "door_angle_rad":math.radians(deg)}}}
        for i,deg in enumerate(angles,1)
    ], steps=steps or len(angles), success=False)

def test_door_bins_and_missing():
    assert flow([0,0,2])["door"]["bin"]=="not_moved"
    assert flow([0,5,86])["door"]["bin"]=="partial"
    assert flow([0,90,0])["door"]["bin"]=="near_full"
    assert flow([20,50,90])["door"]["bin"]=="unknown"
    assert flow([0,50],steps=3)["door"]["bin"]=="unknown"
    assert flow([0,90])["door"]["peak_tick"]==2
    assert flow([0])["door"]["bin"]=="unknown"
    assert analyze([],[],steps=3,success=False)["door"]["bin"]=="unknown"

def test_diagnosis_preserves_confidence_and_recovery_denominators():
    timeline={"schema":"failure-timeline-v6","coverage":{"tracking_stall":50,"door_motion_stalled":20},
              "events":[{"kind":"tracking_stall","confidence":"observed","start_tick":10},
                        {"kind":"door_motion_stalled","confidence":"candidate","start_tick":23,
                         "operation_recovery":{"status":"recovered"}},
                        {"kind":"grasp_attempt_failed","confidence":"observed","start_tick":25,
                         "recovery_observation":{"retry_ticks":[27]},"recovered":False},
                        {"kind":"grasp_attempt_failed","confidence":"observed","start_tick":30}]}
    result=compact_diagnosis(timeline)
    assert result["kinds"]["tracking_stall"]=={"eligible":True,"observed":True,"candidate":False,"first_tick":10}
    assert result["kinds"]["door_motion_stalled"]["candidate"] is True
    assert result["kinds"]["door_motion_stalled"]["observed"] is False
    assert result["kinds"]["no_retry_observed"]["eligible"] is False
    assert result["recovery"]=={"recovered":1,"not_recovered":1,"unknown":1,"retry_observed":1}
    assert compact_diagnosis(None) is None
