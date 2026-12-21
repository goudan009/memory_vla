"""CPU check of first-attempt semantics; data here are not scientific samples."""
import math
import pytest

from workbench.artifacts.task40_door_attempts import analyze, counts


def tick(n, *, x=.2, cmd=1, grasp=False, angle=0, opened=False, on=False, inside=False):
    action=[0.]*23
    action[14]=1.
    action[22]=cmd
    return {"tick":n,"action":action,"spatial_truth":{
        "eef_poses":{"right":{"position":[x,0,0]}},
        "targets":{"microwave":{"position":[0,0,0],"reference":"object_origin"}},
        "task40_interaction":{"inside":inside,"open":opened,"toggled_on":on,
             "microwave_held_by_arm":{"left":False,"right":grasp},"door_angle_rad":math.radians(angle)}}}


def test_success_after_real_contact_preserved_even_when_close_proxy_missing():
    rows=[tick(1,cmd=-1),tick(2,cmd=-1,grasp=True),tick(3,cmd=-1,grasp=True,angle=90,opened=True)]
    result=analyze(rows,steps=3,source={"motion_sha256":"fixed"})
    assert result["close_proxies_total"]==0
    assert result["first_attempt"]["start_tick"]==2
    assert result["first_attempt"]["native_open_tick"]==3
    assert result["first_attempt"]["door_extent"]=="near_full_observed"
    assert result["first_attempt"]["end_reason"]=="terminal"
    assert result["retry_status"]=="not_applicable"
    assert result["source"]["motion_sha256"]=="fixed"


def test_recovery_requires_unambiguous_withdrawal_and_fresh_grasp():
    rows=[tick(1),tick(2,cmd=-1,grasp=True),tick(3,cmd=1),
          tick(4,x=.4),tick(5,x=.2),tick(6,cmd=-1),tick(7,cmd=-1,grasp=True),
          tick(8,cmd=-1,grasp=True,angle=55,opened=True)]
    result=analyze(rows,steps=8,control_hz=30)
    assert result["first_attempt"]["outcome"]=="not_opened_at_release"
    assert result["attempts"][1]["reentry_from_previous"]=="confirmed"
    assert result["retry_status"]=="confirmed"
    assert result["recovery"]=="native_open_observed" and result["attempts"][1]["door_extent"]=="partial_observed"


def test_close_chatter_and_real_toggle_are_not_two_attempts_or_intent():
    result=analyze([tick(1),tick(2,cmd=-1),tick(3),tick(4,cmd=-1),tick(5,cmd=-1,on=True)],steps=5)
    assert result["first_attempt_status"]=="candidate" and result["first_attempt"] is None
    assert result["close_proxies_total"]==1 and result["close_proxies"][0]["edges"]==2
    assert result["attempts_total"]==0 and result["retry_status"]=="unknown"
    assert result["early_toggles"][0]["intent"]=="unknown"


def test_stall_before_first_approach_is_not_stall_during_grip():
    result=analyze([tick(1),tick(2),tick(3,cmd=-1,grasp=True),tick(4,cmd=1)],steps=4,timeline={"events":[
        {"kind":"tracking_stall","start_tick":1,"end_tick":2,"confidence":"observed"},
        {"kind":"joint_limit","start_tick":3,"end_tick":3,"confidence":"observed"}]})
    assert [e["kind"] for e in result["overlapping_execution_anomalies"]]==["joint_limit"]
    assert result["retry_status"]=="unknown"


def test_gap_legacy_and_empty_do_not_become_failed_attempt_or_negative_retry():
    data=analyze([tick(1),tick(2,grasp=True),tick(5,angle=90,opened=True)],steps=5)
    assert data["first_attempt"] is None and data["earliest_confirmed_grip"]["end_reason"]=="gap"
    assert data["first_native_open"] is None and data["retry_status"]=="unknown"
    assert analyze([],steps=5)["first_attempt_status"]=="unknown"
    assert counts([{"valid":True},{"valid":False}])=={"first_unknown":1,"retry_unknown":1,"recovery_unknown":1}
    with pytest.raises(ValueError,match="contradictory"):
        analyze([tick(1),tick(1)],steps=5)


def test_censored_after_observed_failed_release_is_not_no_retry():
    result=analyze([tick(1),tick(2,grasp=True),tick(3)],steps=6)
    assert result["first_attempt"]["outcome"]=="not_opened_at_release"
    assert result["retry_status"]=="truncated" and result["recovery"]=="unknown"
