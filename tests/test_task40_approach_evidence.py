from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS
from workbench.artifacts.failure_timeline import analyze


def run(index, rows, success=False):
    return analyze([{"tick": tick, "truth": truth} for tick, truth in rows], steps=18,
                   success=success, stage_bounds=[dict(stage=STAGE_IDS[index], start=0, end=18, success=success)])


def evidence(result):
    return result['stage_outcomes'][0].get('approach_evidence')


def test_new_open_kept_separate_from_pose_failure():
    t=run(0, [(0, {'open': False}), (6, {'open': False}), (12, {'open': True, 'door_angle_rad': 0.28})])
    e=evidence(t)
    assert (e['pose_rule_success'], e['operation_tick'], e['evidence_status']) == (False, 12, 'observed')
    assert t['success'] is False
    timeout=next(x for x in t['events'] if x['kind']=='stage_unfinished')
    assert timeout['evidence']['approach_evidence']==e


def test_bag_grasp_but_not_lift_is_evidence_of_reach_not_stage_success():
    t=run(2, [(0, {'held': False, 'on_bar': True}), (6, {'held': True, 'on_bar': True})])
    assert evidence(t)['operation']=='bag_grasped'
    assert evidence(t)['operation_tick']==6
    assert t['success'] is False


def test_no_grasp_is_not_a_negative_reach_verdict():
    t=run(2, [(0, {'held': False}), (6, {'held': False})], success=True)
    assert evidence(t)['pose_rule_success'] is True
    assert evidence(t)['evidence_status']=='not_observed'
    assert evidence(t)['operation_tick'] is None


def test_inherited_open_or_unknown_grasp_not_counted():
    for t in (run(0, [(0, {'open': True}), (6, {'open': True})]),
              run(2, [(0, {'held': False, 'grasp_unknown': True}), (6, {'held': True})]),
              run(2, [(0, {'held': False}), (6, {'held': False, 'grasp_unknown': True})])):
        assert evidence(t)['evidence_status']=='unavailable'
        assert evidence(t)['operation_tick'] is None


def test_other_stage_not_relabeled():
    assert evidence(run(3, [(0, {'held': False}), (6, {'held': True})])) is None
