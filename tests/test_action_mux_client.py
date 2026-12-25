import json
from types import SimpleNamespace

import pytest

from benchmarks.b1k2026.evaluation.action_mux_client import (
    ActionMuxApplyJournal,
    align_action_mux_records,
    append_action_mux_applied,
)


def wire(tick=1, connection="c1"):
    return {
        "connection_id": connection,
        "tick": tick,
        "a_vla": [float(tick)] * 23,
        "a_final": [float(tick)] * 23,
        "q_actual": [0.0] * 61,
        "source": {"base": "MODEL"},
        "rule_reason": None,
        "clear_te": False,
    }


def test_apply_journal_does_not_advance_until_explicit_application_commit():
    journal = ActionMuxApplyJournal()
    first = journal.receive(wire())
    assert first["tick"] == 1
    with pytest.raises(ValueError, match="no successful environment application"):
        journal.receive(wire(2))
    journal.commit_applied("c1", 1)
    assert journal.receive(wire(2))["tick"] == 2


@pytest.mark.parametrize("bad_tick", [0, 2])
def test_apply_journal_rejects_first_tick_gap_and_invalid_tick(bad_tick):
    with pytest.raises(ValueError, match="tick"):
        ActionMuxApplyJournal().receive(wire(bad_tick))


def test_alignment_matches_exact_order_and_rejects_missing_or_reordered_ticks():
    server = [wire(4), wire(5)]
    applied = [dict(wire(4), applied_tick=4), dict(wire(5), applied_tick=5)]
    assert len(align_action_mux_records(server, applied)) == 2
    with pytest.raises(ValueError, match="count mismatch"):
        align_action_mux_records(server, applied[:1])
    with pytest.raises(ValueError, match="missing or out of order"):
        align_action_mux_records(server, [applied[1], applied[0]])


@pytest.mark.parametrize("mismatch", [None, {"max_arm_err_deg": 2.0}])
def test_alignment_rejects_rule_detail_drift(mismatch):
    detail = {"max_arm_err_deg": 4.0, "err_group": "left_arm",
              "stall_counter": 15, "unload_state": "UNLOADING",
              "unload_ticks": 1, "cooldown_ticks": 0}
    server = dict(wire(), rule_detail=detail)
    applied = dict(server, applied_tick=1)
    assert align_action_mux_records([server], [applied])[0]["applied"]["rule_detail"] == detail
    applied["rule_detail"] = mismatch
    with pytest.raises(ValueError, match="rule_detail"):
        align_action_mux_records([server], [applied])


def test_append_receipt_keeps_wire_and_measured_state_distinct(tmp_path):
    path = tmp_path / "action_mux_applied.jsonl"
    row = append_action_mux_applied(path, wire(), monotonic_ns=100,
        measured_q_actual=[0.5] * 61, measured_at_monotonic_ns=101,
        control_tick=8, applied_action=[1.0] * 23)
    saved = json.loads(path.read_text())
    assert row == saved
    assert saved["q_actual"] == [0.0] * 61
    assert saved["measured_q_actual"] == [0.5] * 61
    assert saved["applied_tick"] == saved["tick"] == 1
    assert saved["control_tick"] == 8


def test_interrupted_stage_attempt_preserves_receipts_without_mixing_new_ticks(tmp_path):
    from benchmarks.b1k2026.evaluation.action_mux_client import archive_action_mux_attempt
    for folder in ('action_mux_applied', 'action_mux_server'):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / 'unit.jsonl').write_text(folder + '\n')
        (tmp_path / folder / 'other.jsonl').write_text('other\n')
    archive_action_mux_attempt(tmp_path, 'unit')
    archived = list((tmp_path / 'interrupted').glob('*.jsonl'))
    assert len(archived) == 2
    assert {path.read_text() for path in archived} == {'action_mux_applied\n', 'action_mux_server\n'}
    for folder in ('action_mux_applied', 'action_mux_server'):
        assert not (tmp_path / folder / 'unit.jsonl').exists()
        assert (tmp_path / folder / 'other.jsonl').read_text() == 'other\n'


def test_evaluator_writes_only_after_native_apply_returns(tmp_path):
    import torch
    from benchmarks.b1k2026.evaluation.evaluator import configure_recording

    class Robot:
        base_footprint_link = SimpleNamespace(mass=250.)
        sensors = {'head_camera': SimpleNamespace(horizontal_aperture=40.)}

        def get_proprioception(self):
            return torch.full((61,), 0.25), {}

    class Evaluator:
        def __init__(self, fail=False):
            state = SimpleNamespace(instance_id=701, env_accessor=SimpleNamespace(robot=Robot()), metrics=[])
            self.instance_eval_states = [state]
            self.policy = SimpleNamespace(policy=SimpleNamespace(_action_mux_apply_journal=ActionMuxApplyJournal()))
            self._workbench_rollout = 0
            self.robot_camera_names = {'head': 'robot::head_camera'}
            self.fail = fail

        def run(self, *args, **kwargs):
            return None

        def _write_video(self, state):
            return None

        def _apply_actions(self, actions, active_env_indices):
            if self.fail:
                raise RuntimeError("native env.step failed")
            return "step-completed"

    configure_recording(Evaluator, steps_per_frame=1, seed=0, seed_stride=1,
                        seed_everything=lambda _: None, output=tmp_path)
    evaluator = Evaluator()
    pending = evaluator.policy.policy._action_mux_apply_journal
    pending.receive(wire())
    result = evaluator._apply_actions(torch.ones((1, 23)), [0])
    assert result == "step-completed"
    record_path = tmp_path / "action_mux_applied" / "701_r0.jsonl"
    row = json.loads(record_path.read_text())
    assert row["applied_tick"] == 1
    assert row["left_gripper_opening"] == [0.25, 0.25]
    assert row["right_gripper_opening"] == [0.25, 0.25]
    assert pending.pending is None
    settings = json.loads((tmp_path / 'robot_eval_settings.json').read_text())
    assert settings['base_footprint_link_mass'] == 250.
    assert settings['head_horizontal_aperture'] == 40.

    failed = Evaluator(fail=True)
    pending_failed = failed.policy.policy._action_mux_apply_journal
    pending_failed.receive(wire())
    with pytest.raises(RuntimeError, match="env.step failed"):
        failed._apply_actions(torch.ones((1, 23)), [0])
    assert pending_failed.pending is not None
    assert not record_path.exists() or len(record_path.read_text().splitlines()) == 1


@pytest.mark.parametrize('mass,aperture', [(249., 40.), (250., 20.995)])
def test_enabled_settings_receipt_rejects_changed_native_physics(tmp_path, mass, aperture):
    from benchmarks.b1k2026.evaluation.evaluator import record_action_mux_robot_settings
    robot = SimpleNamespace(base_footprint_link=SimpleNamespace(mass=mass),
                            sensors={'head': SimpleNamespace(horizontal_aperture=aperture)})
    evaluator = SimpleNamespace(robot_camera_names={'head': 'robot::head'})
    with pytest.raises(RuntimeError, match='40mm/250kg'):
        record_action_mux_robot_settings(evaluator, robot, tmp_path)
    assert not (tmp_path / 'robot_eval_settings.json').exists()


def test_failed_server_confirmation_keeps_client_application_and_pending_tick(tmp_path):
    import torch
    from benchmarks.b1k2026.evaluation.evaluator import confirm_action_mux_application
    journal = ActionMuxApplyJournal()
    pending = journal.receive(wire())

    def fail(_):
        raise ConnectionError('receipt transport failed')

    client = SimpleNamespace(_action_mux_apply_journal=journal,
        _server_metadata={'action_mux_application_ack_required': True},
        _ws=SimpleNamespace(confirm_applied=fail))
    evaluator = SimpleNamespace(policy=SimpleNamespace(policy=client))
    robot = SimpleNamespace(get_proprioception=lambda: (torch.zeros(61), {}))
    with pytest.raises(ConnectionError, match='receipt transport failed'):
        confirm_action_mux_application(evaluator, pending, torch.ones(23), robot,
                                       tmp_path, 'unit', 1)
    assert (tmp_path / 'action_mux_applied/unit.jsonl').is_file()
    assert not (tmp_path / 'action_mux_server/unit.jsonl').exists()
    assert journal.pending == pending


@pytest.mark.parametrize('failure', [False, True])
def test_stage_application_boundary_commits_only_successful_native_step(tmp_path, failure):
    import torch
    from benchmarks.b1k2026.evaluation.stage_native import install_stage_action_mux_receipts
    journal = ActionMuxApplyJournal()
    pending = journal.receive(wire())
    server_row = dict(pending, clear_te_status='not_requested')
    client = SimpleNamespace(_action_mux_apply_journal=journal,
        _server_metadata={'action_mux_application_ack_required': True},
        _ws=SimpleNamespace(confirm_applied=lambda _: server_row))
    calls = []

    def native_apply(actions, indices):
        calls.append((actions, indices))
        assert not (tmp_path / 'action_mux_applied').exists()
        if failure:
            raise RuntimeError('native stage step failed')
        return 'native-complete'

    evaluator = SimpleNamespace(policy=SimpleNamespace(policy=client), _apply_actions=native_apply)
    robot = SimpleNamespace(get_proprioception=lambda: (torch.full((61,), .75), {}))
    unit = {'unit_id': 'stage', 'attempt_artifact_id': 'stage-retry002'}
    install_stage_action_mux_receipts(evaluator, robot, tmp_path, lambda: unit, lambda: 17)
    if failure:
        with pytest.raises(RuntimeError, match='native stage step failed'):
            evaluator._apply_actions(torch.ones(1, 23), [0])
        assert journal.pending == pending
        assert not (tmp_path / 'action_mux_applied').exists()
        return
    assert evaluator._apply_actions(torch.ones(1, 23), [0]) == 'native-complete'
    applied = json.loads((tmp_path / 'action_mux_applied/stage-retry002.jsonl').read_text())
    committed = json.loads((tmp_path / 'action_mux_server/stage-retry002.jsonl').read_text())
    assert applied['control_tick'] == 18
    assert applied['measured_q_actual'] == [.75] * 61
    assert committed == server_row
    assert journal.pending is None
    assert len(calls) == 1
