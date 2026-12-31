import pytest

from benchmarks.b1k2026.inference.execution_summary import summarize_execution_evidence


GROUPS = {
    "base": "MODEL",
    "torso": "MODEL",
    "left_arm": "MODEL",
    "left_gripper": "MODEL",
    "right_arm": "MODEL",
    "right_gripper": "MODEL",
}


def _action_mux_rows(count=33, first_tick=101):
    server, applied, common = [], [], []
    for i in range(count):
        before = [0.0] * 23
        after = before.copy()
        if i == 3:
            before[20] = 1.10
            after[20] = 1.0471980224354958
        tick = first_tick + i
        server.append(dict(tick=tick, connection_id="conn-a", a_vla=before,
                           a_final=after, source=GROUPS))
        applied.append(dict(event="action_mux_applied", tick=tick,
                            control_tick=i + 1, connection_id="conn-a",
                            applied_action=after, measured_q_actual=[0.0] * 61))
        common.append(dict(event="step", tick=i + 1, action=after,
                           joint_positions=[0.0] * 28))
    return server, applied, common


def test_action_mux_summary_aligns_33_ticks_and_attributes_clamp():
    server, applied, common = _action_mux_rows()
    summary = summarize_execution_evidence(
        "episode-33", control_mode="temporal_ensemble", execution_steps=1,
        action_mux_server=server, action_mux_applied=applied, common_motion=common,
    )
    assert summary["status"] == "complete"
    assert summary["actions"]["acknowledged_control_steps"] == 33
    assert summary["actions"]["unacknowledged_request_count"] is None
    assert summary["actions"]["applied_common_mismatches"] == 0
    assert summary["position"]["denominator"] == 33
    assert summary["position"]["changed_ticks"] == 1
    assert summary["position"]["gt_0_1_deg_ticks"] == 1
    j6 = summary["position"]["by_joint"]["right_arm_joint6"]
    assert j6["changed_ticks"] == 1
    assert j6["safety_clamp_ticks"] == 1
    assert summary["prediction"]["pre_te_or_full_chunk_action"] == "unknown"
    assert summary["prediction"]["native_action_before_mux_safety"] == "recorded"
    assert summary["replanning"]["count"] is None


def test_stage_k16_33_ticks_has_two_full_chunks_and_one_step_tail():
    rows = []
    for i in range(33):
        action = [0.0] * 23
        rows.append(dict(
            event="stage_chunk_applied", connection_id="conn-stage", epoch=1,
            tick=i + 1, control_tick=i + 1, chunk_index=i % 16,
            execution_steps=16, dispatch_status="client_application_acknowledged",
            a_final=action, a_applied=action,
        ))
    summary = summarize_execution_evidence(
        "episode-stage", control_mode="receding_horizon", execution_steps=16,
        stage_chunk_applied=rows,
    )
    assert summary["status"] == "complete"
    assert summary["actions"]["acknowledged_control_steps"] == 33
    assert summary["replanning"] == dict(count=3, chunk_lengths=[16, 16, 1],
                                          effective_steps=16)
    assert summary["position"]["changed_ticks"] is None
    assert summary["position"]["status"] == "unknown_pre_safety_action_not_recorded"


def test_stage_k16_summary_is_episode_scoped_across_reset_epochs():
    def rows(epoch, first_tick):
        return [dict(event="stage_chunk_applied", connection_id="conn-stage",
                     epoch=epoch, tick=first_tick, control_tick=1, chunk_index=0,
                     execution_steps=16, dispatch_status="client_application_acknowledged",
                     a_final=[0.0] * 23, a_applied=[0.0] * 23)]

    first = summarize_execution_evidence(
        "episode-a", control_mode="receding_horizon", execution_steps=16,
        stage_chunk_applied=rows(1, 1),
    )
    second = summarize_execution_evidence(
        "episode-b", control_mode="receding_horizon", execution_steps=16,
        stage_chunk_applied=rows(2, 34),
    )
    assert first["replanning"]["count"] == second["replanning"]["count"] == 1
    assert first["identity"]["epoch"] == 1
    assert second["identity"]["epoch"] == 2


def test_missing_actions_and_stage_sequence_gaps_are_unknown_not_zero():
    server, applied, common = _action_mux_rows(3, 1)
    server[1]["a_vla"] = None
    incomplete = summarize_execution_evidence(
        "episode-missing", control_mode="temporal_ensemble", execution_steps=1,
        expected_control_steps=3, action_mux_server=server,
        action_mux_applied=applied, common_motion=common,
    )
    assert incomplete["status"] == "incomplete"
    assert incomplete["position"]["changed_ticks"] is None
    assert incomplete["position"]["denominator"] == 3
    assert incomplete["position"]["observed_ticks"] == 2

    rows = [dict(event="stage_chunk_applied", connection_id="c", epoch=1,
                 tick=i + 1, control_tick=i + 1, chunk_index=i % 16,
                 execution_steps=16, dispatch_status="client_application_acknowledged",
                 a_final=[0.0] * 23, a_applied=[0.0] * 23)
            for i in range(33)]
    del rows[16]
    broken = summarize_execution_evidence(
        "episode-gap", control_mode="receding_horizon", execution_steps=16,
        expected_control_steps=33, stage_chunk_applied=rows,
    )
    assert broken["status"] == "incomplete"
    assert broken["actions"]["acknowledged_control_steps"] is None
    assert broken["replanning"]["count"] is None


def test_action_application_comparison_ignores_float_roundtrip_noise_only():
    server, applied, common = _action_mux_rows(2, 1)
    applied[0]["applied_action"] = list(applied[0]["applied_action"])
    applied[0]["applied_action"][3] += 1e-8
    common[0]["action"] = applied[0]["applied_action"].copy()
    noisy_roundtrip = summarize_execution_evidence(
        "episode-roundtrip", control_mode="temporal_ensemble", execution_steps=1,
        action_mux_server=server, action_mux_applied=applied, common_motion=common,
    )
    assert noisy_roundtrip["actions"]["server_applied_action_mismatch_ticks"] == 0
    assert noisy_roundtrip["actions"]["applied_common_mismatches"] == 0

    applied[1]["applied_action"] = list(applied[1]["applied_action"])
    applied[1]["applied_action"][3] += 1e-4
    common[1]["action"] = applied[1]["applied_action"].copy()
    real_mismatch = summarize_execution_evidence(
        "episode-real-mismatch", control_mode="temporal_ensemble", execution_steps=1,
        action_mux_server=server, action_mux_applied=applied, common_motion=common,
    )
    assert real_mismatch["actions"]["server_applied_action_mismatch_ticks"] == 1


def test_stage_k16_marks_out_of_order_receipts_incomplete_and_rejects_other_lengths():
    rows = [dict(event="stage_chunk_applied", connection_id="c", epoch=1,
                 tick=i + 1, control_tick=i + 1, chunk_index=i % 16,
                 execution_steps=16, dispatch_status="client_application_acknowledged",
                 a_final=[0.0] * 23, a_applied=[0.0] * 23)
            for i in range(2)]
    out_of_order = summarize_execution_evidence(
        "episode-order", control_mode="receding_horizon", execution_steps=16,
        stage_chunk_applied=list(reversed(rows)),
    )
    assert out_of_order["status"] == "incomplete"
    assert out_of_order["replanning"]["count"] is None
    with pytest.raises(ValueError, match="K16"):
        summarize_execution_evidence(
            "episode-length", control_mode="receding_horizon", execution_steps=8,
            stage_chunk_applied=rows,
        )
