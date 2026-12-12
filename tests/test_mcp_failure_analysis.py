from workbench.mcp.failure_analysis import classify_error,classify_job

def test_runtime_failure_separate_from_episode_outcome():
    row={"state":"complete","metrics":{"episodes_valid":10,"episodes_total":10,"success_rate":0},
         "evaluation_runtime":[{"evaluator_returncode":-11},{"evaluator_returncode":-11}]}
    result=classify_job(row)
    assert result["category"]=="native_evaluator_sigsegv"
    assert result["native_state"]=="complete" and result["recorded_valid_episodes"]==10
    assert not result["scientific_validity_inferred"] and not result["automatic_retry"]

def test_decode_failure_and_uncertain_submission_not_replayed():
    r=classify_job({"state":"failed","log_tail":"FrameTimestampError","progress":{"step":355}})
    assert r["category"]=="video_timestamp_mismatch" and r["optimizer_step"]==355
    assert classify_error("submission_unknown")["category"]=="submission_uncertain"
    assert not classify_error("submission_unknown")["automatic_retry"]
    assert classify_job({"state":"running","progress":{"step":20}}) is None
