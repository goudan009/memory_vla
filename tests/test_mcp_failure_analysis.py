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


def test_failed_training_with_metric_rows_is_classified_without_get_error():
    row={
        "state":"failed",
        "metrics":[{"step":10000,"loss":0.05}],
        "progress":[{"step":10000}],
        "error":"saved relative quantile bounds differ from train-only reference",
    }
    result=classify_job(row)
    assert result["category"]=="unclassified_terminal_failure"
    assert result["recorded_valid_episodes"] is None
    assert result["optimizer_step"] is None
    assert not result["automatic_retry"]


def test_health_requires_ports_and_real_unit_readiness():
    from workbench.mcp.operations import assess_service_health
    def unit(name):
        return {"unit":name,"query_ok":True,"LoadState":"loaded","ActiveState":"active","SubState":"running","Restart":"on-failure"}
    units=[unit("memory-vla-web-8765.service"),unit("memory-vla-mcp.service")]
    assert assess_service_health(units,{"8765":True,"8767":True})["ok"]
    result=assess_service_health(units,{"8765":False,"8767":True})
    assert result["status"]=="partial" and not result["ok"]
    assert result["checks"][0]["state"]=="port_unreachable"
    units[0]["ActiveState"]="failed"
    result=assess_service_health(units,{"8765":True,"8767":True})
    assert result["checks"][0]["state"]=="unit_not_running"
    assert classify_error("SESSION_NOT_FOUND")["category"]=="agent_session_missing"


def test_evaluation_lifecycle_health_distinguishes_wait_and_stale_reaper():
    from workbench.mcp.failure_analysis import evaluation_lifecycle_health
    queue={"available":True,"plans":[{"id":"p","run":"r","items":{"100":{"step":100,"state":"waiting_checkpoint"},"200":{"step":200,"state":"review"}}}]}
    pipeline={"available":True,"jobs":[],"reaper_health":{"checks":{"pipeline":{"state":"checked","checked_at":1000}}}}
    ok=evaluation_lifecycle_health(queue,pipeline,now=1020)
    assert ok["ok"] and ok["item_counts"]["waiting_checkpoint"]==1 and ok["review_total"]==1
    stale=evaluation_lifecycle_health(queue,pipeline,now=1201)
    assert stale["status"]=="partial" and stale["reaper_checks"][0]["state"]=="stale"
    assert not stale["automatic_retry"]
    assert not evaluation_lifecycle_health({},pipeline,now=1020)["ok"]


def test_queue_categories_are_bound_to_exact_receipt():
    from workbench.mcp.failure_analysis import classify_queue_item
    item={"pipeline_id":"p","state":"review"}
    assert classify_queue_item(item,{"state":"submitted","evaluation_id":"e"})["category"]=="submitted_attempt"
    assert classify_queue_item(item,{"state":"failed","error_phase":"evaluation_prepare","message":"capture initial precondition false"})["category"]=="stage_restore_precondition"
    assert classify_queue_item(item,{"state":"failed","error_phase":"evaluation_receipt"})["category"]=="submission_uncertain"
    assert classify_queue_item(item,{})["category"]=="receipt_unavailable"
    assert not classify_queue_item(item,{})["automatic_retry"]
