"""Evidence-based job and submission recovery classification; no retries."""
from __future__ import annotations

UNKNOWN_CODES={"submission_unknown","invalid_response","inventory_unavailable","workbench_unreachable"}
TERMINAL={"complete","completed","failed","cancelled","stopped","exited","interrupted"}

def classify_error(code):
    if code in ("submission_unknown","SUBMISSION_UNCONFIRMED","duplicate_in_progress"):
        return dict(category="submission_uncertain",next_action="observe_exact_request_and_job",automatic_retry=False)
    if code in ("SESSION_NOT_FOUND","session_not_found"):
        return dict(category="agent_session_missing",next_action="refresh_directory_and_review_replacement",automatic_retry=False)
    if code=="rollover_already_recorded":
        return dict(category="agent_successor_exists",next_action="observe_prior_rollover_without_redispatch",automatic_retry=False)
    if code in ("context_required","context_superseded","context_changed","context_scope_mismatch","context_unavailable","context_archived","context_provider_mismatch","context_model_unavailable","context_running_handoff"):
        return dict(category="agent_context_precondition",next_action="review_exact_session_context_before_dispatch",automatic_retry=False)
    if code in ("cloudcli_auth_expired","cloudcli_auth_unavailable","cloudcli_websocket_auth_failed"):
        return dict(category="agent_auth_or_connection",next_action="check_cloudcli_health_and_existing_authentication",automatic_retry=False)
    if code in ("inventory_unavailable","workbench_unreachable","invalid_response","cloudcli_invalid_response","cloudcli_invalid_websocket_frame"):
        return dict(category="observation_unavailable",next_action="refresh_inventory",automatic_retry=False)
    if code in ("preview_mismatch","maintenance_busy"):
        return dict(category="precondition_changed",next_action="refresh_preview_after_precondition",automatic_retry=False)
    if code in ("native_rejected","invalid_job_request","invalid_operation","job_not_unique"):
        return dict(category="request_rejected",next_action="inspect_native_validation",automatic_retry=False)
    return dict(category="unclassified",next_action="inspect_error_evidence",automatic_retry=False)

def classify_job(row):
    state=row.get("state")
    # Only explicit error fields and bounded registered logs, never infer
    # scientific success from worker state or replay a failed evaluation.
    metrics=row.get("metrics")
    metrics=metrics if isinstance(metrics,dict) else {}
    progress=row.get("progress")
    progress=progress if isinstance(progress,dict) else {}
    runtime=row.get("evaluation_runtime") or []
    codes=[p.get("evaluator_returncode") for p in runtime if isinstance(p,dict)]
    errors=str(row.get("error") or "")+"\n"+str(row.get("log_tail") or "")
    failures=[]
    if -11 in codes or row.get("failure_reason")=="native_evaluator_sigsegv":
        failures.append("native_evaluator_sigsegv")
    if "Fatal Python error: Segmentation fault" in errors and "_post_process_graph_tick" in errors:
        failures.append("isaac_syntheticdata_step_crash")
    if "FrameTimestampError" in errors:
        failures.append("video_timestamp_mismatch")
    if "CUDA out of memory" in errors or "OutOfMemoryError" in errors:
        failures.append("cuda_out_of_memory")
    if any(type(c) is int and c!=0 for c in codes) and not failures:
        failures.append("native_evaluator_nonzero_exit")
    if not failures and state in ("failed","interrupted"):
        failures.append("unclassified_terminal_failure")
    if not failures:
        return None
    valid=metrics.get("episodes_valid")
    total=metrics.get("episodes_total")
    result_state="records_present" if type(valid) is int and valid>0 else "not_established"
    return dict(category=failures[0],evidence=failures,native_state=state,worker_returncodes=codes,
                recorded_valid_episodes=valid,recorded_total_episodes=total,
                result_evidence=result_state,optimizer_step=progress.get("step"),
                next_action="inspect_recorded_episodes_and_exit_evidence" if result_state=="records_present" else "inspect_failure_before_new_submission",
                automatic_retry=False,scientific_validity_inferred=False)


def classify_queue_item(item, receipt):
    """Distinguish pre-submit failures from unknown/live/terminal receipts."""
    phase = receipt.get("error_phase")
    message = str(receipt.get("message") or item.get("message") or "")
    lower = message.lower()
    eid = receipt.get("evaluation_id") or item.get("evaluation_id")
    if item.get("manual_gate"):
        category, action = "manual_hold", "review_explicit_hold"
    elif receipt.get("state") == "submitted" and eid:
        category, action = "submitted_attempt", "inspect_exact_evaluation_terminal_records"
    elif phase in ("evaluation_start", "evaluation_receipt") and not eid:
        category, action = "submission_uncertain", "verify_no_worker_or_result_before_retry"
    elif "precondition false" in lower or "阶段缺少本机原生快照" in message:
        category, action = "stage_restore_precondition", "repair_or_select_verified_stage_snapshot"
    elif phase == "inference_start" and ("address already in use" in lower or "eaddrinuse" in lower or ("端口" in message and "占用" in message)):
        category, action = "inference_port_conflict", "inspect_retry_generation_and_available_ports"
    elif "checkpoint" in lower or "权重" in message:
        category, action = "checkpoint_identity_or_publication", "verify_published_checkpoint_identity"
    elif receipt.get("state") == "interrupted" or (item.get("pipeline_id") and not receipt):
        category, action = "receipt_unavailable", "inspect_exact_submission_receipt"
    elif phase in ("evaluation_prepare", "inference_prepare", "inference_start"):
        category, action = "pre_submit_rejected", "inspect_native_validation"
    else:
        category, action = "unclassified", "inspect_exact_attempt_and_existing_episode_records"
    return dict(category=category,next_action=action,evaluation_id=eid,
                error_phase=phase,message=message[:350],automatic_retry=False)


def evaluation_lifecycle_health(queue,pipeline,*,now):
    """Read-only evidence of the registered queue and reaper, not a retry engine."""
    from collections import Counter
    if not isinstance(queue,dict) or queue.get("available") is not True or not isinstance(pipeline,dict) or pipeline.get("available") is not True:
        return {"ok":False,"status":"error","state":"observation_unavailable","automatic_retry":False}
    counts=Counter()
    review=[]
    plans=queue.get("plans")
    jobs=pipeline.get("jobs")
    if not isinstance(plans,list) or not isinstance(jobs,list):
        return {"ok":False,"status":"error","state":"invalid_inventory","automatic_retry":False}
    by_id={j["id"]:j for j in jobs if isinstance(j,dict) and j.get("id")}
    for plan in plans:
        items=plan.get("items") if isinstance(plan,dict) else None
        if not isinstance(items,dict):
            counts["invalid_plan"]+=1
            continue
        for item in items.values():
            if not isinstance(item,dict):
                counts["invalid_item"]+=1
                continue
            state=str(item.get("state") or "unknown")
            counts[state]+=1
            if state in ("failed","review","unknown","interrupted"):
                receipt=by_id.get(item.get("pipeline_id"),{})
                review.append({"plan_id":plan.get("id"),"run":plan.get("run"),"step":item.get("step"),
                               "state":state,"pipeline_id":item.get("pipeline_id"),
                               **classify_queue_item(item,receipt)})
    reaper=pipeline.get("reaper_health") or {}
    checks=reaper.get("checks") or {}
    reaper_rows=[]
    for name,check in checks.items():
        if not isinstance(check,dict):
            continue
        sampled=check.get("checked_at")
        age=max(0,now-sampled) if type(sampled) in (int,float) else None
        state="error" if check.get("state")=="error" else "stale" if age is None or age>120 else "checked"
        reaper_rows.append({"name":name,"state":state,"age_seconds":round(age,1) if age is not None else None,
                            "error":check.get("error")})
    releases=[{"pipeline_id":j.get("id"),"state":j.get("state"),"release_state":j.get("service_release_state"),
               "error":j.get("service_release_error")} for j in jobs if isinstance(j,dict) and
              j.get("service_release_error") and j.get("service_released") is not True]
    healthy=(not queue.get("last_error") and bool(reaper_rows) and all(c["state"]=="checked" for c in reaper_rows))
    return {"ok":healthy,"status":"ok" if healthy else "partial","state":"observed",
            "plan_count":len(plans),"item_counts":dict(counts),"queue_error":queue.get("last_error"),
            "reaper_checks":reaper_rows,"review_items":review[:50],"review_total":len(review),
            "review_categories":dict(Counter(r["category"] for r in review)),
            "unresolved_release_errors":releases[:50],"unresolved_release_error_total":len(releases),
            "automatic_retry":False,
            "note":"Waiting checkpoint is not failure. Historical review items do not block independent work; no scientific validity or retry authority is inferred."}
