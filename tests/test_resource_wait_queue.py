"""CPU-only proof of persistent A3 capacity waits and native dispatch fencing."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from workbench.experiments.submissions import PreDispatchResourceWait
from workbench.jobs.resource_wait_queue import ResourceQueueRejected, ResourceWaitQueue


A = "issue76-a3-wait-a"
B = "issue76-a3-wait-b"
NATIVE = "20261220-215156-a472c268"
OTHER = "20261220-215218-83745058"
DIGEST = "a"*64


def request(**changes):
    return dict(dict(kind="b1k2026_stage_restore", mode="task40_load_readback_v1",
        gpu=0, notes="fixed mass comparison", episode=8180, seed=42, max_steps=1400,
        phase="mass_only", mass_scale=.5, pair=1, positive_job="20261220-213043-25869028",
        positive_sha256="b"*64, allow_a3_concurrency=True), **changes)


def test_exact_intent_and_request_id_survive_reopen(tmp_path):
    path=tmp_path/"state.sqlite3"
    q=ResourceWaitQueue(path)
    assert q.get(A) is None and q.list() == []
    assert q.enqueue(A,request(),DIGEST)["state"] == "waiting"
    second=ResourceWaitQueue(path)
    assert second.get(A)["request"] == request()
    assert second.enqueue(B,dict(reversed(list(request().items()))),DIGEST)["request_id"] == A
    with pytest.raises(ValueError,match="different intent"):
        second.enqueue(A,request(pair=2),DIGEST)
    with pytest.raises(ValueError,match="frozen preview"):
        second.enqueue(B,request(),"c"*64)


def test_capacity_wait_does_not_block_another_gpu_or_change_request_id(tmp_path):
    now=[100.0]
    path=tmp_path/"state.sqlite3"
    q=ResourceWaitQueue(path,clock=lambda:now[0])
    q.enqueue(A,request(),DIGEST)
    q.enqueue(B,request(gpu=1),DIGEST)
    observed=[]
    def dispatch(row):
        observed.append((row["request_id"],row["fingerprint"]))
        if row["request_id"]==A and row["attempts"]==1:
            raise PreDispatchResourceWait("not enough GPU memory")
        return {"ok":True,"job_id":NATIVE if row["request_id"]==A else OTHER}
    rows=q.tick(dispatch)
    assert [row["state"] for row in rows]==["waiting","submitted"]
    assert q.get(A)["error_code"]=="gpu_capacity"
    assert q.get(A)["not_before"]>now[0]
    assert q.get(B)["native_id"]==OTHER
    assert observed==[(A,DIGEST),(B,DIGEST)]
    now[0]=500.0
    row=ResourceWaitQueue(path,clock=lambda:now[0]).tick(dispatch)[0]
    assert (row["state"],row["native_id"],row["attempts"])==("submitted",NATIVE,2)
    assert observed[-1]==(A,DIGEST)


@pytest.mark.parametrize(("reason", "retry", "public_code", "delay"), [
    ("formal_evaluation_reserved", 42, "formal_evaluation_reserved", 42),
    ("maintenance", 1, "maintenance", 1),
    ("gpu_capacity", 300, "gpu_capacity", 300),
    ("internal details not for persistence", -1, "gpu_capacity", 10),
    (["unhashable"], True, "gpu_capacity", 10),
])
def test_resource_wait_records_only_safe_reason_and_bounded_retry(
    tmp_path, reason, retry, public_code, delay,
):
    now = [100.0]
    path = tmp_path / "state.sqlite3"
    q = ResourceWaitQueue(path, clock=lambda: now[0])
    q.enqueue(A, request(), DIGEST)

    def wait(_):
        exc = PreDispatchResourceWait("internal details not for persistence")
        exc.reason = reason
        exc.retry_after_seconds = retry
        raise exc

    row = q.tick(wait)[0]
    assert (row["state"], row["error_code"], row["not_before"]) == (
        "waiting", public_code, 100.0 + delay,
    )
    assert "internal details not for persistence" not in str(q.get(A))
    now[0] += delay - 0.5
    assert q.tick(lambda _: pytest.fail("should not retry before due")) == []
    now[0] += 0.5
    assert q.tick(lambda _: NATIVE)[0]["native_id"] == NATIVE


def test_unknown_or_missing_native_receipt_never_replays(tmp_path):
    path=tmp_path/"state.sqlite3"
    q=ResourceWaitQueue(path)
    q.enqueue(A,request(),DIGEST)
    q.enqueue(B,request(pair=2),DIGEST)
    def dispatch(row):
        if row["request_id"]==A:
            raise RuntimeError("unexpected transport detail that must not be stored")
        return {"ok":False,"job_id":OTHER}
    assert [row["state"] for row in q.tick(dispatch)]==["reconciliation_required"]*2
    new=ResourceWaitQueue(path)
    def unexpected(_):
        pytest.fail("a possibly dispatched launch cannot be replayed")
    assert new.tick(unexpected)==[]
    assert new.get(A)["error_code"]=="dispatch_unconfirmed"
    assert new.get(B)["error_code"]=="native_receipt_unconfirmed"
    assert "transport detail" not in str(new.list())
    assert all(row["native_id"] is None for row in new.list())


def test_cancel_only_unclaimed_waiting_intent(tmp_path):
    q=ResourceWaitQueue(tmp_path/"state.sqlite3")
    q.enqueue(A,request(),DIGEST)
    q.enqueue(B,request(pair=2),DIGEST)
    assert q.cancel(A)["state"]=="cancelled"
    assert q.cancel(A)["state"]=="cancelled"
    assert q.tick(lambda row: OTHER)[0]["request_id"]==B
    with pytest.raises(ValueError,match="only a waiting"):
        q.cancel(B)
    assert q.get(B)["native_id"]==OTHER


def test_crash_claim_goes_to_reconciliation_not_waiting(tmp_path):
    now=[100.0]
    path=tmp_path/"state.sqlite3"
    q=ResourceWaitQueue(path,clock=lambda:now[0])
    q.enqueue(A,request(),DIGEST)
    token,row=q._claim()
    assert row["state"]=="dispatching"
    now[0]=500.0
    replacement=ResourceWaitQueue(path,clock=lambda:now[0])
    assert replacement.tick(lambda _: pytest.fail("an expired claim is not dispatchable"))==[]
    failed=replacement.get(A)
    assert (failed["state"],failed["error_code"])==("reconciliation_required","unfinished_dispatch")
    # If the original claimant finally receives a verifiable exact receipt it
    # may reconcile, without calling the native launcher for a second time.
    assert q._finish(A,token,"submitted",native_id=NATIVE)["native_id"]==NATIVE


def test_concurrent_tick_claims_once_and_does_not_hold_database_lock(tmp_path):
    path=tmp_path/"state.sqlite3"
    q=ResourceWaitQueue(path)
    q.enqueue(A,request(),DIGEST)
    started,release=Event(),Event()
    def launch(row):
        assert row["request_id"]==A
        started.set()
        assert release.wait(10)
        return NATIVE
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(q.tick,launch)
        assert started.wait(10)
        try:
            other=ResourceWaitQueue(path)
            assert other.get(A)["state"]=="dispatching"
            assert other.tick(lambda _: pytest.fail("a live claim was launched twice"))==[]
        finally:
            release.set()
        assert future.result(timeout=10)[0]["native_id"]==NATIVE


def test_typed_other_rejection_is_terminal_not_retryable(tmp_path):
    q=ResourceWaitQueue(tmp_path/"state.sqlite3")
    q.enqueue(A,request(),DIGEST)
    def bad(row):
        assert row["fingerprint"]==DIGEST
        raise ResourceQueueRejected("frozen source changed")
    failed=q.tick(bad)[0]
    assert (failed["state"],failed["error_code"])==("failed","pre_dispatch_rejected")
    assert q.tick(lambda _: pytest.fail("a different frozen source requires new intent"))==[]


def test_only_typed_approved_native_intent_is_persisted(tmp_path):
    q=ResourceWaitQueue(tmp_path/"state.sqlite3")
    for bad in (request(allow_a3_concurrency=False),request(allow_a3_concurrency=1),
                request(phase="readback_only"),request(device="local"),request(path="/tmp")):
        with pytest.raises(ValueError):
            q.enqueue(A,bad,DIGEST)
    with pytest.raises(ValueError):
        q.enqueue(A,request(),"not-a-fingerprint")
    assert q.list()==[]


def test_same_db_keeps_native_dispatch_fence_and_wait_intent_separate(tmp_path):
    from workbench.experiments.submissions import SubmissionRegister
    path=tmp_path/"state.sqlite3"
    now=[100.]
    queue=ResourceWaitQueue(path,clock=lambda:now[0])
    native=SubmissionRegister(path)
    queue.enqueue(A,request(),DIGEST)
    launch_attempts=[]
    def exact_registered_launch(item):
        def launch():
            launch_attempts.append(item["request_id"])
            if len(launch_attempts)==1:
                raise PreDispatchResourceWait("known capacity veto before native creation")
            return {"job":{"id":NATIVE}}
        result=native.submit("benchmark","benchmark:"+item["request_id"],item["request"],launch,
                             native_identity=lambda receipt:{"id":receipt["job"]["id"]})
        return {"job_id":result["job"]["id"]}
    assert queue.tick(exact_registered_launch)[0]["state"]=="waiting"
    now[0]=500.
    result=queue.tick(exact_registered_launch)[0]
    assert (result["state"],result["native_id"],launch_attempts)==("submitted",NATIVE,[A,A])
    assert queue.tick(lambda _:pytest.fail("confirmed dispatch was repeated"))==[]
