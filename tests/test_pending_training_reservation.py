import json
from benchmarks.b1k2026.identity import allocate_train_number, preflight_id

def test_pending_reservation_is_not_its_own_collision(tmp_path):
    root = tmp_path / "project/Output/B1k2026/v0/v01"
    (root / "train001").mkdir(parents=True)
    meta = tmp_path / "metadata"
    bindings = meta / "outputs/workbench_agent_bindings"
    bindings.mkdir(parents=True)
    run = preflight_id(2, 1, "v01")
    request = dict(run_id=run, initiator="agent", notes="same recipe")
    receipt = dict(run_id=run, notes=request["notes"], device="a100",
                   status="submission_pending")
    path = bindings / (run + ".json")
    def write():
        path.write_text(json.dumps(receipt))
    def allocate(req=None, device="a100"):
        return allocate_train_number(root, identity_root=meta,
                                     pending_request=req, device=device)
    write()
    assert allocate() == 3
    assert allocate(request) == 2
    assert allocate(dict(request, notes="different")) == 3
    assert allocate(dict(request, initiator="user")) == 3
    assert allocate(request, "local") == 3
    receipt["status"] = "submitted"
    write()
    assert allocate(request) == 3
    receipt["status"] = "submission_pending"
    write()
    (root / "train002").mkdir()
    assert allocate(request) == 3
