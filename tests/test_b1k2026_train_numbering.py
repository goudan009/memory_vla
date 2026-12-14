from benchmarks.b1k2026.train_numbering import (
    V00_NEXT_DISPLAY_NUMBER,
    V00_NEXT_PHYSICAL_NUMBER,
    mapping_manifest,
    project_run_identity,
    project_train_number,
)
from benchmarks.b1k2026.identity import parse_run_id, run_id


def test_v00_main_projection_keeps_physical_identity():
    projected = project_train_number("v00", 8)
    assert projected["physical_train_id"] == "train008"
    assert projected["display_train_id"] == "train001"
    assert projected["display_train_number"] == 1
    assert projected["numbering_view"] == "main"
    assert project_train_number("v00", 12)["display_train_number"] == 5


def test_v00_historical_and_future_numbering_are_contiguous():
    historical = project_train_number("v00", 6)
    assert historical["display_train_number"] is None
    assert historical["numbering_view"] == "historical"
    future = project_train_number("v00", V00_NEXT_PHYSICAL_NUMBER)
    assert future["display_train_number"] == V00_NEXT_DISPLAY_NUMBER
    assert future["physical_train_id"] == "train013"


def test_v01_v03_keep_one_and_v02_is_identity_guarded():
    assert project_train_number("v01", 1)["display_train_number"] == 1
    assert project_train_number("v03", 1)["display_train_number"] == 1
    v02 = project_train_number("v02", 1)
    assert v02["display_train_number"] == 1
    assert v02["numbering_view"] == "identity_guarded"
    assert "SHA" in v02["identity_note"]


def test_preflight_and_manifest_preserve_physical_run_id():
    parsed = parse_run_id(run_id(12) + "__preflight001")
    projected = project_run_identity(parsed)
    assert projected["display_train_label"] == "训练05 · preflight001"
    assert parsed["train_id"] == "train012"
    manifest = mapping_manifest()
    assert manifest["versions"]["v00"]["next_allocation"]["physical_train_number"] == 13
    assert manifest["versions"]["v00"]["next_allocation"]["display_train_number"] == 6
