import json
import math
import pytest
import torch

from benchmarks.b1k2026.evaluation.flexoelectric import Patch, sample_matrix, enabled


def test_patch_linear_and_units():
    p = Patch()
    assert p.response(0)["charge_c"] == 0
    assert p.response(1)["curvature_inv_m"] == pytest.approx(1.5)
    assert p.response(1)["charge_c"] == pytest.approx(7.5e-13, abs=1e-20)
    assert p.response(2)["charge_c"] == pytest.approx(2*p.response(1)["charge_c"], abs=1e-20)
    with pytest.raises(ValueError):
        p.response(float("nan"))
    with pytest.raises(ValueError):
        Patch(thickness_m=0)


def test_native_matrix_mapping_external_only_and_unknown():
    # Arbitrary row and column order, two independent patches, self contact.
    m = torch.zeros(3, 4, 3)
    m[1, 0] = torch.tensor([3., 4., 0.])
    m[1, 2] = torch.tensor([0., 0., 2.])
    m[1, 1] = torch.tensor([100., 0., 0.])  # self contact
    m[2, 0] = torch.tensor([0., 0., 1.])
    r = sample_matrix({"arm", "finger", "unreported"}, ["other", "arm", "finger"],
                      ["wall", "finger", "door", "arm"], m, set())
    assert r["channels"]["arm"]["charge_c"] == pytest.approx(Patch().response(7)["charge_c"], abs=1e-20)
    assert r["channels"]["finger"]["charge_c"] == pytest.approx(Patch().response(1)["charge_c"], abs=1e-20)
    assert r["unreported_links"] == ["unreported"]
    json.dumps(r, allow_nan=False)


def test_zero_cached_and_nonfinite():
    m = torch.zeros(3, 1, 3)
    m[2,0,0] = float("nan")
    r = sample_matrix({"idle", "sleep", "bad"}, ["idle","sleep","bad"], ["wall"],
                      m, {("sleep", "wall")})
    assert r["channels"]["idle"]["available"]
    assert r["channels"]["idle"]["charge_c"] == 0
    assert not r["channels"]["sleep"]["available"]
    assert not r["channels"]["bad"]["available"]
    json.dumps(r, allow_nan=False)


def test_no_reported_rows_and_opt_out(monkeypatch):
    assert not sample_matrix({"arm"}, ["other"], ["wall"], torch.zeros(1,1,3), set())["available"]
    monkeypatch.setenv("B1K_FLEXOELECTRIC", "0")
    assert not enabled()
    monkeypatch.setenv("B1K_FLEXOELECTRIC", "1")
    assert enabled()
