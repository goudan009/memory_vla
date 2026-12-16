"""Standalone CPU smoke; no pytest bootstrap dependency."""
import json
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from benchmarks.b1k2026.evaluation.flexoelectric import Patch, sample_matrix

p = Patch()
assert p.response(0)["charge_c"] == 0
assert math.isclose(p.response(1)["charge_c"], 7.5e-13, rel_tol=1e-8)
assert math.isclose(p.response(2)["charge_c"], 1.5e-12, rel_tol=1e-8)
m = torch.zeros(4, 3, 3)
m[1, 0] = torch.tensor([3., 4., 0.])
m[1, 1] = torch.tensor([100., 0., 0.])
m[1, 2] = torch.tensor([0., 0., 2.])
m[3, 0, 0] = float("nan")
r = sample_matrix({"idle","arm","sleep","bad","missing"}, ["idle","arm","sleep","bad"],
                  ["wall","arm","door"], m, {("sleep","wall")})
assert math.isclose(r["channels"]["arm"]["charge_c"], p.response(7)["charge_c"], rel_tol=1e-8)
assert r["channels"]["idle"]["charge_c"] == 0
assert not r["channels"]["sleep"]["available"]
assert not r["channels"]["bad"]["available"]
assert r["unreported_links"] == ["missing"]
json.dumps(r, allow_nan=False)
assert not sample_matrix({"arm"}, ["idle"], ["wall"], torch.zeros(1,1,3), set())["available"]
print("PASS: flexoelectric formula, external load mapping, missing and sleeping contacts, JSON")
