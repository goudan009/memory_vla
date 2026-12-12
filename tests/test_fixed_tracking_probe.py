import ast
import math
from pathlib import Path

# Test the pure helpers without importing simulator or its native dependencies.
source = Path(__file__).resolve().parents[1] / 'benchmarks/b1k2026/simulation/single_arm_pilot.py'
tree = ast.parse(source.read_text())
ns = {'MODE': 'single_arm_pilot', 'SNAP_SHA': 'test'}
nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
         ('validate_request', 'fixed_tracking_summary')]
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), ns)

def test_fixed_tracking_contract():
    import pytest
    r = dict(kind='b1k2026_stage_restore', mode='single_arm_pilot',
             phase='fixed_tracking', gpu=0, seed=42, max_steps=120,
             snapshot_sha256='test', lock_mode='initial_non_right', attempt=1, notes='probe')
    ns['validate_request'](r)
    for extra in (dict(max_steps=121), dict(max_steps=15), dict(port=5586), dict(lock_mode='none')):
        with pytest.raises(ValueError):
            ns['validate_request'](dict(r, **extra))

def test_signed_error_and_tail():
    target = [math.radians(30)] * 7
    rows = [dict(pre=[math.radians(29)]*7, post=[math.radians(29.8)]*7)]*120
    result = ns['fixed_tracking_summary'](rows, target, {'control': 1/30})
    assert result['steps'] == 120
    assert math.isclose(result['left_arm']['J7']['post_mean_error_deg'], .2)
    assert math.isclose(result['left_arm']['J7']['pre_mean_error_deg'], 1)
    assert result['left_arm']['J7']['tail_range_deg'] == 0
