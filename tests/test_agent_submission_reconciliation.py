"""A rejected dispatch may retry only a verified absent pending identity."""
import ast
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest


def recorder(tmp_path):
    source = Path('workbench/api/server.py').read_text()
    handler = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'Handler')
    method = next(n for n in handler.body if isinstance(n, ast.FunctionDef) and n.name == '_record_agent_binding')
    namespace = dict(json=json, time=time, EVALUATION_ROOT=tmp_path / 'evaluation')
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<binding>', 'exec'), namespace)
    return namespace['_record_agent_binding'], tmp_path / 'outputs/workbench_agent_bindings/run.json'


def test_absent_pending_retry_preserves_attempt_then_receipt(tmp_path):
    record, path = recorder(tmp_path)
    binding = dict(run_id='run', version='v039', node='performance', notes='test')
    record(None, binding, 'a100')
    with pytest.raises(ValueError):
        record(None, binding, 'a100')
    record(None, binding, 'a100', verified_absent=True)
    record(None, binding, 'a100', value=dict(state='queued'))
    saved = json.loads(path.read_text())
    assert saved['status'] == 'submitted'
    assert saved['reconciled_submissions'][0]['status'] == 'submission_pending'
    with pytest.raises(ValueError):
        record(None, binding, 'a100', verified_absent=True)


def test_absence_cannot_reassign_pending_recipe_binding(tmp_path):
    record, path = recorder(tmp_path)
    binding = dict(run_id='run', version='v039', node='performance', notes='test')
    record(None, binding, 'a100')
    with pytest.raises(ValueError):
        record(None, dict(binding, notes='different'), 'a100', verified_absent=True)
    assert json.loads(path.read_text())['notes'] == 'test'
