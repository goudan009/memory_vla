"""Evaluator optional instrumentation must not depend on Isaac's coverage API."""
import builtins
import sys
from types import SimpleNamespace

import pytest

from benchmarks.b1k2026.evaluation.evaluator import preload_numba


@pytest.mark.parametrize('loaded', [False, True])
def test_numba_preload_disables_only_optional_coverage_and_restores_import_state(monkeypatch, loaded):
    original = SimpleNamespace()
    if loaded:
        monkeypatch.setitem(sys.modules, 'coverage', original)
    else:
        monkeypatch.delitem(sys.modules, 'coverage', raising=False)
    real_import = builtins.__import__
    numba = SimpleNamespace()
    def importing(name, *args, **kwargs):
        if name == 'numba':
            assert sys.modules['coverage'] is None
            return numba
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', importing)
    assert preload_numba() is numba
    if loaded:
        assert sys.modules['coverage'] is original
    else:
        assert 'coverage' not in sys.modules
