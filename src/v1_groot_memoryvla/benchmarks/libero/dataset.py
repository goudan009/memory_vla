"""Compatibility alias for the benchmark-owned LIBERO dataset adapter."""
import sys
from benchmarks.libero.data import dataset as _implementation
sys.modules[__name__] = _implementation
