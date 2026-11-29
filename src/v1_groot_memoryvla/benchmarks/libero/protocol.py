"""Compatibility alias for the benchmark-owned LIBERO protocol contract."""
import sys
from benchmarks.libero import protocol as _implementation
sys.modules[__name__] = _implementation
