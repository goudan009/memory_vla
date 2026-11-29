"""Compatibility module alias for the B1K-2026 launch capability adapter."""
import sys
from benchmarks.b1k2026 import capabilities as _implementation

sys.modules[__name__] = _implementation
