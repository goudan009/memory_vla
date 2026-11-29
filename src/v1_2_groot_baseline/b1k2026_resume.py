"""Compatibility module alias for B1K-2026 strict cursor resume."""
import sys
from benchmarks.b1k2026.training import resume as _implementation

sys.modules[__name__] = _implementation
