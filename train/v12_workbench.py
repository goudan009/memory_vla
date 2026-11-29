"""Compatibility module alias for the relocated B1K-2026 training adapter."""
import sys
from benchmarks.b1k2026.training import workbench as _implementation

sys.modules[__name__] = _implementation
