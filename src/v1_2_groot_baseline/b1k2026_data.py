"""Compatibility module alias for B1K-2026 data auditing."""
import sys
from benchmarks.b1k2026.data import audit as _implementation

sys.modules[__name__] = _implementation
