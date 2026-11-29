"""Compatibility module alias for B1K-2026 split-manifest handling."""
import sys
from benchmarks.b1k2026.data import manifest as _implementation

sys.modules[__name__] = _implementation
