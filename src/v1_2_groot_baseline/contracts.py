"""Legacy module alias for N1.7/B1K-2026 contracts."""

import sys
from benchmarks.b1k2026 import contracts as _implementation

sys.modules[__name__] = _implementation
