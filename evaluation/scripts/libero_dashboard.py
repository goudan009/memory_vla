"""Compatibility alias for the benchmark-owned LIBERO Workbench adapter."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.libero import workbench as _implementation  # noqa: E402
sys.modules[__name__] = _implementation
