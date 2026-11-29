"""Compatibility imports for the relocated B1K-2026 inference adapter."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.b1k2026.inference import workbench as _implementation  # noqa: E402

sys.modules[__name__] = _implementation
