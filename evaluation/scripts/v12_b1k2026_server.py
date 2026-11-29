#!/usr/bin/env python3
"""Compatibility entry point for the relocated B1K-2026 policy adapter."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.b1k2026.evaluation.server import main, task_language  # noqa: E402,F401


if __name__ == "__main__":
    main()
