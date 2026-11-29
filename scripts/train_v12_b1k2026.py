#!/usr/bin/env python3
"""Compatibility CLI for the relocated B1K-2026 training worker."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.b1k2026.training.worker import main, native_config, resume_target, train

if __name__ == '__main__':
    raise SystemExit(main())
