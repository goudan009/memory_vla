#!/usr/bin/env python3
"""Compatibility CLI for the relocated B1K-2026 dataset preparer."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.b1k2026.data.prepare import main

if __name__ == '__main__':
    raise SystemExit(main())
