#!/usr/bin/env python3
"""Legacy CLI/import entry point for the shared Workbench HTTP server.

Execute the single source in this module namespace to preserve independent
legacy spec-loader instances and their mutable Handler/test configuration.
"""

from pathlib import Path

_source = Path(__file__).resolve().parents[2] / 'workbench/api/server.py'
__file__ = str(_source)
exec(compile(_source.read_bytes(), str(_source), 'exec'), globals())
