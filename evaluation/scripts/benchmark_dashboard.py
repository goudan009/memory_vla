"""Legacy import for the shared Benchmark job controller."""
from pathlib import Path

_source = Path(__file__).resolve().parents[2] / 'workbench/jobs/benchmarks.py'
__file__ = str(_source)
exec(compile(_source.read_bytes(), str(_source), 'exec'), globals())
