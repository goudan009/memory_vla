"""Legacy CLI for the shared Benchmark job worker."""
from pathlib import Path

_source = Path(__file__).resolve().parents[2] / 'workbench/jobs/benchmark_worker.py'
__file__ = str(_source)
exec(compile(_source.read_bytes(), str(_source), 'exec'), globals())
