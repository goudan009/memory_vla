"""Legacy import for the shared training job controller."""
from pathlib import Path

_source = Path(__file__).resolve().parents[1] / 'workbench/jobs/training.py'
__file__ = str(_source)
exec(compile(_source.read_bytes(), str(_source), 'exec'), globals())
