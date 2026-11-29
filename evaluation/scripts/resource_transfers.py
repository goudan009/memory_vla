"""Legacy import/worker entry for Workbench verified transfers."""
from pathlib import Path

_source = Path(__file__).resolve().parents[2] / 'workbench/resources/transfers.py'
__file__ = str(_source)
exec(compile(_source.read_bytes(), str(_source), 'exec'), globals())
