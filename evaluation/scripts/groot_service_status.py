"""Legacy import/CLI for the shared service monitor."""
from pathlib import Path

_source = Path(__file__).resolve().parents[2] / 'workbench/devices/status.py'
__file__ = str(_source)
exec(compile(_source.read_bytes(), str(_source), 'exec'), globals())
