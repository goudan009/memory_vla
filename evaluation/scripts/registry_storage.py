"""Legacy import/CLI for Workbench storage; canonical source remains SSH-ready."""
from pathlib import Path

_source = Path(__file__).resolve().parents[2] / 'workbench/resources/storage.py'
__file__ = str(_source)
exec(compile(_source.read_bytes(), str(_source), 'exec'), globals())
