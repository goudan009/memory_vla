"""Compatibility entry for the shared Workbench training queue."""
from pathlib import Path

_canonical = Path(__file__).resolve().parents[1] / 'workbench/jobs/training_queue.py'
__file__ = str(_canonical)
exec(compile(_canonical.read_text(), __file__, 'exec'))
