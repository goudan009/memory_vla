"""Compatibility import for checkpoint notes now owned by Workbench."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from workbench.artifacts.checkpoint_notes import CheckpointNotes

__all__ = ["CheckpointNotes"]
