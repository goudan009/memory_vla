"""Stage selection contracts shared by B1K-2026 training and evaluation.

Offline planning only; importing this package never starts simulation or training.
"""
from .registry import StageRegistry, Stage, Occurrence, Selection
from .planning import training_anchors, evaluation_plan

__all__ = ["StageRegistry", "Stage", "Occurrence", "Selection",
           "training_anchors", "evaluation_plan"]
