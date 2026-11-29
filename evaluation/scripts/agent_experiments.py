"""Compatibility import for the shared Workbench experiment catalog."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from workbench.experiments.catalog import (  # noqa: E402
    experiment_catalog,
    experiment_record,
    experiment_names,
    document,
    validate_plan,
    workflow_plans,
)

__all__ = ["experiment_catalog", "experiment_record", "experiment_names", "document",
           "validate_plan", "workflow_plans"]
