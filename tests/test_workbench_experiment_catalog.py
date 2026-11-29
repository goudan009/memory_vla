"""Shared experiment catalog ownership and legacy import compatibility."""

import os
from pathlib import Path
import subprocess
import sys

from workbench.experiments.catalog import validate_plan


def test_legacy_catalog_import_works_from_old_pythonpath(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(repository / 'evaluation/scripts')
    subprocess.run(
        [sys.executable, '-c',
         'from agent_experiments import experiment_catalog, workflow_plans; '
         'from workbench.experiments.catalog import experiment_catalog as canonical; '
         'assert experiment_catalog is canonical; assert callable(workflow_plans)'],
        cwd=tmp_path, env=environment, check=True, capture_output=True, text=True)


def test_plan_validation_remains_in_the_shared_catalog():
    plan = {
        'goal': 'test', 'reason': 'test', 'created_at': '2026-11-29', 'author': 'test',
        'nodes': [{'id': 'first', 'title': 'First', 'after': [], 'acceptance': 'pass'}],
        'mainline': ['first'],
    }
    validate_plan(plan)
