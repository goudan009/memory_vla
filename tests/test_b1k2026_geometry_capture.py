"""Source/contract tests; real camera calibration remains a simulator check."""
import ast
import os
from pathlib import Path

import pytest

from benchmarks.b1k2026.simulation.geometry_capture import MODES,recording_sensor_config

ROOT=Path(__file__).resolve().parents[1]


def test_existing_restore_routes_both_geometry_measurements():
    restore=(ROOT/"benchmarks/b1k2026/simulation/restore_workbench.py").read_text()
    probe=(ROOT/"benchmarks/b1k2026/simulation/restore_probe.py").read_text()
    capture=(ROOT/"benchmarks/b1k2026/simulation/geometry_capture.py").read_text()
    for code in (restore,probe,capture):
        ast.parse(code)
    assert "prepare_geometry_capture(manager, request, SOURCES)" in restore
    assert "if native_mode in GEOMETRY_MODES:" in probe
    assert "if spec['modes']==list(GEOMETRY_MODES):" in probe
    assert "combine_calibration(args.output.parent)" in probe
    assert len(MODES)==2
    # This source-level check is not proof of runtime zero controls.
    tree=ast.parse(capture)
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                   and n.func.attr in ("step","infer_chunk","get_action","forward")
                   for n in ast.walk(tree))


def test_recording_configuration_matches_actual_pinned_source():
    root=os.environ.get("R1PRO_BEHAVIOR_SOURCE")
    if not root:
        pytest.skip("requires pinned BEHAVIOR checkout")
    script=Path(root)/"OmniGibson/scripts/learning/replay_obs.py"
    config=recording_sensor_config(script)
    assert config["VisionSensor"]["sensor_kwargs"]["image_width"]==480
    assert config["zed_link:Camera:0"]["sensor_kwargs"]["image_height"]==720
