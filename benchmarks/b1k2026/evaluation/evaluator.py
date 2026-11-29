#!/usr/bin/env python3
"""Isolate B1K-2026 Python imports across Isaac Kit startup."""

from functools import wraps
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path
import runpy
import argparse
import sys


def preload_numba():
    # Isaac bundles an older coverage API, while the evaluator's Numba has
    # optional integration for a newer one. Simulation does not collect code
    # coverage: load Numba without that optional integration, without changing
    # either shared installation or the coverage module used by other code.
    missing = object()
    previous = sys.modules.get('coverage', missing)
    sys.modules['coverage'] = None
    try:
        import numba
        return numba
    finally:
        if previous is missing:
            sys.modules.pop('coverage', None)
        else:
            sys.modules['coverage'] = previous


def preload_transport():
    # Kit's pip archive contains websockets 12. Import the B1K-compatible
    # implementation before SimulationApp inserts that archive into sys.path.
    import websockets
    import websockets.asyncio.server
    import websockets.sync.client

    return {"websockets": websockets.__version__, "path": websockets.__file__}


def preload_cffi():
    # B1K pins cffi==1.17.1. Reuse Isaac's matching Python/binary pair before
    # another library imports a backend from the shared dependency directory.
    isaac = Path(os.environ["ISAAC_PATH"])
    archive = isaac / "extscache" / "omni.kit.pip_archive-0.0.0+69cbf6ad.lx64.cp311" / "pip_prebundle"
    sys.path.insert(0, str(archive))
    try:
        import cffi
        import _cffi_backend

        cffi.FFI()
        if cffi.__version__ != "1.17.1" or _cffi_backend.__version__ != "1.17.1":
            raise RuntimeError("B1K-2026 requires a matched cffi 1.17.1 Python/binary pair")
        return {"cffi": cffi.__version__, "path": cffi.__file__, "backend": _cffi_backend.__file__}
    finally:
        sys.path.remove(str(archive))


def preserve_numba_imports(finder):
    original = finder.find_spec

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        # Kit's namespace resolution must remain active for omni/isaacsim.
        # This compiled dependency pair instead uses the loaded parent path.
        if path is not None and fullname.split(".", 1)[0] in {"numba", "llvmlite"}:
            return PathFinder.find_spec(fullname, path, target)
        return original(fullname, path, target)

    finder.find_spec = find_spec


def configure_simulation_app(output):
    import isaacsim
    import numba
    import llvmlite
    from omni.ext._impl.fast_importer import FastFinder

    preserve_numba_imports(FastFinder)

    original = isaacsim.SimulationApp

    @wraps(original)
    def simulation_app(config=None, *args, **kwargs):
        app = original(config, *args, **kwargs)
        import carb.settings

        enabled = carb.settings.get_settings().get("/app/extensions/fastImporter/enabled")
        # Exercise the same lazy Numba runtime used by the controller after
        # real Kit initialization, not just an approximation of sys.path.
        import numpy as np
        import numba
        import numba.core.runtime.context
        import llvmlite

        @numba.njit
        def copy_array(value):
            return value.copy()

        np.testing.assert_array_equal(copy_array(np.arange(3.0)), np.arange(3.0))
        evidence = {
            "fast_importer_enabled": enabled,
            "numba": numba.__version__, "numba_path": numba.__file__,
            "runtime_path": numba.core.runtime.context.__file__,
            "llvmlite": llvmlite.__version__, "jit": "passed",
        }
        (output / "import_boundary.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print("V1.2 Kit import boundary: " + json.dumps(evidence), flush=True)
        return app

    isaacsim.SimulationApp = simulation_app


def configure_recording(evaluator_class, *, steps_per_frame, seed, seed_stride, seed_everything):
    """Sample only video writes; policy observations and simulation steps are untouched."""
    original_run = evaluator_class.run
    original_write = evaluator_class._write_video

    @wraps(original_run)
    def run(self, instances_to_run, **kwargs):
        rollout = kwargs.get('rollout_id', 0)
        seed_everything((seed + rollout * seed_stride) % 2**32)
        self._workbench_video_steps = {}
        kwargs['video_fps'] = 20
        return original_run(self, instances_to_run, **kwargs)

    @wraps(original_write)
    def write(self, state):
        key = id(state)
        step = self._workbench_video_steps.get(key, 0)
        self._workbench_video_steps[key] = step + 1
        if step % steps_per_frame == 0:
            return original_write(self, state)

    evaluator_class.run = run
    evaluator_class._write_video = write


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--b1k2026-seed", required=True, type=int)
    parser.add_argument("--b1k2026-seed-stride", type=int, default=1)
    parser.add_argument("--b1k2026-video-steps", type=int, default=1)
    wrapper, upstream_args = parser.parse_known_args()
    if not 0 <= wrapper.b1k2026_seed < 2**32:
        raise ValueError("B1K-2026 evaluation seed must be in [0, 2**32)")
    if wrapper.b1k2026_seed_stride < 1 or wrapper.b1k2026_video_steps < 1:
        raise ValueError('seed stride and video sampling interval must be positive')
    sys.argv = [sys.argv[0], *upstream_args]
    # Pin Isaac's matching CFFI Python/binary pair before OmniGibson or its
    # dependencies have a chance to import the other shared runtime's backend.
    print("V1.2 evaluator CFFI: " + json.dumps(preload_cffi()), flush=True)
    preload_numba()
    from omnigibson.eval.utils import eval_utils as eval_seed_module
    eval_seed_module.DEFAULT_EVAL_SEED = wrapper.b1k2026_seed
    print("V1.2 evaluator transport: " + json.dumps(preload_transport()), flush=True)
    output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    configure_simulation_app(output)
    from omnigibson.eval.evaluator import BatchedEvaluator
    configure_recording(BatchedEvaluator, steps_per_frame=wrapper.b1k2026_video_steps,
                        seed=wrapper.b1k2026_seed, seed_stride=wrapper.b1k2026_seed_stride,
                        seed_everything=eval_seed_module.seed_everything)
    print(f"B1K-2026 evaluator seed: {wrapper.b1k2026_seed}", flush=True)
    runpy.run_module("omnigibson.eval.eval", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
