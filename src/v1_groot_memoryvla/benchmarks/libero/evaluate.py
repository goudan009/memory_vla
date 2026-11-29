"""Compatibility entry point for LIBERO policy evaluation."""
import runpy
import sys
if __name__ == "__main__":
    runpy.run_module("benchmarks.libero.evaluation.evaluate", run_name="__main__")
else:
    from benchmarks.libero.evaluation import evaluate as _implementation
    sys.modules[__name__] = _implementation
