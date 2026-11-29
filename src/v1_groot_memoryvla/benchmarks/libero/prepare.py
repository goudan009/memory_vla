"""Compatibility entry point for LIBERO data preparation."""
import runpy
import sys
if __name__ == "__main__":
    runpy.run_module("benchmarks.libero.data.prepare", run_name="__main__")
else:
    from benchmarks.libero.data import prepare as _implementation
    sys.modules[__name__] = _implementation
