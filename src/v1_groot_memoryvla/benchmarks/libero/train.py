"""Compatibility entry point for the LIBERO trainer."""
import runpy
import sys
if __name__ == "__main__":
    runpy.run_module("benchmarks.libero.training.train", run_name="__main__")
else:
    from benchmarks.libero.training import train as _implementation
    sys.modules[__name__] = _implementation
