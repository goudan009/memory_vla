"""CPU-only capability proof for the exact registered native interpreter."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    same = Path(sys.executable)==Path('/nvme3/envs/b1k2026-sim/bin/python')
    try:
        from benchmarks.b1k2026.simulation.expert_se3_candidate_screen import ensure_cpu_ready
        ready = same and ensure_cpu_ready() is True
        if ready:
            import numpy
            import scipy
            print(json.dumps(dict(native_runtime_exact=True, numpy=numpy.__version__,
                scipy=scipy.__version__, scipy_highs_spline_rotation=True, gpu_used=False)))
            return 0
    except (ImportError,ValueError,OSError,RuntimeError,ArithmeticError):
        pass
    print(json.dumps(dict(native_runtime_exact=same, scipy_highs_spline_rotation=False,gpu_used=False)))
    return 1


if __name__=='__main__':
    raise SystemExit(main())
