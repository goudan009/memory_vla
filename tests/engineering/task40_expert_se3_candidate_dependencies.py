"""CPU-only capability proof for the exact registered native interpreter."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    same = Path(sys.executable)==Path('/nvme3/envs/b1k2026-sim/bin/python')
    result=dict(native_runtime_exact=same,bounded_spline_projection_and_rotation=False,gpu_used=False)
    try:
        from benchmarks.b1k2026.simulation.expert_se3_candidate_screen import ensure_cpu_ready
        if same and ensure_cpu_ready() is True:
            import numpy
            result.update(numpy=numpy.__version__,bounded_spline_projection_and_rotation=True)
    except (ImportError,ValueError,OSError,RuntimeError,ArithmeticError):
        pass
    print(json.dumps(result))
    return 0 if result['bounded_spline_projection_and_rotation'] else 1


if __name__=='__main__':
    raise SystemExit(main())
