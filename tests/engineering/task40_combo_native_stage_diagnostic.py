"""Closed CPU-only dependency-stage diagnostic for the exact registered runtime."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
d=dict(native_runtime_exact=sys.executable=='/nvme3/envs/b1k2026-sim/bin/python',gpu_used=False)
stage='numpy_import'
try:
    import numpy as np
    d['numpy_available']=True
    d['numpy']=np.__version__
    stage='module_import'
    from benchmarks.b1k2026.simulation import expert_se3_candidate_screen as s
    stage='clamped_basis'
    B,B2=s._clamped_basis(28,np)
    d['clamped_basis']=bool(np.isfinite(B).all() and np.isfinite(B2).all())
    stage='halfspace_projection'
    p=s._project_to_halfspaces(np.array([[-1.],[1.]]),np.array([-1.,2.]),np.ones((1,1)),np)
    d['halfspace_projection']=bool(p is not None and abs(float(p[0])-1.)<=1e-9)
    stage='fixed_rotation'
    r=s._quat_matrix(np.array([0.,1.,0.,0.]),np)
    d['fixed_rotation']=bool(abs(float(s._angle(r,np))-np.pi)<=1e-9)
    stage='production_helper'
    d['full_ready']=s.ensure_cpu_ready() is True
except (ImportError,ModuleNotFoundError,OSError,RuntimeError,ValueError,TypeError,ArithmeticError) as e:
    d.update(failed_stage=stage,error_class=type(e).__name__,full_ready=False)
print(json.dumps(d))
raise SystemExit(0 if d.get('full_ready') and d['native_runtime_exact'] else 1)
