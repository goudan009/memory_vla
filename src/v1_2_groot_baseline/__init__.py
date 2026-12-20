"""Old V1.2 imports of the canonical N1.7 benchmark adapters.

Keep this package in native source snapshots for existing deployments. The
aliased adapters import no model, start no process and allocate no GPU.
"""
from importlib import import_module as _import_module
import sys as _sys

from benchmarks.b1k2026.contracts import VERSION

_ALIASES = {
    'b1k2026_capabilities': 'capabilities',
    'b1k2026_data': 'data.audit',
    'b1k2026_resume': 'training.resume',
    'b1k2026_training_data': 'data.manifest',
    'contracts': 'contracts',
    'data_contract': 'data.legacy_2025',
    'policy': 'inference.legacy_2025',
    'training_contract': 'training.legacy_2025',
}
for _legacy, _canonical in _ALIASES.items():
    _module = _import_module("benchmarks.b1k2026." + _canonical)
    globals()[_legacy] = _sys.modules[__name__ + "." + _legacy] = _module
