"""Export only behavior-owned changes for review, excluding inherited hunks."""
import argparse
import difflib
from pathlib import Path


FILES=(
    'benchmarks/b1k2026/evaluation/behavior_diagnostics.py',
    'benchmarks/b1k2026/evaluation/behavior_batch.py',
    'benchmarks/b1k2026/evaluation/behavior_archive.py',
    'benchmarks/b1k2026/evaluation/behavior_physical.py',
    'benchmarks/b1k2026/evaluation/behavior_geometry.py',
    'benchmarks/b1k2026/evaluation/behavior_reference.py',
    'benchmarks/b1k2026/evaluation/behavior_figures.py',
    'benchmarks/b1k2026/evaluation/behavior_patch.py',
    'benchmarks/b1k2026/simulation/behavior_acceptance.py',
    'benchmarks/b1k2026/simulation/behavior_capture.py',
    'tests/test_b1k2026_behavior_diagnostics.py',
    'tests/test_b1k2026_behavior_batch.py',
    'tests/test_b1k2026_behavior_host_entry.py',
    'tests/test_b1k2026_behavior_archive.py',
    'tests/test_b1k2026_behavior_physical.py',
    'tests/test_b1k2026_behavior_geometry.py',
    'tests/test_b1k2026_behavior_reference.py',
    'tests/test_b1k2026_behavior_pregrasp.py',
)


def export(root, output):
    root,output=Path(root),Path(output)
    if output.exists():
        raise FileExistsError(str(output))
    chunks=[]
    for name in FILES:
        chunks.extend(difflib.unified_diff([], (root/name).read_text().splitlines(True),
            fromfile='/dev/null',tofile='b/'+name))
    name='benchmarks/b1k2026/simulation/restore_workbench.py'
    text=(root/name).read_text()
    routing="    if request.get('mode') == 'behavior_train_readback':\n        from .behavior_acceptance import prepare as prepare_behavior\n        return prepare_behavior(manager, request)\n"
    if text.count(routing)!=1:
        raise ValueError('behavior-only routing hunk changed')
    prior=text.replace(routing,'',1)
    chunks.extend(difflib.unified_diff(prior.splitlines(True),text.splitlines(True),
        fromfile='a/'+name,tofile='b/'+name))
    output.write_text(''.join(chunks))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    export(a.root,a.output)
