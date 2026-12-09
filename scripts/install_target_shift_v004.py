"""Exact, reviewable routing-only patch for target shift v004.
Apply only after checking shared working files and obtaining local handoff.
Never overwrite an existing local file from a remote blob.
"""
import argparse
import ast
import difflib
from pathlib import Path

EDITS={
"benchmarks/b1k2026/diagnostics/visual_grounding_service.py":[
('STATE_DRIFT_MODE="train009-state-drift-v001"\n','STATE_DRIFT_MODE="train009-state-drift-v001"\nfrom .target_shift_service import MODE as TARGET_SHIFT_MODE\n'),
('not in (MODE, STATE_DRIFT_MODE) or spec.get("checkpoint_sha256")','not in (MODE, STATE_DRIFT_MODE, TARGET_SHIFT_MODE) or spec.get("checkpoint_sha256")'),
('or spec.get("session_isolation")!="connection-v1" or spec.get("gpu_index")!=2','or spec.get("session_isolation")!="connection-v1" or spec.get("gpu_index")!=(3 if spec.get("visual_grounding")==TARGET_SHIFT_MODE else 2)'),
('    if spec.get("visual_grounding")==STATE_DRIFT_MODE and spec.get("port")!=5588:', '    if spec.get("visual_grounding")==TARGET_SHIFT_MODE and spec.get("port")!=5589:\n        raise ValueError("target shift requires dedicated GPU3 port5589")\n    if spec.get("visual_grounding")==STATE_DRIFT_MODE and spec.get("port")!=5588:')],
"benchmarks/b1k2026/inference/server.py":[
('                    from benchmarks.b1k2026.diagnostics.visual_grounding_service import install\n                    install(wrapper, visual, visual_seen)', '                    from pathlib import Path\n                    if Path(visual).parent.name == "target-shift-pairs":\n                        from benchmarks.b1k2026.diagnostics.target_shift_service import install\n                    else:\n                        from benchmarks.b1k2026.diagnostics.visual_grounding_service import install\n                    install(wrapper, visual, visual_seen)'),
('import MODE, CHECKPOINT, STATE_DRIFT_MODE\n','import MODE, CHECKPOINT, STATE_DRIFT_MODE, TARGET_SHIFT_MODE\n'),
('args.visual_grounding not in (MODE, STATE_DRIFT_MODE)','args.visual_grounding not in (MODE, STATE_DRIFT_MODE, TARGET_SHIFT_MODE)'),
("or args.kinematic_runtime or os.environ.get('CUDA_VISIBLE_DEVICES') != '2'):", "or args.kinematic_runtime or os.environ.get('CUDA_VISIBLE_DEVICES') != ('3' if args.visual_grounding == TARGET_SHIFT_MODE else '2')):"),
(" / folder / 'native-pairs').resolve()", " / folder / ('target-shift-pairs' if args.visual_grounding == TARGET_SHIFT_MODE else 'native-pairs')).resolve()"),
('        if args.visual_grounding == STATE_DRIFT_MODE:\n', '        if args.visual_grounding == TARGET_SHIFT_MODE:\n            gate = argparse.ArgumentParser(add_help=False)\n            gate.add_argument("--port", type=int)\n            native, _ = gate.parse_known_args(upstream_args)\n            if native.port != 5589:\n                raise ValueError("target shift requires dedicated port5589")\n        if args.visual_grounding == STATE_DRIFT_MODE:\n')],
"benchmarks/b1k2026/inference/workbench.py":[
('import validate_spec, STATE_DRIFT_MODE\n','import validate_spec, STATE_DRIFT_MODE, TARGET_SHIFT_MODE\n'),
(" / folder / 'native-pairs' / uuid.uuid4().hex)", " / folder / ('target-shift-pairs' if spec['visual_grounding']==TARGET_SHIFT_MODE else 'native-pairs') / uuid.uuid4().hex)")],
"benchmarks/b1k2026/simulation/restore_workbench.py":[
("def prepare(manager, request):\n", "def prepare(manager, request):\n    if request.get('mode') == 'target_shift_v004':\n        from .target_shift_v004 import prepare as prepare_shift\n        return prepare_shift(manager, request)\n")]}
def patch(root,apply=False):
    pending=[]
    for name,edits in EDITS.items():
        path=root/name;before=path.read_text();after=before
        for old,new in edits:
            if after.count(new)==1:continue
            if after.count(old)!=1:
                raise ValueError("exact unique anchor missing in "+name+": "+old)
            after=after.replace(old,new,1)
        ast.parse(after,filename=name)
        if before!=after:
            print("".join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=name,tofile=name)))
            pending.append((path,before,after))
    if apply:
        for path,before,after in pending:
            if path.read_text()!=before:raise RuntimeError("concurrent edit "+str(path))
        for path,before,after in pending:path.write_text(after)
    return len(pending)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--apply",action="store_true")
    a=p.parse_args();print("changed files:",patch(Path(__file__).resolve().parents[1],a.apply))
