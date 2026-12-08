"""Narrow anchor installer; use --apply only after reviewing local diff.
Preserve dirty unrelated edits. These are the three existing native lifecycle
files, not a second GPU scheduler. Idempotent, validates every anchor first.
"""
import argparse
import ast
from pathlib import Path
import difflib

PATCHES={
"benchmarks/b1k2026/inference/workbench.py":[
(" 'residual_diagnostic', 'behavior_seed'}"," 'residual_diagnostic', 'behavior_seed', 'visual_grounding'}"),
("        argv = policy_command(spec)\n",
"        if 'visual_grounding' in request:\n            from benchmarks.b1k2026.diagnostics.visual_grounding_service import validate_spec\n            spec['visual_grounding'] = request['visual_grounding']\n            validate_spec(spec)\n            import uuid\n            spec['visual_grounding_output'] = str(self.root / 'Output/B1k2026/v0/v00/visual-grounding-diagnostic/native-pairs' / uuid.uuid4().hex)\n        argv = policy_command(spec)\n")
],
"benchmarks/b1k2026/evaluation/runner.py":[
("    if (serve.get('version') == 'V_0_1') != bool(runtime):\n",
"    visual = []\n    if 'visual_grounding' in serve:\n        from benchmarks.b1k2026.diagnostics.visual_grounding_service import validate_spec\n        validate_spec(serve)\n        visual = ['--visual-grounding', serve['visual_grounding'], '--visual-grounding-output', serve['visual_grounding_output'], '--diagnostic-checkpoint-sha', serve['checkpoint_sha256']]\n    if (serve.get('version') == 'V_0_1') != bool(runtime):\n"),
("*diagnostic, *behavior, *argv[3:]]","*diagnostic, *behavior, *visual, *argv[3:]]")
],
"benchmarks/b1k2026/inference/server.py":[
("def session_server_class(upstream_server, wrapper_class, diagnostic=None, residual=None, behavior=None):",
"def session_server_class(upstream_server, wrapper_class, diagnostic=None, residual=None, behavior=None, visual=None):\n    visual_seen = set()"),
("                connection = upstream_server(wrapper, self._host, self._port, self._metadata)\n",
"                if visual is not None:\n                    from benchmarks.b1k2026.diagnostics.visual_grounding_service import install\n                    install(wrapper, visual, visual_seen)\n                connection = upstream_server(wrapper, self._host, self._port, self._metadata)\n"),
("def isolated_sessions(server_module, wrapper_module, diagnostic=None, residual=None, behavior=None):",
"def isolated_sessions(server_module, wrapper_module, diagnostic=None, residual=None, behavior=None, visual=None):"),
("session_server_class(original, wrapper_module.B1KPolicyWrapper, diagnostic, residual, behavior)",
"session_server_class(original, wrapper_module.B1KPolicyWrapper, diagnostic, residual, behavior, visual)"),
("    args, upstream_args = parser.parse_known_args()\n",
"    parser.add_argument('--visual-grounding')\n    parser.add_argument('--visual-grounding-output')\n    args, upstream_args = parser.parse_known_args()\n    visual = None\n    if args.visual_grounding is not None:\n        import os\n        from pathlib import Path\n        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))\n        from benchmarks.b1k2026.diagnostics.visual_grounding_service import MODE, CHECKPOINT\n        if (args.visual_grounding != MODE or args.diagnostic_checkpoint_sha != CHECKPOINT or not args.text_prompt\n                or args.residual_diagnostic or args.spatial_diagnostics or args.behavior_seed is not None\n                or args.kinematic_runtime or os.environ.get('CUDA_VISIBLE_DEVICES') != '2'):\n            raise ValueError('isolated visual grounding service configuration mismatch')\n        visual = Path(args.visual_grounding_output).resolve()\n        expected = Path('/nvme3/projects/memory_vla/Output/B1k2026/v0/v00/visual-grounding-diagnostic/native-pairs').resolve()\n        if visual.parent != expected:\n            raise ValueError('visual diagnostic output outside registered directory')\n        visual.mkdir(parents=True, exist_ok=False)\n        visual = str(visual)\n"),
("with isolated_sessions(websocket_b1k_server, eval_b1k_wrapper, diagnostic, residual, behavior):",
"with isolated_sessions(websocket_b1k_server, eval_b1k_wrapper, diagnostic, residual, behavior, visual):")
]}

def apply(root,write):
    updates=[]
    for name,patches in PATCHES.items():
        path=root/name
        old=path.read_text()
        new=old
        for a,b in patches:
            if b in new:
                continue
            if new.count(a)!=1:
                raise ValueError("source anchor differs: "+name+" "+repr(a))
            new=new.replace(a,b,1)
        ast.parse(new)
        updates.append((path,old,new))
    for path,old,new in updates:
        print("".join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=str(path),tofile=str(path))))
    if write:
        for path,old,new in updates:
            if path.read_text()!=old:
                raise ValueError("concurrent source change: "+str(path))
        for path,old,new in updates:
            path.write_text(new)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    apply(args.root,args.apply)
