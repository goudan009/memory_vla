"""V0.4 training-only overlay; extend pinned V0.2 qnext overlay."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
from . import v02_fk_overlay as v02
from .kinematic_spatial_overlay import replace

FIELDS=("v04_raw_future","v04_future_valid")

def render(root):
    files=v02.render(root,relative_quantile=True)
    src=files[v02.LOADER]
    src=replace(src,'        cols.add("observation.state")\n',
                    '        cols.update(("observation.state","frame_index","episode_index"))\n')
    src=replace(src,'        loaded_df["observation.state"] = original_df["observation.state"].reset_index(drop=True)\n',
                    '        loaded_df["observation.state"] = original_df["observation.state"].reset_index(drop=True)\n'
                    '        loaded_df["frame_index"] = original_df["frame_index"].reset_index(drop=True)\n'
                    '        loaded_df["episode_index"] = original_df["episode_index"].reset_index(drop=True)\n')
    files[v02.LOADER]=src
    files[v02.DATASET]=replace(files[v02.DATASET],'    vla_step_data.metadata.update(sample_metadata(episode_data, step_index))\n',
        '    vla_step_data.metadata.update(sample_metadata(episode_data, step_index))\n'
        '    from benchmarks.b1k2026.v04_lookahead import future_metadata\n'
        '    vla_step_data.metadata.update(future_metadata(episode_data, step_index))\n')
    lines=files[v02.PROCESSOR].splitlines(keepends=True)
    hit=[i for i,line in enumerate(lines) if 'transformed_inputs["v02_fk_valid"] = content.metadata["v02_fk_valid"]' in line]
    if len(hit)!=1:raise ValueError("V0.4 processor anchor changed")
    i=hit[0];indent=lines[i][:len(lines[i])-len(lines[i].lstrip())]
    lines[i+1:i+1]=[indent+f'transformed_inputs["{key}"] = content.metadata["{key}"]\n' for key in FIELDS]
    files[v02.PROCESSOR]="".join(lines)
    src=files[v02.MODEL]
    src=replace(src,"        fk_valid = inputs.pop('v02_fk_valid', None)\n",
        "        fk_valid = inputs.pop('v02_fk_valid', None)\n"
        "        future = inputs.pop('v04_raw_future', None)\n"
        "        future_valid = inputs.pop('v04_future_valid', None)\n")
    src=replace(src,"            action_inputs['v02_fk_valid'] = fk_valid.to(self.device, dtype=torch.bool)\n",
        "            action_inputs['v02_fk_valid'] = fk_valid.to(self.device, dtype=torch.bool)\n"
        "            if future is None or future_valid is None:\n"
        "                raise ValueError('V0.4 future metadata missing')\n"
        "            action_inputs['v04_raw_future'] = future.to(self.device, dtype=torch.float32)\n"
        "            action_inputs['v04_future_valid'] = future_valid.to(self.device, dtype=torch.bool)\n")
    src=replace(src,"from benchmarks.b1k2026.v02_fk_runtime import training_loss",
                    "from benchmarks.b1k2026.v04_lookahead_runtime import training_loss")
    files[v02.MODEL]=src
    for name,src in files.items():ast.parse(src,filename=name)
    return files

def materialize(source_root,output):
    root,dst=Path(source_root).resolve(),Path(output).resolve()
    if dst.exists() or root==dst or root in dst.parents:
        raise ValueError("V0.4 requires an isolated new overlay")
    files=render(root)
    dst.mkdir(parents=True)
    for name in ("gr00t","examples/b1k"):
        shutil.copytree(root/name,dst/name,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for name,src in files.items():
        path=dst/name
        if path.is_symlink():raise ValueError("refuse overlay symlink")
        path.write_text(src)
    marker={name:hashlib.sha256((dst/name).read_bytes()).hexdigest() for name in files}
    (dst/"v04_lookahead_overlay.json").write_text(json.dumps(marker,sort_keys=True,indent=2))

def verify_materialized(source_root,output):
    root,dst=Path(source_root).resolve(),Path(output).resolve(strict=True)
    if root==dst or root in dst.parents:raise ValueError("V0.4 overlay must be isolated")
    expected={name:hashlib.sha256(src.encode()).hexdigest() for name,src in render(root).items()}
    actual=json.loads((dst/"v04_lookahead_overlay.json").read_text())
    if expected!=actual:raise ValueError("V0.4 overlay identity changed")
    for name,sha in expected.items():
        if hashlib.sha256((dst/name).read_bytes()).hexdigest()!=sha:
            raise ValueError("V0.4 overlay source changed: "+name)
    return dst
