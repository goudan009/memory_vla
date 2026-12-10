"""V0.2 training-only pinned native source overlay.

No V0.1 geometry/vision adapter, no persistent model parameters.
Materialize outside the canonical checkout; preserve original FM and inference.
"""
import ast
import hashlib
import json
from pathlib import Path
import shutil

from .kinematic_geometry_overlay import PINS
from .kinematic_spatial_overlay import NATIVE_FILES, replace

LOADER = "gr00t/data/dataset/lerobot_episode_loader.py"
DATASET = "gr00t/data/dataset/sharded_single_step_dataset.py"
PROCESSOR = "gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py"
MODEL = "gr00t/model/gr00t_n1d7/gr00t_n1d7.py"
FILES = (LOADER, DATASET, PROCESSOR, MODEL)


def pinned(root, name):
    data = (root / name).read_bytes()
    expected = (PINS | NATIVE_FILES)[name]
    if hashlib.sha1(("blob %d\0" % len(data)).encode() + data).hexdigest() != expected:
        raise ValueError("unverified V0.2 native source: " + name)
    return data.decode("utf-8")


def add_sample_fields(src):
    # Insert immediately after the unique native transformed_inputs dict.
    tree = ast.parse(src)
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and isinstance(n.value, ast.Dict)
               and any(isinstance(t, ast.Name) and t.id == "transformed_inputs" for t in n.targets)]
    if len(matches) != 1:
        raise ValueError("native processor sample anchor changed")
    n = matches[0]
    lines = src.splitlines(keepends=True)
    indent = " " * n.col_offset
    lines[n.end_lineno:n.end_lineno] = [
        indent + 'if "v02_fk_raw" in content.metadata:\n',
        indent + '    transformed_inputs["v02_fk_raw"] = content.metadata["v02_fk_raw"]\n',
        indent + '    transformed_inputs["v02_fk_valid"] = content.metadata["v02_fk_valid"]\n',
    ]
    return "".join(lines)


def render(source_root, relative_quantile=False):
    root = Path(source_root)
    files = {name: pinned(root, name) for name in FILES}
    files[LOADER] = replace(files[LOADER],
        "        return sorted(c for c in cols if isinstance(c, str))",
        '        cols.add("observation.state")\n'
        "        return sorted(c for c in cols if isinstance(c, str))")
    files[LOADER] = replace(files[LOADER], "        loaded_df = pd.DataFrame()\n",
        '        loaded_df = pd.DataFrame()\n'
        '        loaded_df["observation.state"] = original_df["observation.state"].reset_index(drop=True)\n')
    files[DATASET] = replace(files[DATASET], "    return vla_step_data\n",
        '    from benchmarks.b1k2026.v02_fk_runtime import sample_metadata\n'
        '    vla_step_data.metadata.update(sample_metadata(episode_data, step_index))\n'
        '    return vla_step_data\n')
    src = add_sample_fields(files[PROCESSOR])
    src = replace(src,
        "    return Qwen3VLProcessor.from_pretrained(model_name, **transformers_loading_kwargs)\n",
        "    from benchmarks.b1k2026.offline_processor import local_processor_source\n"
        "    source, loading = local_processor_source(model_name, transformers_loading_kwargs)\n"
        "    return Qwen3VLProcessor.from_pretrained(source, **loading)\n")
    if relative_quantile:
        # Transform both constructor and dataset set_statistics inputs. The
        # native state-action processor serializes these effective statistics.
        src = replace(src, "        self.state_action_processor = StateActionProcessor(\n",
            "        from benchmarks.b1k2026.relative_quantile import effective_statistics\n"
            "        statistics = effective_statistics(statistics)\n"
            "        self.state_action_processor = StateActionProcessor(\n")
        src = replace(src, '        """Set dataset statistics for normalization."""\n',
            '        """Set dataset statistics for normalization."""\n'
            "        from benchmarks.b1k2026.relative_quantile import effective_statistics\n"
            "        statistics = effective_statistics(statistics)\n")
    files[PROCESSOR] = src
    src = files[MODEL]
    src = replace(src, "        backbone_inputs = self.backbone.prepare_input(inputs)\n",
        "        inputs = dict(inputs)\n"
        "        fk_raw = inputs.pop('v02_fk_raw', None)\n"
        "        fk_valid = inputs.pop('v02_fk_valid', None)\n"
        "        backbone_inputs = self.backbone.prepare_input(inputs)\n")
    src = replace(src, "        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)\n",
        "        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)\n"
        "        if fk_raw is not None:\n"
        "            if fk_valid is None:\n"
        "                raise ValueError('V0.2 requires true episode-boundary mask')\n"
        "            action_inputs['v02_fk_raw'] = fk_raw.to(self.device, dtype=torch.float32)\n"
        "            action_inputs['v02_fk_valid'] = fk_valid.to(self.device, dtype=torch.bool)\n")
    src = replace(src, '        loss = action_loss.sum() / (action_mask.sum() + 1e-6)\n',
        '        loss = action_loss.sum() / (action_mask.sum() + 1e-6)\n'
        '        if self.training:\n'
        '            from benchmarks.b1k2026.v02_fk_runtime import training_loss\n'
        '            loss = training_loss(loss, pred_actions, noisy_trajectory, actions, t, action_mask, action_input)\n')
    files[MODEL] = src
    for name, src in files.items():
        ast.parse(src, filename=name)
    return files


def materialize(source_root, output, relative_quantile=False):
    root, dst = Path(source_root).resolve(), Path(output).resolve()
    if dst.exists() or root == dst or root in dst.parents:
        raise ValueError("V0.2 overlay must be a new isolated directory")
    files = render(root, relative_quantile=relative_quantile)
    dst.mkdir(parents=True)
    for name in ("gr00t", "examples/b1k"):
        shutil.copytree(root / name, dst / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, src in files.items():
        path = dst / name
        if path.is_symlink():
            raise ValueError("refuse overlay symlink")
        path.write_text(src)
    marker = {name: hashlib.sha256((dst / name).read_bytes()).hexdigest() for name in files}
    (dst / "v02_fk_overlay.json").write_text(json.dumps(marker, sort_keys=True, indent=2))
    return marker


def verify_materialized(source_root, output, relative_quantile=False):
    root, dst = Path(source_root).resolve(), Path(output).resolve(strict=True)
    if root == dst or root in dst.parents:
        raise ValueError("V0.2 overlay must be isolated")
    expected = {name: hashlib.sha256(src.encode()).hexdigest()
                for name, src in render(root, relative_quantile=relative_quantile).items()}
    actual = json.loads((dst / "v02_fk_overlay.json").read_text())
    if actual != expected:
        raise ValueError("V0.2 overlay marker mismatch")
    for name, digest in expected.items():
        if hashlib.sha256((dst / name).read_bytes()).hexdigest() != digest:
            raise ValueError("V0.2 overlay source changed: " + name)
    return dst
