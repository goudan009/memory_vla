"""Check actual pinned upstream, decoder, and qnext data on A100 CPU."""
import ast,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from benchmarks.b1k2026.v04_lookahead_overlay import render
from benchmarks.b1k2026.v02_fk_overlay import MODEL,PROCESSOR,LOADER,DATASET
from benchmarks.b1k2026.v02_fk_runtime import qnext_statistics
from benchmarks.b1k2026.data.realized_a100 import accepted,UPSTREAM
from benchmarks.b1k2026.r1pro_fk_action_decode import R1ProFKActionDecoder
files=render(UPSTREAM)
for p,s in files.items():ast.parse(s,filename=p)
assert "v04_lookahead_runtime import training_loss" in files[MODEL]
assert files[MODEL].index("inputs.pop('v04_raw_future'")<files[MODEL].index("backbone_inputs = self.backbone.prepare_input(inputs)")
assert "future.to(self.device, dtype=torch.float32)" in files[MODEL]
assert "future_metadata(episode_data, step_index)" in files[DATASET]
assert 'loaded_df["frame_index"]' in files[LOADER]
assert 'transformed_inputs["v04_raw_future"]' in files[PROCESSOR]
receipt=accepted();dec=R1ProFKActionDecoder(qnext_statistics())
report=dict(status="passed",source=str(UPSTREAM),files=list(files),manifest_sha256=receipt["manifest_sha256"],
            bounds_sha256=receipt["effective_bounds_sha256"],scope="pinned source and qnext decoder; no GR00T forward")
print("V04_NATIVE_OVERLAY "+json.dumps(report),flush=True)
(Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"v04_native_overlay.json").write_text(json.dumps(report))
