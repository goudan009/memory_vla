# B1K-2026 code and artifact ownership
Official external weights are organized under train_official/step150000 for continuation and result lookup. Runtime inference still uses model_role=official and does not fabricate a local trainNNN record.

## Artifacts and identity

New results belong under `Output/B1k2026/v0/v00/`:

```text
train001/
  run.json
  data_manifest.json
  step002000/
    checkpoint/checkpoint_manifest.json
    eval/
      task040/eval001/evaluation.json
official/
  step000000/
    eval/task000/eval001/evaluation.json
```

`trainNNN` is the B1K-2026 V0_0 training identity; its canonical run ID is
`b1k2026__v0__v00__trainNNN`. A checkpoint ID appends `__stepNNNNNN`.
Old `test/exp/run` identities are discarded records, not valid new identities.
The identity/path helpers live in `identity.py` and `artifact_paths.py`.

## Shared code versus benchmark code

The public Workbench and result-page routes remain shared: `train/dashboard.py`,
`evaluation/scripts/view_results.py`, and `evaluation/scripts/groot_web_launch.py`.
They dispatch by benchmark and should not contain task-specific training rules.

B1K-2026-only behavior is intended to live here, grouped by responsibility:

- `training/`: Workbench adapter and N1.7 training worker.
- `data/`: Task0/40 manifests, splits, language and resume contracts.
- `inference/`: native N1.7 policy loading and service contract.
- `evaluation/`: public Workbench-to-BEHAVIOR evaluation adapter.
- `simulation/`: B1K-2026 simulator launch/runtime integration.

The implementation is migrating incrementally. Training/data, inference,
evaluation runners and the Isaac environment adapter now live in this package; legacy imports and CLI
paths remain thin compatibility entry points. Shared route code stays in the
Workbench. Continue one responsibility at a time, retaining compatibility
until deployed callers are verified. Official GR00T and BEHAVIOR upstream code
stays in its pinned external source tree, not duplicated here.
