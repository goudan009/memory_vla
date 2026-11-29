# B1K-2026 code and artifact ownership

## Artifacts and identity

New results belong under `Output/B1k2026/v0/v00/`:

```text
train001/
  train_config.json
  step002000/
    checkpoint/
    eval001/
official/
  step000000/
    eval001/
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

The implementation has **not** been fully relocated yet. Current legacy files
are listed in `docs/workbench/agent.md`; do not copy them into these folders as
duplicates. Move one responsibility at a time, keep shared route code in the
shared directories, then update the import and Workbench manifest and run the
matching tests. Official GR00T and BEHAVIOR upstream code stays in its pinned
external source tree, not duplicated here.
