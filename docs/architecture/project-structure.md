# MemoryVLA project architecture and migration map

## Ownership rule

- `workbench/` owns the single public UI, HTTP/API server, device and resource control, job lifecycle, shared request/result schemas, and generic artifact browsing.
- `benchmarks/<benchmark>/` owns benchmark protocol adapters: task/data manifests, data preparation, benchmark-specific training and inference entry points, simulation/evaluation runners, and benchmark-specific artifact conventions.
- `models/<method>/` (current implementations still live in `src/`) owns reusable model architectures, losses, memory modules, and method-specific checkpoint conversion that can be used by more than one benchmark.
- `Output/` and `outputs/` contain run records and generated results only; runtime/source code does not belong there.
- `assets/`, `checkpoints/`, and `third_party/` remain resource/vendor roots, not application source packages.

The Benchmark adapter is a backend implementation of the common Workbench contract. It is not a second frontend, a duplicate job manager, or permission to fork common device/resource logic.

## Current ownership map and migration destinations

| Area | Current representative paths | Intended owner |
| --- | --- | --- |
| Shared Workbench frontend | `workbench/ui/*` and `workbench/ui/training/*`; old `evaluation/scripts/*.{html,js,css}` and `train/dashboard.{html,js}` are relative symlinks | One shared Workbench UI; public URLs and content unchanged |
| Shared API/server and dispatch | `workbench/api/server.py` (canonical HTTP server), compatibility CLI/import entry `evaluation/scripts/view_results.py`; benchmark dispatch remains in `evaluation/scripts/groot_web_launch.py` | `workbench/api`, shared `workbench/jobs`, then benchmark adapters |
| Shared resource/device/CLI interfaces | `workbench/resources/{storage,downloads,transfers}.py`, `workbench/devices/status.py`; old evaluation/scripts paths are compatibility shims; `workbench-cli/` remains CLI | `workbench/resources`, `workbench/devices`, `workbench-cli` |
| Shared job lifecycle | `workbench/jobs/{training,benchmarks,benchmark_worker}.py`; old `train/dashboard.py` and `evaluation/scripts/benchmark_{dashboard,worker}.py` execute the canonical source in a compatibility namespace | `workbench/jobs` |
| Shared checkpoint notes | `workbench/artifacts/checkpoint_notes.py`; compatibility path `evaluation/scripts/checkpoint_notes.py` | `workbench/artifacts` |
| Shared evaluation annotations | `workbench/artifacts/annotations.py` stores benchmark-scoped records; compatibility path retains benchmark episode-key dispatch | Shared storage in `workbench/artifacts`, key resolution in benchmark adapters |
| B1K-2026 training, data, and capability adapters | `benchmarks/b1k2026/{training,data}/`, `benchmarks/b1k2026/capabilities.py` (first relocation landed); legacy `train/v12_*.py`, `scripts/*v12_b1k2026.py`, and `src/v1_2_groot_baseline/b1k2026_*.py` are compatibility shims | `benchmarks/b1k2026/{training,data}` and benchmark root |
| N1.7/B1K-2026 validation contracts | `benchmarks/b1k2026/contracts.py`; `src/v1_2_groot_baseline/contracts.py` aliases the canonical module | Benchmark-specific contract; model-family implementation packages remain in `src/` for checkpoint import compatibility |
| B1K-2026 inference/evaluation/simulation | `benchmarks/b1k2026/{inference,evaluation,simulation}/` (native policy, runner/evaluator/server and Isaac environment adapter relocated); old `evaluation/scripts/*v12_b1k2026.py` and `native_inference_launch.py` paths are compatibility entry points | `benchmarks/b1k2026/{inference,evaluation,simulation}` |
| Other benchmark adapters | LIBERO source under `benchmarks/libero/{data,training,evaluation,workbench.py}` with legacy model-package/Workbench shims; upstream simulator remains `third_party/LIBERO`; other quick adapters still in `evaluation/scripts/benchmark*` | `benchmarks/<benchmark>/...`; preserve existing protocol behavior and compatibility shims |
| Method/model implementations | `src/v1_groot_memoryvla`, `src/v2_1_groot_memoryvla`, `baselines/groot_n1d6`, `train/official_baseline` | `models/<method>` or a clearly named model family; preserve public import paths temporarily |
| Simulation and robot integrations | `evaluation/sim`, `evaluation/real_robot`, `assets/simulation` | Simulator/runtime resources remain distinct; benchmark-specific launch/protocol adapters move under the matching benchmark package |
| Tests and documentation | `tests/`, `docs/`, benchmark task records under `Output/` | Shared tests stay in `tests/workbench`; benchmark contract/integration tests sit with or are grouped by benchmark; research task records remain under `Output/` |

## Target source tree

```text
workbench/
  ui/                 # the existing shared frontend; old public paths are symlinks
  api/                # stable HTTP route entry; legacy CLI wrapper remains in evaluation/scripts
  jobs/               # shared lifecycle, queue, preview/start/stop and standalone training RPC
  resources/          # shared storage, transfer, download and registration; SSH sources stay self-contained
  artifacts/          # generic notes, annotation storage, artifact indexing and safe reads
benchmarks/
  b1k2026/
    data/ training/ inference/ evaluation/ simulation/ artifacts/
  b1k2025/            # retained as historical/compatible adapter as needed
  libero/             # adapter only; upstream/vendor source remains third_party
models/
  groot_n17/ vla_memory/ ...
tests/
  workbench/ benchmarks/b1k2026/ benchmarks/b1k2025/ models/
```

The tree is a destination map, not authorization to move datasets, weights, videos, simulation installations, historical runs, or third-party checkouts. Code migration is incremental. Existing imports/CLI paths that are used by live Workbench deployments remain thin compatibility shims until all callers and deployed snapshots have been verified.

## Artifact contract

For B1K-2026, a training run records which task datasets it consumed, and evaluations are nested below the exact checkpoint and task:

```text
Output/B1k2026/v0/v00/train001/
  run.json
  data_manifest.json
  step002000/
    checkpoint/checkpoint_manifest.json
    eval/task040/eval001/evaluation.json
```

`run.json` binds run/method/benchmark identity, immutable source/config, data-manifest digest, Workbench job and output root. `data_manifest.json` records task IDs, split, episode identities/counts and source digest. `checkpoint_manifest.json` binds cumulative optimizer step, checkpoint identity, full-state completeness and content hashes. `evaluation.json` binds the exact checkpoint ID/hash, evaluated task and dataset, protocol, seed/instance, Workbench job, status, metrics and artifact/video paths. Create only records that correspond to real completed or in-progress work; do not precreate empty task folders. The next available `evalNNN` is allocated atomically within one checkpoint/task pair.

## Migration stages and guardrails

1. Inventory ownership and imports; capture current public API routes and entry points.
2. Move one benchmark-owned slice while preserving a thin old-path shim; update explicit source manifests and tests.
3. Extract shared route/job/resource primitives only when two or more benchmark adapters actually use the same behavior.
4. Introduce and verify task-aware artifact producers/readers without rewriting historical outputs.
5. Ask for an independent review of the resulting diff, resolve concrete findings, and run focused then full regression.
6. Do not restart the 8765 Workbench while a source-snapshot training job is active. Do not sync a new source snapshot into a live job; an active worker keeps its frozen snapshot and output unchanged.

The B1K-2026 training/data preparation, inference/evaluation runner, and simulation adapter slices have been relocated under `benchmarks/b1k2026/`; LIBERO data, training, evaluation and Workbench adapters live under `benchmarks/libero/`. The canonical shared HTTP server, existing UI assets, device/resource managers, shared job controllers and standalone remote training RPC now live under `workbench/`; legacy paths execute the same implementations or symlink to the same assets. No frontend was redesigned. Checkpoint-note and annotation persistence live in `workbench/artifacts/`, with benchmark episode-key dispatch kept separate. B1K-2026 launch preparation and artifact helpers live in `benchmarks/b1k2026/evaluation/workbench.py`, composed into the legacy mixed dispatch adapter; its old protocol branches remain compatibility code. Source migration is not runtime deployment or GPU acceptance.
