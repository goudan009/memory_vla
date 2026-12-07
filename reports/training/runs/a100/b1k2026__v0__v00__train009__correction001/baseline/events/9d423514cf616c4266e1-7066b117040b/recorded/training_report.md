# B1K-2026 additive training phase

Run: b1k2026__v0__v00__train009

Optimizer steps: 40000

State: complete

Checkpoint: /nvme3/projects/memory_vla/Output/B1k2026/v0/v00/train009/continuations/correction001/step040000/checkpoint

Parameter update measured: true. Model reload, strict-resume comparison and simulation task success require their separate acceptance.

Scheduler: constant

Actual full parameters: job.json / effective_config.yaml; source/environment: runtime_environment.json.

Metrics: training_curves.csv, flow_loss_curves.svg, loss_windows_1000.json, metrics.jsonl, loss.jsonl, parameter_modules.json. Group flow loss is velocity MSE, not physical action error. Module deltas sample one nonzero-gradient scalar per module, not every parameter. Dataset cursors record consumed samples/shards, not a count of unique episodes.

Fixed validation and matched closed-loop results: pending separate Workbench jobs; do not infer task capability from training loss.
