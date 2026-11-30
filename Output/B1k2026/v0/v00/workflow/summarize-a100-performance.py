"""Read archived raw evidence; emit comparable timings without startup/reload."""
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[5]
trace_path = Path(__file__).with_name('a100-gpu-samples.jsonl')
trace = [json.loads(s) for s in trace_path.read_text().splitlines()] if trace_path.exists() else []
results = []
for directory in sorted((ROOT / 'reports/training/runs/a100').glob('b1k2026__v0__v00__train005__preflight*/baseline')):
    # Metrics are content-addressed chunks; these short tests contain one chunk.
    files = list((directory / 'raw_metrics').glob('*.jsonl'))
    by_step = {}
    for file in sorted(files, key=lambda p: p.stat().st_mtime):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            by_step[row['step']] = row
    rows = [by_step[k] for k in sorted(by_step)]
    if not rows:
        continue
    event = max(directory.glob('events/*/recorded/job.json'), key=lambda p: p.stat().st_mtime)
    job = json.loads(event.read_text())
    request = job['request']
    gpu_samples = [s for s in trace if s['run'] == directory.parent.name]
    gpu_summary = []
    for gpu in request['gpus']:
        readings = [g for s in gpu_samples for g in s['gpus'] if g['index'] == gpu]
        if readings:
            gpu_summary.append(dict(gpu=gpu, samples=len(readings),
                mean_utilization_percent=statistics.mean(g['utilization_percent'] for g in readings),
                zero_utilization_fraction=sum(g['utilization_percent'] == 0 for g in readings) / len(readings),
                observed_peak_device_memory_GiB=max(g['memory_MiB'] for g in readings) / 1024))
    def window(selected):
        total = sum(r['step_seconds'] for r in selected)
        return dict(steps=len(selected), mean_step_seconds=total / len(selected),
            median_step_seconds=statistics.median(r['step_seconds'] for r in selected),
            decisions_per_second=64 * len(selected) / total,
            mean_compute_seconds=statistics.mean(r['compute_seconds'] for r in selected),
            mean_data_wait_seconds=statistics.mean(r['data_wait_seconds'] for r in selected),
            steps_over_10_seconds=[dict(step=r['step'], seconds=r['step_seconds']) for r in selected if r['step_seconds'] > 10])
    ranks = sorted({r['rank'] for row in rows for r in row['rank_metrics']})
    rank_results = []
    for rank in ranks:
        local = [r for row in rows for r in row['rank_metrics'] if r['rank'] == rank]
        rank_results.append(dict(rank=rank,
            peak_allocated_GiB=max(r['cuda_peak_bytes'] for r in local) / 2**30,
            peak_reserved_GiB=max(r['cuda_peak_reserved_bytes'] for r in local) / 2**30,
            stable_allocated_GiB=statistics.median(r['cuda_allocated_bytes'] for r in local if 3 <= r['step'] <= 50) / 2**30,
            shard_transitions=[b['step'] for a,b in zip(local,local[1:]) if a['dataset_cursor']['shard'] != b['dataset_cursor']['shard']],
            final_samples=local[-1]['dataset_cursor']['samples'],
            module_gradients_finite=all(math.isfinite(v) for r in local for v in r['gradient_norms'].values()),
            modules_with_nonzero_update=sorted({name for r in local for name, value in r['module_update_samples'].items() if value['scalar_abs_delta'] > 0})))
    resumes = event.parent / 'resume_events.jsonl'
    resume_rows = [json.loads(s) for s in resumes.read_text().splitlines()] if resumes.exists() else []
    results.append(dict(run=directory.parent.name, final_step=rows[-1]['step'],
        world_size=len(request['gpus']), microbatch=request['microbatch'],
        accumulation=request['finetune']['gradient_accumulation_steps'], effective_batch=64,
        gradient_checkpointing=request['gradient_checkpointing'],
        source=job['adapter_root'], ranks=rank_results, gpu_sampling=gpu_summary,
        diagnostic_timing_definition='Step seconds are rank0 wall intervals. Compute and data wait are independently maximized across ranks, so their displayed means need not sum to step seconds.',
        cycle_aligned_3_to_34=window([r for r in rows if 3 <= r['step'] <= 34]),
        matched_3_to_50=window([r for r in rows if 3 <= r['step'] <= 50]),
        steady_excluding_startup=window([r for r in rows if r['step'] not in (1,2,51,52)]),
        finite_loss_and_global_gradient=all(math.isfinite(r['flow_loss']['total']) and math.isfinite(r['global_gradient_norm']) for r in rows),
        clipped_steps=sum(bool(r['gradient_clipped']) for r in rows),
        resume=[dict(rank=r['rank'],step=r['step'],optimizer_max_step=r['optimizer_max_step'],
            cursor_samples=r['dataset_cursor'].get('samples'),state_hashes=r['training_state_sha256']) for r in resume_rows]))
print(json.dumps(dict(comparison='steps3..34 span32 updates: two single-rank or one dual-rank 1024-anchor shard periods; include waits. Steps3..50 also retained for within-world-size comparison. Exclude startup1/2 and reload51/52.', candidates=results), indent=2))
