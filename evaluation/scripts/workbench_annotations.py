"""Compatibility module for benchmark-scoped Workbench annotation helpers."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from workbench.artifacts.annotations import AnnotationStore, FIELDS


def libero_episode_key(row):
    return f"task:{row['task']}:trial:{row['trial']}:initial:{row['initial_state_index']}"


def episode_keys(benchmark, run, launch_manager, benchmark_manager):
    """Resolve recorded episode IDs through the owning benchmark adapter."""
    if not isinstance(run, str) or not run or len(run) > 128:
        raise ValueError('运行编号不正确')
    if benchmark == 'b1k2026':
        lookup = getattr(launch_manager, 'snapshot_for', None)
        job = (lookup(run, kind='b1k2026_websocket') if lookup else
               next((job for job in launch_manager.snapshot()
                     if job.get('id') == run and job.get('kind') == 'b1k2026_websocket'), None))
        if job is None:
            raise ValueError('找不到 2026 评估')
        if job.get('stage_protocol') == 'diagnostic-stage-v1':
            return {row['unit_id'] for row in job.get('stage_records', [])}
        return set(job.get('native_episode_keys', []))
    if benchmark == 'libero':
        detail = benchmark_manager.detail({'run': run})
        if detail['job']['kind'] != 'libero_eval':
            raise ValueError('仅支持 LIBERO 策略评估回合')
        return {libero_episode_key(row) for report in detail['reports']
                if isinstance(report.get('data'), dict) and report['data'].get('type') == 'libero_eval'
                for row in report['data'].get('episodes', [])}
    raise ValueError('不支持此 benchmark')


__all__ = ['AnnotationStore', 'FIELDS', 'episode_keys', 'libero_episode_key']
