"""Exercise the real evaluator's CLI without loading Isaac or a policy."""
import json

import pytest

from benchmarks.b1k2026.evaluation.evaluator import parse_wrapper_args
from benchmarks.b1k2026.evaluation.full_scene_protocol import validate_paired_instance_seeds


def test_evaluator_cli_without_paired_seed_table():
    args, upstream = parse_wrapper_args(["--b1k2026-seed", "42", "--mode", "public_test"])
    assert args.b1k2026_seed == 42
    assert args.b1k2026_paired_instance_seeds is None
    assert upstream == ["--mode", "public_test"]


def test_evaluator_cli_with_paired_seed_table():
    mapping = {str(i): i + 100 for i in range(301, 311)}
    args, upstream = parse_wrapper_args(["--b1k2026-seed", "42",
        "--b1k2026-paired-instance-seeds", json.dumps(mapping),
        "--task-name", "make_microwave_popcorn"])
    assert validate_paired_instance_seeds(range(301, 311), args.b1k2026_paired_instance_seeds) == mapping
    assert upstream == ["--task-name", "make_microwave_popcorn"]


def test_evaluator_cli_accepts_explicit_paired_resume_instances():
    mapping = {str(i): i + 100 for i in range(301, 311)}
    args, upstream = parse_wrapper_args(["--b1k2026-seed", "42",
        "--b1k2026-paired-instance-seeds", json.dumps(mapping),
        "--b1k2026-paired-resume-instances", json.dumps([305, 307, 309])])
    assert args.b1k2026_paired_resume_instances == [305, 307, 309]
    assert upstream == []


def test_evaluator_cli_rejects_malformed_seed_json():
    with pytest.raises(SystemExit):
        parse_wrapper_args(["--b1k2026-seed", "42",
                            "--b1k2026-paired-instance-seeds", "{broken"])


def test_paired_worker_uses_only_approved_first_ten_of_twenty_and_never_wraps():
    import pytest
    from benchmarks.b1k2026.evaluation.full_scene_protocol import (
        paired_task40_instances, paired_rollout_seed, rollout_instances)
    upstream = range(301,321)
    frozen = {str(n):760000+n for n in range(301,311)}
    selected, mapping = paired_task40_instances(upstream, frozen)
    allocated = [rollout_instances(selected,[301+worker],step,2,distinct=True)[0]
                 for worker in (0,1) for step in range(5)]
    assert sorted(allocated) == list(range(301,311)) and len(allocated)==len(set(allocated))
    assert paired_rollout_seed(rollout_instances(selected,[301],0,1,distinct=True),mapping)==760301
    assert [paired_rollout_seed([i],mapping) for i in allocated]==[760000+i for i in allocated]
    with pytest.raises(ValueError,match='cannot repeat'):
        rollout_instances(selected,[301],5,2,distinct=True)
    with pytest.raises(ValueError,match='native public instance order'):
        paired_task40_instances([302,301,*range(303,321)],frozen)
    with pytest.raises(ValueError,match='every public instance'):
        paired_task40_instances(upstream,{**frozen,'311':760311})
    assert rollout_instances(upstream,[301],10,1) == [311]  # Unpaired protocol unchanged.


def test_paired_resume_rollouts_use_explicit_scenes_and_frozen_seeds(tmp_path):
    from types import SimpleNamespace
    from benchmarks.b1k2026.evaluation.evaluator import configure_recording

    mapping = {str(n): 762000 + n for n in range(301, 311)}
    seen = []
    class Evaluator:
        def __init__(self):
            self._workbench_performance = None
        def run(self, instances, **kwargs):
            seen.append((kwargs['rollout_id'], list(instances)))
            return instances
        def _write_video(self, state):
            pass
        def load_batch(self, *args, **kwargs):
            pass

    seeds = []
    configure_recording(
        Evaluator, steps_per_frame=24, seed=762301, seed_stride=2,
        seed_everything=seeds.append, output=tmp_path,
        public_task40_ids=tuple(range(301, 311)),
        paired_instance_seeds=mapping,
        paired_resume_instances=(305, 307, 309),
    )
    evaluator = Evaluator()
    for rollout in range(3):
        evaluator.run([301], rollout_id=rollout)
    assert seen == [(0, [305]), (1, [307]), (2, [309])]
    assert seeds == [762305, 762307, 762309]
    receipts = [json.loads(line) for line in
                (tmp_path / 'initial-scene-checks.jsonl').read_text().splitlines()]
    assert [r['seed_mode'] for r in receipts] == ['paired_public_instance'] * 3
    assert [r['instance_ids'] for r in receipts] == [[305], [307], [309]]
