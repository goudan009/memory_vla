"""CPU coverage for published V0.2 evaluation discovery and strict identity."""
import json

import pytest

from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin


def test_v02_evaluation_is_discovered_without_accepting_wrong_version(tmp_path):
    manager = B1K2026EvaluationMixin()
    manager.root = tmp_path
    reference = 'Output/B1k2026/v0/v02/train001/step002000/eval/task040/eval001'
    output = tmp_path / reference
    output.mkdir(parents=True)
    checkpoint = str(tmp_path / 'Output/B1k2026/v0/v02/train001/step002000/checkpoint')
    plan = dict(kind='b1k2026_websocket', version='V_0_2', output=str(output),
                job_id='v02-real-layout', task_id='make_microwave_popcorn',
                policy_identity=dict(checkpoint=checkpoint, host='a100',
                    training_identity=dict(run_id='b1k2026__v0__v02__train001')))
    marker = output / 'job.json'
    marker.write_text(json.dumps(plan))
    assert manager.native_run(reference) == (output, plan)
    assert manager.checkpoint_evaluations(checkpoint, 'a100',
        'b1k2026__v0__v02__train001') == [dict(folder=reference,
            id='v02-real-layout', task_id='make_microwave_popcorn')]
    marker.write_text(json.dumps(dict(plan, version='V_0_1')))
    with pytest.raises(ValueError, match='原生评估身份不匹配'):
        manager.native_run(reference)
