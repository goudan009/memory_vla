"""CPU identity-gate regression using the actual archived V112 decision.

Mutations below are in-memory negative tests, never published research data.
"""
import copy
import json
from pathlib import Path

import pytest

from scripts.publish_bound_episode_frames_v112 import ROOT, BASE, sha, verify_decision


@pytest.fixture(scope='module')
def actual():
    summary = json.loads((BASE / 'spatial-lambda-sparse-tenstate-summary.json').read_text())
    bindings = json.loads((BASE / 'spatial-lambda-rollout-bindings.json').read_text())
    source = summary['rows'][0]
    binding = next(r for r in bindings['rows'] if r['unit_id'] == source['unit_id'])
    rows = [json.loads(s) for s in (ROOT / source['trace']).read_text().splitlines()]
    transfers = {}
    tag = 'core-rollout-20261206'
    manifest = json.loads((ROOT / f'outputs/resource_transfer_recipes/artifact-eng028-lambda-{tag}.manifest.json').read_text())
    for resource in manifest['resources']:
        for record in resource['files']:
            transfers['outputs/eng028-lambda-' + tag + '/' + record['path']] = record
    return source, binding, rows, transfers, bindings['checkpoint_sha256']


def verify(actual, *, frame_index=0, rows=None, binding=None, transfers=None, checkpoint=None):
    source, b, r, t, c = actual
    return verify_decision(source, source['frames'][frame_index], b if binding is None else binding,
                           r if rows is None else rows, t if transfers is None else transfers,
                           c if checkpoint is None else checkpoint)


def test_actual_retry002_first_observation_passes(actual):
    result = verify(actual)
    assert actual[2][0]['attempt'] == 2
    assert result['publishable'] and result['independent_simulator_rgb_bound']
    assert result['actual_float32_post_te_action_equal']


def test_actual_later_tick_action_match_is_not_enough(actual):
    result = verify(actual, frame_index=1)
    assert result['tick'] == 60 and result['actual_float32_post_te_action_equal']
    assert not result['publishable'] and not result['independent_simulator_rgb_bound']


def test_wrong_actual_rgb_rejected(actual):
    rows = copy.deepcopy(actual[2])
    refresh = next(r for r in rows if r['event'] == 'observation_refresh')
    key = next(iter(refresh['after_rgb_sha256']))
    refresh['after_rgb_sha256'][key] = '0' * 64
    with pytest.raises(AssertionError): verify(actual, rows=rows)


def test_wrong_checkpoint_rejected(actual):
    with pytest.raises(AssertionError): verify(actual, checkpoint='0' * 64)


def test_wrong_connection_rejected(actual):
    binding = dict(actual[1], connection_id='other-connection')
    with pytest.raises(AssertionError): verify(actual, binding=binding)


def test_wrong_executed_action_rejected(actual):
    rows = copy.deepcopy(actual[2])
    step = next(r for r in rows if r['event'] == 'step')
    step['action'][0] += .01
    with pytest.raises(AssertionError): verify(actual, rows=rows)


def test_wrong_transfer_digest_rejected(actual):
    transfers = copy.deepcopy(actual[3])
    transfers[actual[0]['frames'][0]['receipt']]['sha256'] = '0' * 64
    with pytest.raises(AssertionError): verify(actual, transfers=transfers)


def test_published_v111_and_all_source_files_preserved():
    receipt = json.loads((ROOT / 'reports/workbench/diagnostics-v112/publication.json').read_text())
    assert receipt['added_pngs'] == 30 and receipt['total_pngs'] == 31
    assert receipt['published_decisions'] == 10 and receipt['unbound_decisions'] == 36
    for relative, digest in receipt['original_files_unchanged'].items():
        assert sha(ROOT / relative) == digest
    old = next(r for r in receipt['rows'] if r['source_episode_id'] == 8187)
    backup = old['preserved_manifest']
    assert sha(backup['path']) == backup['sha256']
    for frame in backup['frames']:
        assert sha(Path(old['published']['manifest']).parent / frame['file']) == frame['sha256']
