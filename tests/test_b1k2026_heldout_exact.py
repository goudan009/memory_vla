import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from benchmarks.b1k2026.simulation.heldout_exact import local_source
from benchmarks.b1k2026.simulation.heldout_exact import validate_boundaries


class ExactBoundaryTest(unittest.TestCase):
    def test_new_audited_source_keeps_row_identity_and_raw_hash_checks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = root/'outputs/b1k2026_stage_registry/task040.json'
            registry.parent.mkdir(parents=True)
            registry.write_text('{}')
            raw = root/'demo.hdf5'
            raw.write_bytes(b'fixed audited HDF bytes')
            from benchmarks.b1k2026.data.manifest import digest
            row = dict(source_episode_id=8181, raw_episode_id=402810,
                occurrence_id='skill_3', raw_path=str(raw), raw_sha256=digest(raw))
            with patch('benchmarks.b1k2026.evaluation.snapshot_requests.requests',
                       return_value={'requests':[row]}):
                self.assertEqual(local_source(root,row)['source_episode_id'],8181)
                with self.assertRaisesRegex(ValueError,'audited held-out'):
                    local_source(root,dict(row,occurrence_id='skill_1'))
                raw.write_bytes(b'changed raw bytes')
                with self.assertRaisesRegex(ValueError,'bytes changed'):
                    local_source(root,row)

    def test_only_original_grasp_without_prior_topology_change_can_seek(self):
        row=dict(occurrence_id='skill_3',start_action_index=891,end_action_index_exclusive=1133)
        change=dict(systems=dict(add=['popcorn'],remove=[]),objects=dict(add=[],remove=[]))
        self.assertEqual(validate_boundaries([row],{'2346':change},2385),(891,1133))
        with self.assertRaisesRegex(ValueError,'topology transition'):
            validate_boundaries([row],{'100':change},2385)
        with self.assertRaisesRegex(ValueError,'one original grasp'):
            validate_boundaries([dict(row,occurrence_id='skill_1')],{},2385)
        with self.assertRaisesRegex(ValueError,'boundaries'):
            validate_boundaries([dict(row,end_action_index_exclusive=2385)],{},2385)
