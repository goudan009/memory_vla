import copy
import tempfile
import unittest
from pathlib import Path

from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
from benchmarks.b1k2026.simulation.stage_states import (
    IDENTITY_FIELDS, NativeStateStore, action_digest, certify_replay_state, replay_stage_candidates)

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'native torch required; no simulator is launched')
class NativeStateContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        class Sim:
            scenes = [object()]
            value = 0
            def dump_state(self, serialized=False):
                return {'position': torch.tensor([float(self.value)])}
            def load_state(self, state, serialized=False):
                self.value = state['position'].item()
            def step(self):
                pass
        self.sim = Sim()
        class Robot:
            def dump_state(self, serialized=False):
                return dict(controller_groups={'drive': torch.zeros(2)},
                            ag_obj_constraint_params={'left': None})
        self.identity = {key: 'bound-'+key for key in IDENTITY_FIELDS}
        self.identity['omnigibson_version'] = '3.9.3-post2'
        self.store = NativeStateStore(self.temp.name, self.sim, Robot(), self.identity)

    def test_capture_certify_restore_and_hash_recheck(self):
        entry = self.store.capture(dict(source_episode_id=8180, start_action_index=0,
            end_action_index_exclusive=3, source_action_length=3,
            source_action_sha256=action_digest([1, 1, 1])))
        with self.assertRaisesRegex(InvalidStageState, 'certification'):
            self.store.restore(entry)
        def step(action):
            self.sim.value += action
            return False
        verified = certify_replay_state(self.store, entry, actions=[1, 1, 1],
            start=0, end=3, step=step, goal=lambda: self.sim.value >= 2,
            propagation_steps=1, roundtrip_atol=0, stability_atol=0)
        self.assertTrue(verified['restore_verified'])
        self.assertEqual(verified['verification']['replayed_actions'], 2)
        self.store.restore(verified)
        self.assertEqual(self.sim.value, 0)
        path = Path(self.temp.name)/(entry['state_sha256']+'.pt')
        with path.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(InvalidStageState, 'content hash'):
            self.store.restore(verified)

    def test_bad_roundtrip_and_goal_at_entry_are_not_certified(self):
        entry = self.store.capture(dict(start_action_index=0, end_action_index_exclusive=1,
            source_action_length=1, source_action_sha256=action_digest([1])))
        proof = certify_replay_state(self.store, entry, actions=[1], start=0, end=1,
            step=lambda action: False, goal=lambda: True, propagation_steps=1,
            roundtrip_atol=0, stability_atol=0)
        self.assertFalse(proof['restore_verified'])
        self.assertEqual(proof['verification']['replayed_actions'], 0)
        self.sim.step = lambda: setattr(self.sim, 'value', self.sim.value+1)
        proof = self.store.probe_restore(entry, propagation_steps=1,
            roundtrip_atol=0, stability_atol=0)
        self.assertFalse(proof['stability']['passed'])

    def test_certification_rejects_wrong_interval_or_action_values(self):
        entry = self.store.capture(dict(start_action_index=1, end_action_index_exclusive=2,
            source_action_length=2, source_action_sha256=action_digest([1, 2])))
        kwargs = dict(step=lambda _: False, goal=lambda: False, propagation_steps=1,
                      roundtrip_atol=0, stability_atol=0)
        with self.assertRaisesRegex(InvalidStageState, 'snapshot source'):
            certify_replay_state(self.store, entry, actions=[1, 2], start=0, end=1, **kwargs)
        with self.assertRaisesRegex(InvalidStageState, 'snapshot source'):
            certify_replay_state(self.store, entry, actions=[1, 3], start=1, end=2, **kwargs)

    def test_replay_captures_before_action_without_teleportation(self):
        compatibility = dict(identity=self.identity, initial_scene_verified=True,
            controller_verified=True, frame_convention='state_before_action')
        requests = [dict(source_episode_id=8180, raw_sha256='a'*64, raw_group='demo_0',
            source_action_length=4, start_action_index=i, end_action_index_exclusive=i+1)
            for i in (0, 2, 3)]
        consumed = []
        def step(action):
            consumed.append(action)
            self.sim.value += action
            return False
        entries = replay_stage_candidates(self.store, requests, [1, 2, 3, 4],
            initialize=lambda: setattr(self.sim, 'value', 0), step=step,
            compatibility=compatibility)
        self.assertEqual(consumed, [1, 2, 3])
        self.assertEqual([self.store._read(e)['sim']['position'].item() for e in entries], [0, 3, 6])
        self.assertTrue(all(e['restore_verified'] is False for e in entries))
        wrong = copy.deepcopy(compatibility)
        wrong['frame_convention'] = 'unverified'
        with self.assertRaises(InvalidStageState):
            replay_stage_candidates(self.store, requests, [1, 2, 3, 4],
                initialize=lambda: None, step=step, compatibility=wrong)
        with self.assertRaisesRegex(InvalidStageState, 'termination'):
            replay_stage_candidates(self.store, requests, [1, 2, 3, 4],
                initialize=lambda: None, step=lambda _: True, compatibility=compatibility)
