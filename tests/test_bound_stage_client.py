"""CPU-only contract tests; fixtures are not research evidence."""
import unittest
from types import SimpleNamespace
import numpy as np
from benchmarks.b1k2026.evaluation.bound_stage_client import tagged_forward
from benchmarks.b1k2026.evaluation.decision_binding import TAG, receive_tag

SHA='a'*64
ID=dict(job_id='job-12345678',unit_id='unit-01',attempt=1,attempt_index=1,
        seed=43,source_episode_id=8187,checkpoint_sha256=SHA,control_tick=10)


def observation():
    return {**{name+'::rgb':np.zeros((1,8,8,4),dtype=np.uint8) for name in ('head','left','right')},
            'robot::proprio':np.zeros((1,61),dtype=np.float32),
            'robot::cam_rel_poses':np.zeros((1,21),dtype=np.float32),
            'task_id':np.zeros((1,1),dtype=np.int64)}


class Packer:
    def pack(self,request):
        return request


class BoundStageTests(unittest.TestCase):
    def setUp(self):
        self.packer=Packer()
        self.client=SimpleNamespace(_action_chunk_size=0,_allow_reconnect=False,
                _chunk_requests_supported=False,_action_chunk=None,_packer=self.packer)
        self.policy=SimpleNamespace(policy=self.client)
        self.events=[]
        self.obs=observation()

    def event(self,name,**data):
        self.events.append((name,data))

    def test_exact_pack_boundary(self):
        def forward(obs):
            self.assertNotIn(TAG,obs)
            wire=self.client._packer.pack(obs)
            clean,receipt=receive_tag(wire,checkpoint_sha256=SHA)
            self.assertEqual(receipt['identity'],ID)
            self.assertEqual(set(clean),set(self.obs))
            for k in clean:np.testing.assert_array_equal(clean[k],self.obs[k])
            return np.zeros((1,23),dtype=np.float32)
        result=tagged_forward(self.policy,forward,self.obs,ID,self.event)
        self.assertEqual(result.shape,(1,23))
        self.assertEqual(self.events[0][0],'decision_observation')
        self.assertNotIn(TAG,self.obs)
        self.assertIs(self.client._packer,self.packer)

    def test_cached_action_not_fabricated(self):
        tagged_forward(self.policy,lambda obs:np.zeros((1,23),dtype=np.float32),
                       self.obs,ID,self.event)
        self.assertEqual(self.events[0][0],'decision_skipped')

    def test_reconnect_not_allowed(self):
        self.client._allow_reconnect=True
        with self.assertRaises(ValueError):
            tagged_forward(self.policy,lambda obs:None,self.obs,ID,self.event)
        self.assertEqual(self.events,[])

    def test_restore_packer_on_failure(self):
        def forward(obs):
            self.client._packer.pack(obs)
            raise RuntimeError('network failed')
        with self.assertRaises(RuntimeError):
            tagged_forward(self.policy,forward,self.obs,ID,self.event)
        self.assertIs(self.client._packer,self.packer)

    def test_duplicate_pack_rejected(self):
        def forward(obs):
            self.client._packer.pack(obs)
            self.client._packer.pack(obs)
        with self.assertRaises(ValueError):
            tagged_forward(self.policy,forward,self.obs,ID,self.event)
        self.assertIs(self.client._packer,self.packer)
